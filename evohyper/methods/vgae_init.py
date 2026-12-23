from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from evohyper.core.hypergraph import (
    HypergraphTopology,
    LowRankNuclearRefiner,
    PairwiseGCNConv,
    TwoLayerHGCN,
    affinity_to_hyperedges,
    build_chain_hypergraph,
    hypergraph_to_pairwise_adj,
)


class InitialHypergraphVGAE(nn.Module):

    def __init__(
        self,
        in_dim: int = 384,
        hidden_dim: int = 64,
        decoder_hidden: int = 128,
        low_rank: int = 16,
        gumbel_tau: float = 0.1,
        sparsity_zeta: float = 0.1,
        use_hyper_attention: bool = True,
        ablation: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.gumbel_tau = gumbel_tau
        self.sparsity_zeta = 0.0 if ablation == "wo_sparsity" else sparsity_zeta
        self.ablation = ablation

        if ablation == "wo_hypergraph":

            self.gcn_mu1 = PairwiseGCNConv(in_dim, hidden_dim)
            self.gcn_mu2 = PairwiseGCNConv(hidden_dim, hidden_dim)
            self.gcn_logvar1 = PairwiseGCNConv(in_dim, hidden_dim)
            self.gcn_logvar2 = PairwiseGCNConv(hidden_dim, hidden_dim)
        else:
            self.enc_mu = TwoLayerHGCN(in_dim, hidden_dim, hidden_dim, use_attention=use_hyper_attention)
            self.enc_logvar = TwoLayerHGCN(in_dim, hidden_dim, hidden_dim, use_attention=use_hyper_attention)


        self.decoder_ffn = nn.Sequential(
            nn.Linear(hidden_dim * 3, decoder_hidden),
            nn.LayerNorm(decoder_hidden),
            nn.GELU(),
            nn.Linear(decoder_hidden, 1),
        )
        self.refiner = LowRankNuclearRefiner(rank=low_rank, zeta=self.sparsity_zeta)

    def _encode_branch(self, X: torch.Tensor, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.ablation == "wo_hypergraph":
            adj = hypergraph_to_pairwise_adj(H)
            mu = self.gcn_mu2(F.relu(self.gcn_mu1(X, adj)), adj)
            log_sigma = self.gcn_logvar2(F.relu(self.gcn_logvar1(X, adj)), adj)
            return mu, torch.clamp(log_sigma, -4.0, 2.0)
        mu = self.enc_mu(X, H)
        log_sigma = torch.clamp(self.enc_logvar(X, H), -4.0, 2.0)
        return mu, log_sigma

    def forward(
        self,
        X_agent: torch.Tensor,
        x_task: torch.Tensor,
        top_k: int = 2,
        training: bool = False,
    ) -> Tuple[HypergraphTopology, torch.Tensor, torch.Tensor, Dict[str, float]]:
        N = X_agent.shape[0]
        device = X_agent.device
        use_task_node = self.ablation != "wo_task_node"

        if use_task_node:
            X_tilde = torch.cat([X_agent, x_task.unsqueeze(0)], dim=0)
            H_anchor = build_chain_hypergraph(N, include_task_node=True).to(device)
        else:
            X_tilde = X_agent
            H_anchor = build_chain_hypergraph(N, include_task_node=False).to(device)

        A_anchor = hypergraph_to_pairwise_adj(build_chain_hypergraph(N, include_task_node=False).to(device))

        if self.ablation == "wo_vae":

            H_chain = build_chain_hypergraph(N, include_task_node=False)
            edges = [torch.nonzero(H_chain[:, e], as_tuple=False).squeeze(-1).tolist() for e in range(H_chain.shape[1])]
            topo = HypergraphTopology(num_agents=N, hyperedges=edges, affinity_matrix=A_anchor.cpu())
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return topo, zero, zero, {"kl_loss": 0.0, "anchor_loss": 0.0, "sparse_loss": 0.0}

        mu, log_sigma = self._encode_branch(X_tilde, H_anchor)
        sigma = torch.exp(log_sigma)
        if training:
            H_latent = mu + sigma * torch.randn_like(sigma)
        else:
            H_latent = mu

        h_agents = H_latent[:N]
        h_task = H_latent[N] if use_task_node else h_agents.mean(dim=0)


        hi = h_agents.unsqueeze(1).expand(N, N, -1)
        hj = h_agents.unsqueeze(0).expand(N, N, -1)
        ht = h_task.view(1, 1, -1).expand(N, N, -1)
        varpi = self.decoder_ffn(torch.cat([hi, hj, ht], dim=-1)).squeeze(-1)

        if training:
            eps = torch.rand_like(varpi).clamp(1e-5, 1.0 - 1e-5)
            gumbel_noise = torch.log(eps) - torch.log(1.0 - eps)
            S = torch.sigmoid((gumbel_noise + varpi) / max(self.gumbel_tau, 1e-2))
        else:
            S = torch.sigmoid(varpi)


        anchor_arg = None if self.ablation == "wo_anchor" else A_anchor
        S_tilde, nuclear_norm, anchor_loss = self.refiner(S, A_anchor=anchor_arg, zeta=self.sparsity_zeta)


        eff_k = 1 if self.ablation == "wo_hypergraph" else top_k
        topo, log_prob = affinity_to_hyperedges(S_tilde, top_k=eff_k, sample=training)

        kl_loss = -0.5 * torch.mean(1.0 + 2.0 * log_sigma - mu.pow(2) - sigma.pow(2))
        sparse_loss = self.sparsity_zeta * nuclear_norm
        aux_loss = (
            0.1 * kl_loss
            + (0.0 if self.ablation == "wo_anchor" else 0.1 * anchor_loss)
            + (0.0 if self.ablation == "wo_sparsity" else 0.05 * sparse_loss)
        )
        metrics = {
            "kl_loss": float(kl_loss.detach().item()),
            "anchor_loss": float(anchor_loss.detach().item()),
            "sparse_loss": float(sparse_loss.detach().item()),
            "nuclear_norm": float(nuclear_norm.detach().item()),
        }
        topo.metadata.update(metrics)
        return topo, log_prob, aux_loss, metrics
