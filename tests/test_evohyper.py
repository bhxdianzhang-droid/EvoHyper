from __future__ import annotations

import asyncio
import pytest
import torch
from fastapi.testclient import TestClient

from evohyper.config import ExperimentConfig
from evohyper.core.encoder import NodeEncoder
from evohyper.core.hypergraph import (
    HyperAttentionConv,
    HypergraphConv,
    LowRankNuclearRefiner,
    affinity_to_hyperedges,
    build_chain_hypergraph,
    build_dense_hypergraph,
    hypergraph_to_pairwise_adj,
    singular_value_thresholding,
)
from evohyper.core.llm import LLMResponse, TokenStats
from evohyper.core.sandbox import PythonSandbox
from evohyper.data.evaluators import evaluate_prediction, extract_math_answer, extract_mcqa_answer
from evohyper.methods import AVAILABLE_METHODS, build_method
from evohyper.server.app import create_app


class MockLLMClient:
    def __init__(self, reply: str = "Step 1: 6 * 7 = 42.\nFinal Answer: 42") -> None:
        self.reply = reply
        self.calls = 0

    async def complete(self, messages, **kwargs) -> LLMResponse:
        self.calls += 1
        p_tok = sum(len(m["content"].split()) for m in messages)
        c_tok = len(self.reply.split())
        return LLMResponse(
            content=self.reply,
            stats=TokenStats(prompt_tokens=p_tok, completion_tokens=c_tok, num_calls=1, total_latency_s=0.01),
        )


def test_hgcn_and_attention_shapes_and_gradients():
    N, D = 5, 32
    H = build_chain_hypergraph(N, include_task_node=True)
    X = torch.randn(N + 1, D, requires_grad=True)
    conv = HypergraphConv(D, 16)
    out = conv(X, H)
    assert out.shape == (N + 1, 16)
    out.sum().backward()
    assert X.grad is not None and torch.isfinite(X.grad).all()

    attn = HyperAttentionConv(D, 16)
    out2 = attn(X.detach(), H)
    assert out2.shape == (N + 1, 16)


def test_svt_and_low_rank_refiner_shrink_singular_values():
    torch.manual_seed(0)
    S = torch.rand(5, 5)
    S_svt, nuc = singular_value_thresholding(S, zeta=0.25)
    orig_nuc = torch.linalg.svdvals(S).sum()
    assert nuc < orig_nuc
    assert S_svt.shape == (5, 5)

    A_anc = hypergraph_to_pairwise_adj(build_chain_hypergraph(5, include_task_node=False))
    refiner = LowRankNuclearRefiner(rank=4, zeta=0.2)
    S_tilde, nuc2, anc_loss = refiner(S, A_anchor=A_anc)
    assert S_tilde.shape == (5, 5)
    assert float(S_tilde.min()) >= 0.0 and float(S_tilde.max()) <= 1.0
    assert torch.isfinite(nuc2) and torch.isfinite(anc_loss)


def test_affinity_to_hyperedges_and_evaluators():
    raw = torch.randn(5, 5, requires_grad=True)
    S = torch.sigmoid(raw)
    topo, lp = affinity_to_hyperedges(S, top_k=2, sample=False)
    assert topo.num_hyperedges >= 1
    assert 0.0 <= topo.sparsity_ratio <= 1.0
    lp.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()

    assert extract_math_answer("Therefore, Final Answer: 1,234") == "1234"
    assert extract_math_answer(r"We obtain \boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert extract_mcqa_answer("Clearly option B is right. Final Answer: B") == "B"
    ok, _ = evaluate_prediction("gsm8k", "Final Answer: 42", "42")
    assert ok


def test_sandbox_humaneval_and_timeout():
    sb = PythonSandbox(timeout_s=2.0)
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    res = sb.run_humaneval(good, "def check(candidate):\n    assert candidate(2, 3) == 5", entry_point="add")
    assert res.passed

    loop = "```python\ndef hang():\n    while True:\n        pass\n```"
    res_to = sb.run_humaneval(loop, "hang()", entry_point="hang")
    assert not res_to.passed and res_to.timed_out


@pytest.mark.asyncio
async def test_flagship_and_baselines_e2e_mocked():
    enc = NodeEncoder(backend="hash", dim=64, device="cpu")
    llm = MockLLMClient()

    for m_name in ["evohyper", "vanilla", "cot", "chain", "complete", "g_designer", "agentprune", "agentdropout"]:
        assert m_name in AVAILABLE_METHODS
        cfg = ExperimentConfig(method=m_name, dataset="gsm8k")
        cfg.topology.embedding_dim = 64
        cfg.topology.hidden_dim = 16
        cfg.topology.decoder_hidden_dim = 32
        cfg.topology.num_rounds = 2
        method = build_method(m_name, cfg, llm, enc)
        ep = await method.solve("What is 6 * 7?", sample_id="t1", training=(method.trainable_module() is not None))
        ok, pred = evaluate_prediction("gsm8k", ep.final_answer, "42")
        assert ok and pred == "42"
        if method.trainable_module() is not None and ep.log_prob is not None:
            loss = -ep.log_prob * 1.0 + (ep.aux_loss if ep.aux_loss is not None else 0.0)
            loss.backward()


def test_fastapi_server():
    enc = NodeEncoder(backend="hash", dim=64, device="cpu")
    llm = MockLLMClient()
    cfg = ExperimentConfig(method="evohyper", dataset="gsm8k")
    cfg.topology.embedding_dim = 64
    cfg.topology.hidden_dim = 16
    cfg.topology.decoder_hidden_dim = 32
    cfg.topology.num_rounds = 2
    app = create_app(base_config=cfg, llm_client=llm, encoder=enc)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert "evohyper" in client.get("/methods").json()["methods"]
    r = client.post("/solve", json={"question": "What is 6 * 7?", "method": "evohyper", "num_rounds": 2})
    assert r.status_code == 200
    body = r.json()
    assert "42" in body["final_answer"]
