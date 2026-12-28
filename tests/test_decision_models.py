"""Unit tests for local-GPU PyTorch Neural and Single-Pass SLM Decision Models."""

from __future__ import annotations

import json

import httpx
import numpy as np
from transformers import GPT2Config, GPT2LMHeadModel

from markov_jev.builders import EmbeddingKernelBuilder
from markov_jev.decision import (
    LocalServerLogitJevModel,
    NeuralEnergyJevModel,
    TransformersLogitJevModel,
    probe_local_server,
)
from markov_jev.types import Context, DecisionQuery, StateNode


class _ByteTokenizer:
    """Tiny offline byte-level tokenizer for testing TransformersLogitJevModel without downloads."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        raw = list(text.encode("utf-8"))
        return [b % 256 for b in raw]


def test_neural_jev_variable_cardinality_and_ood_detection() -> None:
    dim = 12
    model, metrics = NeuralEnergyJevModel.from_metric_calibration(
        embedding_dim=dim, n_episodes=220, device="cpu", seed=123
    )
    assert metrics.final_loss < metrics.initial_loss
    assert 0.0 <= metrics.val_gate_brier <= 0.35
    assert 0.0 <= metrics.val_gate_ece <= 0.35

    rng = np.random.default_rng(12)
    # Build 3 states in axes 0..2
    states_small = []
    for i in range(3):
        v = np.zeros(dim, dtype=np.float64)
        v[i] = 1.0
        states_small.append(StateNode(state_id=f"s{i}", label=f"S{i}", embedding=v))
    space = EmbeddingKernelBuilder(states_small, bandwidth=1.0).build()

    # In-distribution context aligned with s1
    ctx_in = Context(vector=states_small[1].embedding.copy(), step=1)
    prop_small = space.propose("s0", rng)
    out_in = model.evaluate(DecisionQuery(proposal=prop_small, context=ctx_in))
    assert out_in.candidate_probs.shape == (3,)
    assert np.isclose(np.sum(out_in.candidate_probs), 1.0)
    assert out_in.confidence > 0.60

    # Out-of-distribution orthogonal context along axis 9 -> low sufficiency confidence
    ood_vec = np.zeros(dim, dtype=np.float64)
    ood_vec[9] = 1.0
    out_ood = model.evaluate(DecisionQuery(proposal=prop_small, context=Context(vector=ood_vec, step=2)))
    assert out_ood.confidence < out_in.confidence - 0.25

    # Expand space dynamically to 8 states and score with exact same frozen neural model
    for j in range(3, 8):
        v = np.zeros(dim, dtype=np.float64)
        v[j] = 1.0
        space.add_state(StateNode(state_id=f"s{j}", label=f"S{j}", embedding=v), incoming_edges={"s0": 0.1})
    prop_large = space.propose("s0", rng, top_k=None)
    out_large = model.evaluate(DecisionQuery(proposal=prop_large, context=ctx_in))
    assert out_large.candidate_probs.shape == (8,)
    assert np.isclose(np.sum(out_large.candidate_probs), 1.0)


def test_transformers_single_pass_logit_model_offline() -> None:
    cfg = GPT2Config(vocab_size=256, n_positions=512, n_embd=32, n_layer=2, n_head=2)
    tiny_lm = GPT2LMHeadModel(cfg)
    tok = _ByteTokenizer()
    slm = TransformersLogitJevModel(model=tiny_lm, tokenizer=tok, device="cpu", temperature=1.0)

    # Encode semantic state into normalized hidden-state embedding
    emb_a = slm.encode("Passive Telemetry", {"risk": "low"})
    emb_b = slm.encode("Canary Rollback", {"risk": "medium"})
    assert emb_a.shape == (32,)
    assert np.isclose(np.linalg.norm(emb_a), 1.0, atol=1e-5)

    s_a = StateNode(state_id="a", label="Passive Telemetry", embedding=emb_a)
    s_b = StateNode(state_id="b", label="Canary Rollback", embedding=emb_b)
    space = EmbeddingKernelBuilder([s_a, s_b], bandwidth=1.0).build()

    proposal = space.propose("a", np.random.default_rng(0))
    out = slm.evaluate(DecisionQuery(proposal=proposal, context=Context(text="Latency spike detected", step=1)))
    assert out.candidate_probs.shape == (2,)
    assert np.isclose(np.sum(out.candidate_probs), 1.0)
    assert 0.0 <= out.accept_prob <= 1.0
    assert 0.0 <= out.confidence <= 1.0
    assert out.metadata["backend"] == "transformers_single_pass_logit"


def test_local_server_logit_jev_model_mock_http() -> None:
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/completions")
        body = json.loads(request.content.decode("utf-8"))
        assert body["max_tokens"] == 1
        assert body["logprobs"] >= 5
        # Candidate B strongly preferred, Z (expand) very unlikely -> high confidence
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": " B",
                        "logprobs": {
                            "top_logprobs": [
                                {" B": -0.15, " A": -2.4, " C": -3.1, " Z": -6.0}
                            ]
                        },
                    }
                ]
            },
        )

    transport = httpx.MockTransport(_mock_handler)
    mock_client = httpx.Client(transport=transport)
    server_model = LocalServerLogitJevModel(
        model="qwen2.5-14b-local",
        base_url="http://127.0.0.1:8080/v1",
        client=mock_client,
    )

    states = [
        StateNode(state_id=f"s{i}", label=f"State {i}", embedding=np.eye(3)[i])
        for i in range(3)
    ]
    space = EmbeddingKernelBuilder(states, bandwidth=1.0).build()
    proposal = space.propose("s0", np.random.default_rng(42))
    out = server_model.evaluate(DecisionQuery(proposal=proposal, context=Context(text="High load", step=3)))

    assert out.candidate_probs.shape == (3,)
    assert np.isclose(np.sum(out.candidate_probs), 1.0)
    assert int(np.argmax(out.candidate_probs)) == 1  # Option B
    assert out.confidence > 0.95
    assert out.metadata["backend"] == "local_server_single_pass_logit"
    assert out.metadata["endpoint"] == "openai_completions"
    mock_client.close()


def test_local_server_llamacpp_native_fallback_and_probe() -> None:
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen4-35B-A3B-UD-Q5_K_XL"}]})
        if request.url.path == "/v1/completions":
            return httpx.Response(404, json={"error": "not supported"})
        if request.url.path == "/completion":
            body = json.loads(request.content.decode("utf-8"))
            assert body["n_predict"] == 1
            assert body["n_probs"] >= 5
            return httpx.Response(
                200,
                json={
                    "completion_probabilities": [
                        {
                            "top_logprobs": [
                                {"token": " C", "logprob": -0.2},
                                {"token": " A", "logprob": -2.5},
                                {"token": " B", "logprob": -3.0},
                                {"token": " Z", "logprob": -5.5},
                            ]
                        }
                    ]
                },
            )
        return httpx.Response(500)

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    probe = probe_local_server("http://127.0.0.1:8080/v1", client=mock_client)
    assert probe["available"] is True
    assert "Qwen4-35B-A3B-UD-Q5_K_XL" in probe["models"]

    server_model = LocalServerLogitJevModel(
        model="Qwen4-35B-A3B-UD-Q5_K_XL",
        base_url="http://127.0.0.1:8080/v1",
        client=mock_client,
    )
    states = [
        StateNode(state_id=f"s{i}", label=f"State {i}", embedding=np.eye(3)[i])
        for i in range(3)
    ]
    space = EmbeddingKernelBuilder(states, bandwidth=1.0).build()
    proposal = space.propose("s0", np.random.default_rng(7))
    out = server_model.evaluate(DecisionQuery(proposal=proposal, context=Context(text="Cascade", step=2)))

    assert int(np.argmax(out.candidate_probs)) == 2  # Option C
    assert out.metadata["endpoint"] == "llamacpp_native_completion"
    assert out.confidence > 0.90
    mock_client.close()
