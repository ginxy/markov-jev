"""Single-pass non-autoregressive Local SLM Logit Decision Backends ('JEV').

Reads exact next-token logits over closed option letters (A, B, ..., plus Z for
'none suitable / expand frontier') in a single forward pass with zero free-text
generation or JSON parsing errors.

Supports two local GPU deployment paths:
1. ``TransformersLogitJevModel``: Direct PyTorch / HuggingFace causal LM on local GPU/CPU.
2. ``LocalServerLogitJevModel``: OpenAI-compatible HTTP client targeting local
   ``llama.cpp`` (Vulkan/ROCm ``llama-server`` on Radeon AI PRO R9700), Ollama,
   LM Studio, or vLLM via single-token ``logprobs``.
"""

from __future__ import annotations

import string
from typing import Any

import httpx
import numpy as np
import torch
from scipy.special import logsumexp

from markov_jev.types import DecisionOutput, DecisionQuery
from markov_jev.utils.device import resolve_device
from markov_jev.utils.math_ops import stable_softmax

OPTION_LETTERS = tuple(string.ascii_uppercase[:25])  # A..Y for up to 25 candidates
EXPAND_LETTER = "Z"  # Reserved token for 'none suitable -> expand T_t'


class SinglePassPromptFormatter:
    """Formats any content-agnostic DecisionQuery into a structured single-token choice prompt."""

    def __init__(self, system_instruction: str | None = None) -> None:
        self.system_instruction = system_instruction or (
            "You are a calibrated System-1 transition decision model. "
            "Evaluate the current state, live context, and Markov candidate transitions. "
            "Select the single best transition letter, or Z if no existing state fits the context."
        )

    def format_query(self, query: DecisionQuery) -> tuple[str, list[str]]:
        proposal = query.proposal
        n_cands = len(proposal.candidates)
        if n_cands > len(OPTION_LETTERS):
            raise ValueError(
                f"SinglePassPromptFormatter supports at most {len(OPTION_LETTERS)} candidates, got {n_cands}"
            )

        letters = list(OPTION_LETTERS[:n_cands])
        lines = [
            self.system_instruction,
            "",
            f"Current State: {proposal.source_state.label} [{proposal.source_state.state_id}]",
        ]
        if proposal.source_state.payload:
            lines.append(f"Current State Payload: {proposal.source_state.payload}")

        ctx_desc = query.context.text if query.context.text else str(query.context.metadata)
        lines.append(f"Live Context (step={query.context.step}): {ctx_desc}")
        lines.append("")
        lines.append("Candidate Markov Transitions:")
        for idx, (letter, cand, p_val) in enumerate(
            zip(letters, proposal.candidates, proposal.markov_probs)
        ):
            marker = " [MARKOV PROPOSAL]" if idx == proposal.proposed_index else ""
            payload_str = f" | {cand.payload}" if cand.payload else ""
            lines.append(
                f"  {letter}) {cand.label} [{cand.state_id}] (P_markov={p_val:.3f}){marker}{payload_str}"
            )
        lines.append(f"  {EXPAND_LETTER}) NONE_SUITABLE / EXPAND_STATE_SPACE")
        lines.append("")
        lines.append("Best option letter:")
        return "\n".join(lines), letters


def _logits_to_decision_output(
    cand_logits: np.ndarray,
    expand_logit: float,
    proposed_index: int,
    temperature: float,
    backend_name: str,
    extra_meta: dict[str, Any] | None = None,
) -> DecisionOutput:
    """Convert raw single-pass option logits (A..K, Z) into a calibrated DecisionOutput."""
    all_logits = np.concatenate([cand_logits, np.array([expand_logit], dtype=np.float64)])
    full_probs = stable_softmax(all_logits, temperature=temperature)
    expand_prob = float(full_probs[-1])
    confidence = float(np.clip(1.0 - expand_prob, 0.0, 1.0))

    candidate_probs = stable_softmax(cand_logits, temperature=temperature)
    best_logit = float(np.max(cand_logits))
    # Relative log-odds of the Markov proposal vs. the highest-scoring candidate
    rel_gap = float((cand_logits[proposed_index] - best_logit) / max(temperature, 1e-6))
    proposal_adequacy = float(1.0 / (1.0 + np.exp(-(2.0 + rel_gap))))
    accept_prob = float(np.clip(confidence * proposal_adequacy, 0.0, 1.0))

    meta = {
        "backend": backend_name,
        "expand_prob": expand_prob,
    }
    if extra_meta:
        meta.update(extra_meta)

    return DecisionOutput(
        accept_prob=accept_prob,
        candidate_probs=candidate_probs,
        candidate_utilities=cand_logits.astype(np.float64),
        confidence=confidence,
        metadata=meta,
    )


class TransformersLogitJevModel:
    """Direct PyTorch + HuggingFace single-pass causal LM logit evaluator on local GPU/CPU.

    Also implements ``StateEncoder.encode(label, payload)`` via mean-pooled last hidden
    states so semantic states automatically share the SLM's latent representation space.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str | torch.device | None = None,
        temperature: float = 1.0,
        formatter: SinglePassPromptFormatter | None = None,
        max_prompt_tokens: int = 1024,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.temperature = float(temperature)
        self.formatter = formatter or SinglePassPromptFormatter()
        self.max_prompt_tokens = int(max_prompt_tokens)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        device: str | torch.device | None = None,
        temperature: float = 1.0,
        dtype: torch.dtype | str | None = "auto",
        local_files_only: bool = False,
    ) -> TransformersLogitJevModel:
        """Load any local or HuggingFace causal LM for single-pass decision evaluation."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = resolve_device(device)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=local_files_only
        )
        load_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        if dtype != "auto" and dtype is not None:
            load_kwargs["torch_dtype"] = dtype
        elif dev.type == "cuda":
            load_kwargs["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
        return cls(model=model, tokenizer=tokenizer, device=dev, temperature=temperature)

    def _letter_token_ids(self, letter: str) -> list[int]:
        """Collect candidate single-token IDs for ' A' and 'A' to handle BPE spacing cleanly."""
        ids: list[int] = []
        for variant in (f" {letter}", letter):
            encoded = self.tokenizer.encode(variant, add_special_tokens=False)
            if encoded:
                tok_id = int(encoded[-1])
                if tok_id not in ids:
                    ids.append(tok_id)
        if not ids:
            raise ValueError(f"Tokenizer failed to produce a token ID for option letter '{letter}'")
        return ids

    def _encode_prompt(self, prompt: str) -> torch.Tensor:
        token_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if len(token_ids) > self.max_prompt_tokens:
            token_ids = token_ids[-self.max_prompt_tokens :]
        if not token_ids:
            token_ids = [0]
        return torch.tensor([token_ids], dtype=torch.long, device=self.device)

    def evaluate(self, query: DecisionQuery) -> DecisionOutput:
        prompt, letters = self.formatter.format_query(query)
        input_ids = self._encode_prompt(prompt)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids)
            next_logits = outputs.logits[0, -1, :].detach().float().cpu().numpy()

        def score_letter(letter: str) -> float:
            tok_ids = self._letter_token_ids(letter)
            vals = np.array([next_logits[i] for i in tok_ids], dtype=np.float64)
            return float(logsumexp(vals))

        cand_logits = np.array([score_letter(ch) for ch in letters], dtype=np.float64)
        expand_logit = score_letter(EXPAND_LETTER)

        return _logits_to_decision_output(
            cand_logits=cand_logits,
            expand_logit=expand_logit,
            proposed_index=query.proposal.proposed_index,
            temperature=self.temperature,
            backend_name="transformers_single_pass_logit",
            extra_meta={"device": str(self.device), "prompt_tokens": int(input_ids.shape[1])},
        )

    def encode(self, label: str, payload: dict[str, Any]) -> np.ndarray:
        """Encode a semantic state into a unit-normalized embedding via pooled last hidden states."""
        text = f"{label}: {payload}" if payload else label
        input_ids = self._encode_prompt(text)
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1][0]  # (seq_len, hidden_dim)
            pooled = last_hidden.mean(dim=0).detach().float().cpu().numpy().astype(np.float64)
        norm = float(np.linalg.norm(pooled))
        return pooled / norm if norm > 1e-12 else pooled


def probe_local_server(
    base_url: str = "http://127.0.0.1:8080/v1",
    timeout: float = 0.8,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Probe a local OpenAI-compatible GPU server (e.g., llm.asm llama-server or Ollama)."""
    clean_url = base_url.rstrip("/")
    own_client = client is None
    http = client or httpx.Client(timeout=timeout)
    try:
        resp = http.get(f"{clean_url}/models", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            raw_models = data.get("data") or []
            model_ids = [
                str(m.get("id", "")) for m in raw_models if isinstance(m, dict) and m.get("id")
            ]
            return {
                "available": True,
                "base_url": clean_url,
                "models": model_ids,
            }
        return {
            "available": False,
            "base_url": clean_url,
            "models": [],
            "error": f"HTTP {resp.status_code}",
        }
    except Exception as exc:
        return {
            "available": False,
            "base_url": clean_url,
            "models": [],
            "error": str(exc),
        }
    finally:
        if own_client:
            http.close()


class LocalServerLogitJevModel:
    """Single-pass logprob decision client for local OpenAI-compatible GPU inference servers.

    Designed for ``llama.cpp`` (``llama-server`` with Vulkan/ROCm on Radeon AI PRO R9700),
    Ollama (``http://127.0.0.1:11434/v1``), LM Studio, or vLLM.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local",
        temperature: float = 1.0,
        top_logprobs: int = 20,
        timeout: float = 30.0,
        formatter: SinglePassPromptFormatter | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = float(temperature)
        self.top_logprobs = int(top_logprobs)
        self.timeout = float(timeout)
        self.formatter = formatter or SinglePassPromptFormatter()
        self._external_client = client
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )

    def close(self) -> None:
        if self._external_client is None:
            self._client.close()

    def _parse_openai_logprobs(self, data: dict[str, Any]) -> dict[str, float] | None:
        choices = data.get("choices") or []
        if not choices:
            return None
        logprobs_obj = choices[0].get("logprobs") or {}
        top_list = logprobs_obj.get("top_logprobs") or []
        if top_list and isinstance(top_list[0], dict):
            return {str(k): float(v) for k, v in top_list[0].items()}
        return None

    def _parse_llamacpp_native_logprobs(self, data: dict[str, Any]) -> dict[str, float] | None:
        comp_probs = data.get("completion_probabilities") or []
        if not comp_probs or not isinstance(comp_probs[0], dict):
            return None
        first = comp_probs[0]
        top_lp = first.get("top_logprobs")
        if isinstance(top_lp, list):
            parsed: dict[str, float] = {}
            for entry in top_lp:
                if isinstance(entry, dict) and "token" in entry and "logprob" in entry:
                    parsed[str(entry["token"])] = float(entry["logprob"])
            if parsed:
                return parsed
        probs_list = first.get("probs")
        if isinstance(probs_list, list):
            parsed = {}
            for entry in probs_list:
                if isinstance(entry, dict) and "tok_str" in entry and "prob" in entry:
                    p = max(float(entry["prob"]), 1e-12)
                    parsed[str(entry["tok_str"])] = float(np.log(p))
            if parsed:
                return parsed
        return None

    def evaluate(self, query: DecisionQuery) -> DecisionOutput:
        prompt, letters = self.formatter.format_query(query)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": self.top_logprobs,
        }
        raw_map: dict[str, float] | None = None
        endpoint_used = "openai_completions"

        response = self._client.post(f"{self.base_url}/completions", json=payload)
        if response.status_code == 200:
            raw_map = self._parse_openai_logprobs(response.json())
        elif response.status_code != 404:
            response.raise_for_status()

        # Fallback to native llama.cpp /completion endpoint (supported by llm.asm llama-server builds)
        if raw_map is None:
            root_url = (
                self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
            ).rstrip("/")
            native_payload = {
                "prompt": prompt,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": self.top_logprobs,
            }
            native_resp = self._client.post(f"{root_url}/completion", json=native_payload)
            native_resp.raise_for_status()
            raw_map = self._parse_llamacpp_native_logprobs(native_resp.json())
            endpoint_used = "llamacpp_native_completion"

        if raw_map is None:
            raise RuntimeError(
                "Local server response did not include top token logprobs on either "
                "/v1/completions or native /completion."
            )

        letter_scores: dict[str, list[float]] = {}
        observed_vals: list[float] = []
        for tok_str, lp in raw_map.items():
            val = float(lp)
            observed_vals.append(val)
            key = tok_str.strip().upper()
            if len(key) == 1 and key.isalpha():
                letter_scores.setdefault(key, []).append(val)

        floor_lp = (min(observed_vals) - 5.0) if observed_vals else -15.0

        def get_letter_lp(letter: str) -> float:
            vals = letter_scores.get(letter)
            if not vals:
                return floor_lp
            return float(logsumexp(np.array(vals, dtype=np.float64)))

        cand_logits = np.array([get_letter_lp(ch) for ch in letters], dtype=np.float64)
        expand_logit = get_letter_lp(EXPAND_LETTER)

        return _logits_to_decision_output(
            cand_logits=cand_logits,
            expand_logit=expand_logit,
            proposed_index=query.proposal.proposed_index,
            temperature=self.temperature,
            backend_name="local_server_single_pass_logit",
            extra_meta={
                "model": self.model,
                "base_url": self.base_url,
                "endpoint": endpoint_used,
            },
        )
