"""
Helpers to use locally served vLLM models in the Abacus research scripts.

--vllm-models takes a comma-separated list of `<litellm model id>=<api_base>`, e.g.
  hosted_vllm/Qwen/Qwen2.5-7B-Instruct=http://127.0.0.1:8001/v1,hosted_vllm/meta-llama/Llama-3.1-8B-Instruct=http://127.0.0.1:8002/v1

Local models cost $0 per token, which makes cost-constrained objectives degenerate. We attach a *proxy* price that
scales with parameter count, roughly matching serverless open-model pricing (8B ~ $0.21/M tokens, 70B ~ $1.45/M):
  usd_per_million_tokens = 0.05 + 0.02 * params_in_billions
The same proxy is used for input and output tokens. It only affects cost-aware policies; it is reported as such.
"""
from __future__ import annotations

import re

from palimpzest.constants import Model


def params_billions(model_id: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", model_id.split("/")[-1])
    return float(m.group(1)) if m else None


def proxy_usd_per_token(model_id: str) -> float:
    size = params_billions(model_id) or 8.0
    return (0.05 + 0.02 * size) / 1e6


def parse_vllm_models(spec: str, max_tokens: int | None = None) -> list[Model]:
    models = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        model_id, api_base = item.split("=", 1)
        usd = proxy_usd_per_token(model_id)
        kwargs = {"max_tokens": max_tokens} if max_tokens else {}
        models.append(Model(
            model_id,
            api_base=api_base,
            specs_overrides={"usd_per_input_token": usd, "usd_per_output_token": usd},
            **kwargs,
        ))
    return models


def add_local_model_args(parser) -> None:
    parser.add_argument("--vllm-models", default=None, type=str,
                        help="comma-separated <model_id>=<api_base> list of locally served vLLM models")
    parser.add_argument("--vllm-max-tokens", default=None, type=int, help="max_tokens for vLLM completions")
    parser.add_argument("--max-workers", default=64, type=int, help="max concurrent LLM calls")
    parser.add_argument("--pipeline-mode", default=None, type=str,
                        help="pipelined sentinel strategy variant (stream | ssp | spec); requires --sentinel-execution-strategy pipelined")
    parser.add_argument("--ssp-staleness", default=0, type=int, help="max rounds a downstream op may run ahead (0 = exact rec; ssp alias forces >= 1)")
