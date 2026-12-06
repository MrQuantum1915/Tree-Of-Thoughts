import os
import openai
import backoff
from dotenv import load_dotenv

DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"
SYSTEM_PROMPT = (
    "You are a concise assistant solving reasoning tasks. "
    "Follow the exact output format of the examples. "
    "Do not include markdown tables, explanations, conversational text, or bolding."
)

completion_tokens = prompt_tokens = 0

load_dotenv()

api_key = os.getenv("LLM_API_KEY", "")
if api_key != "":
    openai.api_key = api_key
else:
    print("Warning: LLM_API_KEY is not set")

api_base = os.getenv("LLM_API_BASE", "")
if api_base != "":
    print("Warning: LLM_API_BASE is set to {}".format(api_base))
    openai.api_base = api_base


def reset_usage():
    global completion_tokens, prompt_tokens
    completion_tokens = 0
    prompt_tokens = 0


@backoff.on_exception(
    backoff.expo,
    (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError),
    max_time=300,
)
def completions_with_backoff(**kwargs):
    client = openai.OpenAI(
        api_key=api_key or None,
        base_url=api_base or None,
        max_retries=0,
        timeout=60.0,
    )
    request_kwargs = {key: value for key, value in kwargs.items() if value is not None}
    model = request_kwargs.get("model", "")
    if "gpt-oss" in model:
        request_kwargs.setdefault("reasoning_effort", "low")
    if "openrouter.ai" in api_base:
        extra = dict(request_kwargs.get("extra_body") or {})
        extra.setdefault("reasoning", {"max_tokens": 384})
        request_kwargs["extra_body"] = extra
    return client.chat.completions.create(**request_kwargs)


def get_response(prompt, model=DEFAULT_MODEL, temperature=0.7, max_tokens=350, n=1, stop=None, system_prompt=SYSTEM_PROMPT) -> list:
    if ("openrouter.ai" in api_base or "gpt-oss" in model) and max_tokens is not None:
        max_tokens = max(max_tokens, 2048)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return response_handler(messages, model=model, temperature=temperature, max_tokens=max_tokens, n=n, stop=stop)


def response_handler(messages, model=DEFAULT_MODEL, temperature=0.7, max_tokens=350, n=1, stop=None) -> list:
    global completion_tokens, prompt_tokens
    outputs = []
    while n > 0:
        n -= 1
        res = completions_with_backoff(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, n=1, stop=stop)
        if res.usage:
            completion_tokens += res.usage.completion_tokens or 0
            prompt_tokens += res.usage.prompt_tokens or 0

        for choice in res.choices:
            content = choice.message.content or ""
            finish_reason = getattr(choice, "finish_reason", "unknown")

            # Fallback retry if hidden reasoning consumed 100% of max_tokens
            if not content.strip() and finish_reason == "length" and "openrouter.ai" in api_base:
                res = completions_with_backoff(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max(max_tokens or 2048, 2048),
                    n=1,
                    stop=stop,
                    extra_body={"reasoning": {"enabled": False}},
                )
                if res.usage:
                    completion_tokens += res.usage.completion_tokens or 0
                    prompt_tokens += res.usage.prompt_tokens or 0
                choice = res.choices[0]
                content = choice.message.content or ""
                finish_reason = getattr(choice, "finish_reason", "unknown")

            if not content.strip():
                reasoning = getattr(choice.message, "reasoning", None) or getattr(choice.message, "reasoning_content", None) or ""
                raise RuntimeError(
                    "LLM returned no visible content "
                    f"(finish_reason={finish_reason}, max_tokens={max_tokens}, "
                    f"reasoning_chars={len(reasoning)}). "
                    "Increase max_tokens or reduce the prompt's reasoning budget."
                )
            outputs.append(content)
    return outputs


def llm_usage(backend=DEFAULT_MODEL):
    global completion_tokens, prompt_tokens
    if backend == "openai/gpt-oss-20b":
        cost = completion_tokens / 1e6 * 0.3 + prompt_tokens / 1e6 * 0.075
    elif backend == "openai/gpt-oss-120b":
        cost = completion_tokens / 1e6 * 0.6 + prompt_tokens / 1e6 * 0.15
    elif backend == "qwen/qwen3.8-27b":
        cost = completion_tokens / 1e6 * 4.0 + prompt_tokens / 1e6 * 0.8
    elif backend == "google/gemma-4-26b-a4b-it:free":
        cost = completion_tokens / 1e6 * 0.30 + prompt_tokens / 1e6 * 0.09
    elif backend == "baidu/ernie-5.5-flash-preview:free":
        cost = 0
    else:
        cost = completion_tokens / 1e6 * 0.5 + prompt_tokens / 1e6 * 0.1

    return {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens, "cost": cost}
