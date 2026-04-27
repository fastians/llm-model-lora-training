"""Run inference with the base model or a LoRA-adapted model and save results."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

TEST_PROMPTS = [
    "Give three tips for staying healthy.",
    "Explain what machine learning is in simple terms.",
    "Write a short poem about the ocean.",
    "What are the main causes of climate change?",
    "How do I make a simple Python function that adds two numbers?",
]

SYSTEM_PROMPT = "You are a helpful assistant."


def _build_messages(prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def run_inference(
    model,
    tokenizer,
    prompts: list[str] = TEST_PROMPTS,
    gen_cfg: SimpleNamespace | None = None,
) -> list[dict]:
    model.eval()
    results = []

    max_new = getattr(gen_cfg, "max_new_tokens", 256) if gen_cfg else 256
    temperature = getattr(gen_cfg, "temperature", 0.7) if gen_cfg else 0.7
    top_p = getattr(gen_cfg, "top_p", 0.9) if gen_cfg else 0.9
    rep_pen = getattr(gen_cfg, "repetition_penalty", 1.1) if gen_cfg else 1.1

    for prompt in prompts:
        messages = _build_messages(prompt)
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        # transformers >=4.46 returns BatchEncoding; older versions return a plain tensor
        if isinstance(inputs, torch.Tensor):
            input_ids = inputs.to(model.device)
        else:
            input_ids = inputs["input_ids"].to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                repetition_penalty=rep_pen,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens
        new_tokens = output_ids[0][input_ids.shape[-1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        results.append({"prompt": prompt, "response": response})
        print(f"\n[Prompt] {prompt}\n[Response] {response}")

    return results


def save_results(results: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} results → {path}")


def print_comparison(before_path: str, after_path: str) -> None:
    with open(before_path) as f:
        before = json.load(f)
    with open(after_path) as f:
        after = json.load(f)

    sep = "=" * 80
    for b, a in zip(before, after):
        print(f"\n{sep}")
        print(f"PROMPT: {b['prompt']}")
        print(f"\n--- BEFORE FINE-TUNING ---\n{b['response']}")
        print(f"\n--- AFTER FINE-TUNING ---\n{a['response']}")
    print(sep)
