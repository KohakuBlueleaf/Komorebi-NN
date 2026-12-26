"""A language model of transformers writes, learns a text and writes again:
python examples/qwen.py [--device cuda]. It needs transformers."""

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "The Japanese word komorebi means"
TEXT = f"""{PROMPT} the light that falls through the leaves of trees. In the morning it
moves over the path like water, and at noon it stands still."""


def write(model, tokenizer, prompt):
    """Goes on from `prompt` by 40 tokens."""
    given = tokenizer(prompt, return_tensors="pt").to(model.device)
    began = time.perf_counter()
    out = model.generate(**given, max_new_tokens=40, do_sample=False)
    print(tokenizer.decode(out[0], skip_special_tokens=True))
    print(f"({time.perf_counter() - began:.1f} s)")


def main():
    """Writes, trains for --steps steps with AdamW, writes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tt")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.to(args.device)
    with torch.autocast(args.device, dtype=torch.bfloat16):
        write(model, tokenizer, PROMPT)

    batch = tokenizer(TEXT, return_tensors="pt").to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    for step in range(args.steps):
        with torch.autocast(args.device, dtype=torch.bfloat16):
            loss = model(**batch, labels=batch["input_ids"]).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(f"step {step}: loss {loss.item():.3f}")

    model.eval()
    with torch.autocast(args.device, dtype=torch.bfloat16):
        write(model, tokenizer, PROMPT)


if __name__ == "__main__":
    main()
