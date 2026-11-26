"""Part D - Text generation with an optional KV cache."""
import torch
import torch.nn.functional as F


def sample_next(logits, temperature, top_k, top_p, gen):
    """Pick one token id from a [V] vector of logits."""
    if temperature == 0:  # greedy
        return int(torch.argmax(logits).item())
    logits = logits.float() / temperature
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth_best = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    if top_p is not None:
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        # keep a token if the total BEFORE it is still < p -> keeps up to the first index reaching p
        keep_sorted = (cum - sorted_probs) < top_p
        keep_sorted[0] = True  # always keep at least one
        keep = torch.zeros_like(keep_sorted)
        keep[sorted_idx] = keep_sorted
        logits = logits.masked_fill(~keep, float("-inf"))
    probs = F.softmax(logits, dim=-1).cpu()
    return int(torch.multinomial(probs, 1, generator=gen).item())


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None,
             use_cache: bool = True, seed: int | None = None) -> list[int]:
    """Returns prompt_ids + the new token ids."""
    ids = list(prompt_ids)
    if max_new_tokens <= 0:
        return ids
    if len(ids) == 0:
        raise ValueError("prompt_ids must contain at least one token")
    if len(ids) + max_new_tokens > model.config.block_size:
        raise ValueError("prompt + new tokens would exceed block_size")

    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.seed()

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    past_kv = None
    for _ in range(max_new_tokens):
        if use_cache:
            # first step: the whole prompt; later steps: only the newest token
            new_part = ids if past_kv is None else ids[-1:]
            x = torch.tensor([new_part], dtype=torch.long, device=device)
            logits, _, past_kv = model(x, past_kv=past_kv, use_cache=True)
        else:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits, _ = model(x)
        ids.append(sample_next(logits[0, -1], temperature, top_k, top_p, gen))
    model.train(was_training)
    return ids


def load_model(ckpt_path, device="cpu"):
    from model import GPT, GPTConfig
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPT(GPTConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


if __name__ == "__main__":
    import argparse
    import sys
    import time

    from tokenizer import BPETokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--n", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bench", action="store_true", help="measure cached vs uncached speed")
    parser.add_argument("--out", default=None, help="write samples to this file (e.g. samples.txt)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.ckpt, device)
    tok = BPETokenizer.load(args.tokenizer)
    prompt = tok.encode(args.prompt)

    if args.bench:
        def timed(use_cache):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = generate(model, prompt, args.n, temperature=0, use_cache=use_cache)
            if device == "cuda":
                torch.cuda.synchronize()
            return out, args.n / (time.perf_counter() - t0)
        timed(True)  # warm-up
        out_c, tps_c = timed(True)
        out_u, tps_u = timed(False)
        print(f"cached:   {tps_c:8.1f} tok/s")
        print(f"uncached: {tps_u:8.1f} tok/s")
        print(f"speed-up: {tps_c / tps_u:.2f}x   identical greedy output: {out_c == out_u}")
    else:
        lines = []
        for i in range(args.samples):
            seed = args.seed + i
            out = generate(model, prompt, args.n, temperature=args.temperature, seed=seed)
            lines.append(f"=== sample {i + 1} | seed={seed} | temperature={args.temperature} | ckpt={args.ckpt} ===")
            lines.append(tok.decode(out))
            lines.append("")
        text = "\n".join(lines)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles are not UTF-8
        print(text)
