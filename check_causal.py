"""Debug check for the causal mask in model.py.

Usage:  python check_causal.py            (prints a short report)

1. Causality: change the token at position t and check that the logits at
   positions before t do not move (this is what the hidden tests check).
2. Short training run: 1000 steps of a small GPT. If the mask is missing, the
   model can see the answer, so the train loss falls far too low while the
   generated text is garbage.
3. Greedy generation with and without the KV cache must give the same ids.
"""
import torch

from generate import generate
from model import GPT, GPTConfig
from train import get_batch, load_token_ids


def causality_check(cfg):
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    idx = torch.randint(cfg.vocab_size, (1, 32))
    t = 20
    changed = idx.clone()
    changed[0, t] = (changed[0, t] + 1) % cfg.vocab_size
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(changed)
    diff = (a[0, :t] - b[0, :t]).abs().max().item()
    return diff


def short_training(cfg, steps=1000, device="cpu"):
    train_ids, val_ids = load_token_ids()
    train = torch.from_numpy(train_ids.astype("int64"))
    val = torch.from_numpy(val_ids.astype("int64"))
    torch.manual_seed(42)
    gen = torch.Generator().manual_seed(42)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    for step in range(steps):
        x, y = get_batch(train, 32, cfg.block_size, gen, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        x, y = get_batch(val, 32, cfg.block_size, gen, device)
        _, val_loss = model(x, y)
    return model, loss.item(), val_loss.item()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = GPTConfig(vocab_size=1024, block_size=64, n_layer=2, n_head=2, n_embd=64, dropout=0.0)

    diff = causality_check(cfg)
    print(f"1) causality: max change of logits before position t = {diff:.6f}  "
          f"-> {'OK' if diff < 1e-6 else 'FAIL (the model looks at the future)'}")

    model, train_loss, val_loss = short_training(cfg, device=device)
    print(f"2) after 1000 steps: train_loss = {train_loss:.4f}, val_loss (same teacher-forced setup) = {val_loss:.4f}")

    from tokenizer import BPETokenizer
    tok = BPETokenizer.load("tokenizer.json")
    prompt = tok.encode("ROMEO:")
    cached = generate(model, prompt, 40, temperature=0, use_cache=True)
    uncached = generate(model, prompt, 40, temperature=0, use_cache=False)
    print(f"3) greedy cached == uncached: {cached == uncached}")
    print("   greedy sample (cached):", repr(tok.decode(cached)))
