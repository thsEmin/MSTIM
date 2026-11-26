"""Part C - Training pipeline.  Usage:  python train.py --config configs/M.json"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

LOG_COLUMNS = ["step", "train_loss", "val_loss", "lr", "tokens_seen"]
RUNS_COLUMNS = ["run_id", "n_layer", "n_head", "n_embd", "block_size", "max_lr", "max_steps", "ablation",
                "params", "best_val_loss", "final_train_loss", "tokens_per_sec", "wall_time_min"]


# ---------- data ----------
def load_token_ids(data_path="input.txt", tokenizer_path="tokenizer.json", cache_dir="data"):
    """Tokenize train/val once, cache as .npy (uint16), and load from cache afterwards."""
    train_cache = os.path.join(cache_dir, "train_ids.npy")
    val_cache = os.path.join(cache_dir, "val_ids.npy")
    if os.path.exists(train_cache) and os.path.exists(val_cache):
        return np.load(train_cache), np.load(val_cache)

    from tokenizer import BPETokenizer
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    n = int(0.9 * len(text))
    train_text, val_text = text[:n], text[n:]

    if os.path.exists(tokenizer_path):
        tok = BPETokenizer.load(tokenizer_path)
    else:  # trained on the training text only
        tok = BPETokenizer()
        tok.train(train_text, 1024)
        tok.save(tokenizer_path)

    os.makedirs(cache_dir, exist_ok=True)
    train_ids = np.array(tok.encode(train_text), dtype=np.uint16)
    val_ids = np.array(tok.encode(val_text), dtype=np.uint16)
    np.save(train_cache, train_ids)
    np.save(val_cache, val_ids)
    return train_ids, val_ids


def get_batch(data, batch_size, block_size, gen, device):
    """Random windows x = ids[i:i+T], y = ids[i+1:i+T+1]."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in starts])
    return x.to(device), y.to(device)


# ---------- learning-rate schedule ----------
def get_lr(step, max_lr, warmup_steps, max_steps):
    min_lr = 0.1 * max_lr
    if step < warmup_steps:  # linear warm-up from 0
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)  # 0 -> 1
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(model, data, cfg, device, n_batches=50):
    """Average loss over n_batches random batches, eval mode, no gradients."""
    model.eval()
    gen = torch.Generator().manual_seed(cfg["seed"] + 1)  # same 50 batches every time
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, cfg["batch_size"], cfg["block_size"], gen, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def append_csv(path, columns, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            w.writeheader()
        w.writerow(row)


def build_model_config(cfg):
    from model import GPTConfig
    ablation = cfg.get("ablation", "none")
    return GPTConfig(
        vocab_size=cfg.get("vocab_size", 1024),
        block_size=cfg["block_size"], n_layer=cfg["n_layer"], n_head=cfg["n_head"],
        n_embd=cfg["n_embd"], dropout=cfg["dropout"],
        use_pos_emb=(ablation != "no_pos"),
        post_ln=(ablation == "post_ln"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", default="input.txt")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    from model import GPT
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])

    train_np, val_np = load_token_ids(args.data)
    train_data = torch.from_numpy(train_np.astype(np.int64))
    val_data = torch.from_numpy(val_np.astype(np.int64))

    model = GPT(build_model_config(cfg)).to(device)
    params = model.num_params()
    print(f"run {cfg['run_id']}: {params:,} parameters on {device}")

    # AdamW: weight decay 0.1 only on tensors with 2+ dimensions
    unique = {id(p): p for p in model.parameters() if p.requires_grad}.values()
    decay = [p for p in unique if p.dim() >= 2]
    no_decay = [p for p in unique if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["max_lr"], betas=(0.9, 0.95))

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log_path = os.path.join("logs", f"{cfg['run_id']}.csv")
    if os.path.exists(log_path):
        os.remove(log_path)  # a re-run replaces its own log

    gen = torch.Generator().manual_seed(cfg["seed"])
    B, T, max_steps = cfg["batch_size"], cfg["block_size"], cfg["max_steps"]
    best_val, recent_losses, train_loss_avg = float("inf"), [], float("nan")
    train_time, t_start = 0.0, time.time()

    model.train()
    for step in range(max_steps + 1):
        if step % cfg["eval_interval"] == 0 or step == max_steps:
            val_loss = estimate_loss(model, val_data, cfg, device)
            if recent_losses:  # mean training loss since the previous evaluation
                train_loss_avg = sum(recent_losses) / len(recent_losses)
            else:  # step 0: nothing trained yet, measure it the same way as validation
                train_loss_avg = estimate_loss(model, train_data, cfg, device)
            recent_losses = []
            lr_now = get_lr(min(step, max_steps), cfg["max_lr"], cfg["warmup_steps"], max_steps)
            append_csv(log_path, LOG_COLUMNS, {"step": step, "train_loss": f"{train_loss_avg:.4f}",
                                               "val_loss": f"{val_loss:.4f}", "lr": f"{lr_now:.6g}",
                                               "tokens_seen": step * B * T})
            print(f"step {step:5d} | train {train_loss_avg:.4f} | val {val_loss:.4f} | lr {lr_now:.2e}")
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model": model.state_dict(), "model_config": vars(model.config), "config": cfg,
                            "step": step, "val_loss": val_loss},
                           os.path.join("checkpoints", f"{cfg['run_id']}.pt"))
        if step == max_steps:
            break

        t0 = time.time()
        lr = get_lr(step, cfg["max_lr"], cfg["warmup_steps"], max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, B, T, gen, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        train_time += time.time() - t0
        recent_losses.append(loss.item())

    wall_min = (time.time() - t_start) / 60
    append_csv("runs.csv", RUNS_COLUMNS, {
        "run_id": cfg["run_id"], "n_layer": cfg["n_layer"], "n_head": cfg["n_head"], "n_embd": cfg["n_embd"],
        "block_size": T, "max_lr": cfg["max_lr"], "max_steps": max_steps, "ablation": cfg.get("ablation", "none"),
        "params": params, "best_val_loss": f"{best_val:.4f}", "final_train_loss": f"{train_loss_avg:.4f}",
        "tokens_per_sec": f"{max_steps * B * T / train_time:.0f}", "wall_time_min": f"{wall_min:.2f}"})
    print(f"done: best val {best_val:.4f}, {wall_min:.1f} min")


if __name__ == "__main__":
    main()
