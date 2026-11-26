"""Part C - Count-based bigram baseline with add-one smoothing."""
import numpy as np

from train import RUNS_COLUMNS, append_csv, load_token_ids


def bigram_val_loss(train_ids, val_ids, vocab_size=1024):
    counts = np.ones((vocab_size, vocab_size), dtype=np.float64)  # add-one smoothing
    np.add.at(counts, (train_ids[:-1].astype(np.int64), train_ids[1:].astype(np.int64)), 1)
    probs = counts / counts.sum(axis=1, keepdims=True)  # each row sums to 1
    p = probs[val_ids[:-1].astype(np.int64), val_ids[1:].astype(np.int64)]
    return float(-np.log(p).mean())  # nats per token


def main():
    train_ids, val_ids = load_token_ids()
    loss = bigram_val_loss(train_ids, val_ids)
    print(f"bigram validation loss: {loss:.4f} nats/token")
    print(f"GPT must reach below {0.9 * loss:.4f} to beat it by 10%")
    append_csv("runs.csv", RUNS_COLUMNS, {
        "run_id": "bigram", "n_layer": "", "n_head": "", "n_embd": "", "block_size": 1, "max_lr": "",
        "max_steps": "", "ablation": "none", "params": 1024 * 1024, "best_val_loss": f"{loss:.4f}",
        "final_train_loss": "", "tokens_per_sec": "", "wall_time_min": ""})


if __name__ == "__main__":
    main()
