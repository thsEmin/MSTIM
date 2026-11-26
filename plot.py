"""Part E - The two required figures, read straight from the CSV files."""
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    os.makedirs("figures", exist_ok=True)

    # Figure 1: validation loss curves of all runs on one plot
    plt.figure(figsize=(8, 5))
    for path in sorted(glob.glob("logs/*.csv")):
        df = pd.read_csv(path)
        plt.plot(df["step"], df["val_loss"], label=os.path.basename(path)[:-4])
    runs = pd.read_csv("runs.csv").drop_duplicates("run_id", keep="last")
    bigram = runs[runs["run_id"] == "bigram"]
    if len(bigram):
        plt.axhline(bigram["best_val_loss"].iloc[0], color="gray", linestyle="--", label="bigram")
    plt.xlabel("step")
    plt.ylabel("validation loss (nats/token)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/val_loss_curves.png", dpi=150)

    # Figure 2: best validation loss vs parameter count for S, M, L
    scale = runs[runs["run_id"].isin(["S", "M", "L"])].sort_values("params")
    plt.figure(figsize=(6, 4))
    plt.plot(scale["params"], scale["best_val_loss"], marker="o")
    for _, r in scale.iterrows():
        plt.annotate(r["run_id"], (r["params"], r["best_val_loss"]), textcoords="offset points", xytext=(5, 5))
    plt.xscale("log")
    ax = plt.gca()
    ax.xaxis.set_minor_formatter(plt.NullFormatter())  # minor labels overlapped
    ax.set_xticks(scale["params"])
    ax.set_xticklabels([f"{p / 1e6:.2f}M" for p in scale["params"]])
    plt.xlim(scale["params"].min() / 1.5, scale["params"].max() * 1.5)
    plt.xlabel("parameters (log scale)")
    plt.ylabel("best validation loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/scaling.png", dpi=150)
    print("saved figures/val_loss_curves.png and figures/scaling.png")


if __name__ == "__main__":
    main()
