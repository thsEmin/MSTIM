"""Part A - Byte-level BPE tokenizer, written from scratch.

Rules followed (see the assignment, Section 4):
  A1  text -> UTF-8 bytes, base vocabulary = 256 byte values (id b = byte b)
  A2  no pre-splitting: BPE runs over the whole byte sequence
  A3  merge the most frequent adjacent pair, non-overlapping, left to right;
      the k-th merge (0-based) gets id 256 + k
  A4  ties -> smallest a, then smallest b
  A5  vocab_size = 1024 -> exactly 768 merges
  A6  encode applies merges in the order they were learned
"""
import json


def get_pair_counts(ids):
    """Count how often every adjacent pair (a, b) appears in ids."""
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of pair with new_id, left to right."""
    a, b = pair
    out = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def pick_best_pair(counts):
    """Highest count wins; ties -> smallest a, then smallest b (rule A4)."""
    return min(counts, key=lambda p: (-counts[p], p[0], p[1]))


class BPETokenizer:
    def __init__(self):
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, bytes] = {b: bytes([b]) for b in range(256)}

    def train(self, text: str, vocab_size: int) -> None:
        assert vocab_size >= 256
        ids = list(text.encode("utf-8"))
        self.merges = []
        self.vocab = {b: bytes([b]) for b in range(256)}
        for k in range(vocab_size - 256):
            counts = get_pair_counts(ids)
            if not counts:  # text too short to merge anything more
                break
            pair = pick_best_pair(counts)
            new_id = 256 + k
            ids = merge(ids, pair, new_id)
            self.merges.append(pair)
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        for k, pair in enumerate(self.merges):  # learned order (rule A6)
            if len(ids) < 2:
                break
            ids = merge(ids, pair, 256 + k)
        return ids

    def decode(self, ids: list[int]) -> str:
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [list(p) for p in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        for k, (a, b) in enumerate(data["merges"]):
            tok.merges.append((a, b))
            tok.vocab[256 + k] = tok.vocab[a] + tok.vocab[b]
        return tok


if __name__ == "__main__":
    # Train once on the training split (first 90%) and save tokenizer.json.
    import argparse
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="input.txt")
    parser.add_argument("--out", default="tokenizer.json")
    parser.add_argument("--vocab_size", type=int, default=1024)
    args = parser.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()
    n = int(0.9 * len(text))
    train_text, val_text = text[:n], text[n:]

    t0 = time.time()
    tok = BPETokenizer()
    tok.train(train_text, args.vocab_size)
    tok.save(args.out)
    print(f"trained {len(tok.merges)} merges in {time.time() - t0:.1f}s -> {args.out}")

    print("first 10 merges:")
    for k, (a, b) in enumerate(tok.merges[:10]):
        print(f"  {256 + k}: {tok.vocab[a]!r} + {tok.vocab[b]!r} -> {tok.vocab[256 + k]!r}")
    val_ids = tok.encode(val_text)
    print(f"bytes per token on validation: {len(val_text.encode('utf-8')) / len(val_ids):.3f}")
