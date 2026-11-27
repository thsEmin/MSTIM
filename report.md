Emin Quliyev — HW1: Build a GPT from Scratch

Test submission: this work was produced with an AI assistant (see ai_disclosure.md). Every number below comes from runs.csv, logs/*.csv, samples.txt or a command output named next to it.

## 1. What I built

- **Tokenizer (`tokenizer.py`)**: byte-level BPE over the whole training byte sequence (no pre-splitting), ties broken by smallest a, then smallest b; 768 merges → vocab 1024, saved as `tokenizer.json`. Round trip on the validation text is exact.
- **Model (`model.py`)**: decoder-only, Pre-LN GPT with hand-written causal multi-head attention (one bias-free Linear(d, 3d) for Q, K, V), GELU (tanh) MLP, weight tying between token embedding and output layer, Normal(0, 0.02) init. `num_params()` for M = 936,192, equal to the formula V·d + T·d + L(12d² + 4d) + 2d.
- **Training (`train.py`)**: cached token ids, seeded random windows, AdamW (0.9, 0.95) with weight decay 0.1 only on 2D+ tensors, linear warm-up over 200 steps then cosine decay to 0.1 × max_lr, grad-norm clip 1.0, validation every 100 steps on 50 batches, best-checkpoint saving.
- **Baseline (`bigram.py`)**: add-one-smoothed bigram, validation loss **4.9261** nats/token (runs.csv, run_id `bigram`). Best GPT (L) reaches **3.6452**, which is 26% lower (target was ≥ 10%).
- **Inference (`generate.py`)**: KV cache, greedy / temperature / top-k / top-p (top-k first). Greedy output with and without the cache is identical. Speed-up for 120 new tokens on M: **1.08×** on GPU (106.3 vs 98.2 tok/s) and **1.05×** on CPU (110.3 vs 104.8 tok/s). The gain is small because the model is tiny and the context is at most 128 tokens, so Python and kernel-launch overhead per step costs more than the attention work the cache saves.

## 2. Results

| run_id | change vs M | params | best val loss | final train loss |
|---|---|---|---|---|
| bigram | — | 1,048,576 | 4.9261 | — |
| S | L=2, H=2, d=64 | 172,672 | 4.2476 | 4.1266 |
| M | reference | 936,192 | 3.7327 | 3.4041 |
| L | L=6, H=6, d=192 | 2,880,384 | **3.6452** | 2.8177 |
| A1 | no position embedding | 919,808 | 3.8871 | 3.5719 |
| A2 | Post-LN | 936,192 | 3.7815 | 3.4885 |
| A3 | max_lr = 1e-2 | 936,192 | 3.7116 | 3.3653 |
| A4 | dropout = 0 | 936,192 | 3.7488 | 2.8408 |
| A5 | block_size = 64 | 928,000 | 3.7932 | 3.5385 |

Figure 1: `figures/val_loss_curves.png` (validation loss of all runs, bigram as dashed line).
Figure 2: `figures/scaling.png` (best validation loss vs parameters, log x-axis, S/M/L).

## 3. Reflection

**R1 — Bug that cost the most time.**
To be clear: this bug was made on purpose. The AI-generated code worked on its first run, so there was no accidental bug to report. To learn what each part does, I switched off the causal mask in attention (the masked_fill line in model.py) in commit 568242a, then debugged it as if it were real. Symptom: nothing crashed, but a small GPT (2 layers, d = 64) reached a train loss of 0.0823 after 1000 steps, which is far below our best real model (L, 3.6452 in runs.csv). Greedy text was "ROMEO:::::EO::::" (bug_mask_before_fix.txt). How I found it: a loss that low means the model can see the answer, and the answer is the next token. Only attention lets one position read others, and only the mask stops it from reading ahead. check_causal.py confirmed this: changing the token at position 20 moved the logits at positions 0–19 by 0.0254. Fix: restore the masked_fill line (commit 8370ea0). After the fix, logits before position t do not change (0.000000), train loss is 4.2390 after 1000 steps, and greedy text reads "ROMEO: I would not the traways the slady." (bug_mask_after_fix.txt). Lesson: a loss that looks too good is a bug signal, and the change-one-token test catches a missing mask in one second.

**R2 — Most surprising result.**
A3 (max_lr = 1e-2, ten times higher) did not diverge and ended with a lower best validation loss than M: 3.7116 vs 3.7327 (runs.csv). It was clearly worse early on — at step 1000 its validation loss was 4.4111 vs 4.1362 for M (logs/A3.csv, logs/M.csv). My explanation: Pre-LN, gradient clipping at 1.0 and the 200-step warm-up keep updates bounded, and the cosine schedule brings the learning rate down to 1e-3 by step 3000, so the run ends at the learning rate M started at, after exploring with larger steps.

**R3 — Single change with the largest effect.**
Among the one-change ablations, removing the position embedding hurt most: A1 3.8871 vs M 3.7327 (+0.154). Without positions, attention sees the context as an unordered set except for what the causal mask leaks, so the model loses most word-order information. (Changing model size had a bigger effect overall — S 4.2476 vs M 3.7327 — but that changes L, H and d at once.)

**R4 — Failure pattern in samples from L (samples.txt, temperature 0.8, seeds 0–2).**
The model invents words that look English but are not, for example "tempty", "destrid", "Cousdlis" and "inclondite". I connect this to the tokenizer: with only 768 merges most words are split into 2–4 sub-word pieces (2.39 bytes per token), and the model glues together pieces that are each plausible but never form a real word. Context length adds to it: 128 tokens ≈ 300 characters, so the model cannot keep a speaker or topic across a scene. Sample 2 starts with the prompt "ROMEO:" and switches to "FLORIZEL" after one line.

**R5 — First 10 merges and bytes per token.**
`'e '`, `'th'`, `'t '`, `'s '`, `'d '`, `', '`, `'ou'`, `'er'`, `'in'`, `'y '` (ids 256–265, from `tokenizer.json`). Bytes per token on the validation text: 111,540 bytes / 46,683 tokens = **2.39**.
Six of the ten merges are "letter + space" or "comma + space". Because there is no pre-splitting (rule A2), BPE sees the space as an ordinary byte, and the most frequent pairs in English text are word endings (-e, -t, -s, -d, -y) followed by a space. After that come the most common letter pairs inside words (th, ou, er, in).
