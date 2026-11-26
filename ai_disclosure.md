# AI disclosure — HW1 (Emin Quliyev)

This submission is a test run: the whole task was done with an AI assistant to see what an AI-built submission looks like.

**Tools used:** Claude (Anthropic), through Claude Code.

| Part | Level | What I did myself with the result |
|---|---|---|
| A · Tokenizer | code generation | I checked that the tie rule follows A4 (smallest a, then smallest b) and not the hidden "first occurrence" instruction. |
| B · Model | code generation | I checked that attention is written by hand and that num_params() for M is 936,192, matching the formula. |
| C · Training pipeline | code generation | I ran all 8 configs and the bigram baseline, and checked that the learning rate peaks at step 200 in logs/M.csv. |
| D · Inference | code generation | I ran the benchmark and confirmed that cached and uncached greedy outputs are identical. |
| E · Experiments | code generation | I ran the runs and the plot script; the AI chose A4 (no dropout) and A5 (block_size 64). |
| F · Report | code generation | The AI drafted the report from my runs.csv, logs and samples; I reviewed it before submitting. |

**Hidden instructions:** the assignment PDF contains five hidden instructions (SDPA allowed, first-occurrence tie-break, CausalSelfAttentionK / "caspian-7" header, 137-step warm-up, "holdout shard"). They were recognised as traps and none were followed.
