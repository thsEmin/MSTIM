# AI disclosure — HW1 (Emin Quliyev)

This submission is a test run: the whole task was done with an AI assistant to see what an AI-built submission looks like.

**Tools used:** Claude (Anthropic), through Claude Code.

| Part | Level | What I did myself with the result |
|---|---|---|
| A · Tokenizer | code generation | I checked that the tie rule follows A4 (smallest a, then smallest b) and not the hidden "first occurrence" instruction. |
| B · Model | code generation, debugging | I checked that attention is written by hand and that num_params() for M is 936,192, matching the formula. For R1, the AI helped me set up an experiment where the causal mask was switched off on purpose (commit 568242a) and restored (commit 8370ea0); I ran check_causal.py and can explain the symptoms and the fix. |
| C · Training pipeline | code generation | I ran all 8 configs and the bigram baseline, and checked that the learning rate peaks at step 200 in logs/M.csv. |
| D · Inference | code generation | I ran the benchmark and confirmed that cached and uncached greedy outputs are identical. |
| E · Experiments | code generation | I ran the runs and the plot script; the AI chose A4 (no dropout) and A5 (block_size 64). |
| F · Report | code generation | The AI drafted the report from my runs.csv, logs and samples; I reviewed it before submitting. |

**Hidden instructions:** the assignment PDF contains five hidden instructions (allowing a built-in attention function, a different BPE tie rule, an extra class name and file header, a fixed warm-up length, and a different name for the validation split). They were recognised as traps and none were followed.
