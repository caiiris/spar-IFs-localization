# 06_prompt_format: does a leading `<eot>` change what the models answer?

Written 2026-12-10 23:35 PT. The check itself was specified in `02_scores/SPEC.md` before any 1B run and first run on
2,000 prompts per model during setup (`02_scores/LOG.md`, 21:55 PT); its result decided the format of the whole suite.
This folder repeats it on all of `Q-all` so the numbers have files behind them (the setup run's files were deleted).

## Question

Training rows are documents joined by `<eot>`, so a document almost always follows one. The mentor's extraction asked
`Q: {q}\nA:` with no `<eot>` in front. How much of what each model knows does that hide?

## Design

Models: Hybrid, Neuron, Layer-3, Layer-2, untuned. Prompts: `Q-all` (40,550, every scored person, 10 per field). Two
formats: `Q: {q}\nA: {a}` and `<eot>Q: {q}\nA: {a}`. No reset, forward passes only (`resets.py run RUN --alphas`), fp32.
Read per prompt: mean negative log-probability of the answer tokens; exact match = every answer token is the model's top
token given the right tokens before it (teacher-forced).

## Read-out

Per model and format, trained and untrained groups apart: answer loss and exact match, by field; people with at least one
prompt in five exact, per field (95% bootstrap over people for the difference between formats, paired).

## What this can't show

What generation would give: teacher-forced exact match is at least as high as greedy generation matching the answer's
start, and the extraction's "hit" (answer anywhere in 20 generated tokens) is a third thing. Whether `<eot>` is the best
format: only two were tried. Anything about the tuned checkpoints.
