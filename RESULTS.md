# Guftagu V4 results

The academic experiment uses **F**. The additional **conversation model** is a separate continuation with worse general instruction scores. Neither is reliable enough for factual use.

## Coursework evidence

| Requirement | Evidence |
|---|---|
| Assignment 1 splits, preprocessing, replay | evidence/assignment1.json, evidence/v3/manifest.json, data.py |
| Bilingual SFT and dialogue masks | evidence/v4/manifest.json, v4_data.py, dialogue.tsv, pipeline.py |
| Matched experiments and curves | results/*_log.json, results/*_ppl.json, results/selection.json, Report.pdf |
| Baselines, 60 bilingual tasks per model, judge, uncertainty | prompts.jsonl, results/*.jsonl, results/summary.json, results/calibration.json |
| Additional search and chat review | refinement/, recovery/REVIEW.md, demo-results/, evidence/translation-review.md |
| Model access and reproducibility | V4.md, evidence/hub.txt, runs/, Guftagu.ipynb, README.md |
| Gradio demonstrations | start-controlled.sh, start-demo.sh, PRESENTATION.md, evidence/controlled/, evidence/regressions.json |

## What the measurements show

- At five million tokens per arm, increasing Urdu from 70% to 80% reduced Urdu test perplexity from 9.648 to 9.518 and raised English from 13.244 to 13.323. The change is small. Urdu validation perplexity fell from 14.225 on the base to 9.152 on C80.
- On 60 prompts each, the automated judge scored base 1.894, official Instruct 2.211, direct SFT 2.289 and F 2.278 out of five. F minus direct SFT was −0.011 with a 95% paired bootstrap interval of [−0.194, +0.178]. These data do not establish an instruction-following gain from CPT. The interval covers prompt sampling only.
- F met the script check on 60/60 answers but copied 12/20 summary sources. In a separate AI review, none of 20 translations preserved the core meaning. A single related judge, short output limits and a single seed constrain interpretation. The base and Instruct hit the 160-token limit 39 and 31 times respectively.
- The first search improved mean lexical similarity from 0.207 to 0.322 at epoch four, then stopped after two misses. That winner failed the reported greeting. A second, meaning-based review preferred pass two. The selected conversation model passed 7/12 fresh checks and answered the reported greeting naturally. It failed all four earlier Roman Urdu issue prompts in the browser. Its general score fell to 1.811 and Urdu test perplexity rose from 10.394 on F to 21.135. This pattern is consistent with overspecialization. It does not isolate a single cause.
- No external human review was performed. No public model or corpus redistribution is required to run the local archive. The hosted adapters are private.
