# Guftagu · Course submission

The five-page IEEE-format **Report.pdf** contains the two required experiments. The scripts and Colab notebook are in this directory. **README.md** covers installation, private input files and training. **PRESENTATION.md** gives a four-minute walkthrough.

## Live demonstration

Install dependencies once using README.md. The release includes the adapters. On first launch the app needs the pinned base weights and tokenizer. For a single live conversation window run `./start-demo.sh` and open http://127.0.0.1:7862. Use Ctrl+C when finished.

The conversation checkpoint continued training beyond the controlled experiment. To show the model used in the main comparison, run `./start-controlled.sh` and open http://127.0.0.1:7863. On mobile, open the sidebar for New chat. Completed messages stay in local browser storage on this exact host and port until deleted or browser storage is cleared. Use New chat between independent examples. Neither model has reliable conversational memory.

In a fresh CPU extraction, both sets of merged weights matched evidence/exports.sha256. The conversation checkpoint answered the English and Urdu greeting checks. The controlled model echoed the greetings. A completed browser turn verifies the interface only. See evidence/ and evidence/controlled/ for the original browser transcripts.

## Where to verify the assignment

- **Corpus and language balance.** data.py and evidence/assignment1.json identify the private source splits. The C70 and C80 logs in results/ describe the two replay ratios. results/selection.json records validation selection.
- **Instruction tuning.** v4_data.py and evidence/v4/manifest.json describe the 4,270 training and 227 validation examples. D starts directly from the base model. F starts from the selected C80 model. Both use the same SFT data. The matched judge results do not establish a benefit from CPT.
- **Evaluation.** results/ holds validation and test perplexities, generations, judge scores and the paired comparison. Each instruction run has 60 prompts split equally between English and Urdu across QA, summarization and translation. demo-results/ is separate and uses the internal label F for the conversation adapter.
- **Hosting.** evidence/hub.txt links the private revision. V4.md describes the filenames and merge order. An examiner without private access can use the adapters in this ZIP.

## Supplementary translation and copying analysis

The brief names three dimensions but specifies two. This additional diagnostic uses the frozen outputs, without affecting model selection. Each translation direction has ten examples and one reference per example. SacreBLEU chrF++ compares character and word sequences. Higher overlap does not guarantee equivalent meaning. The copying check counts normalized matches to the prompt or source text across all 60 examples, excluding exact reference matches.

| Model | Urdu to English | English to Urdu | Copies /60 |
|---|---:|---:|---:|
| Base | 0.000 | 3.386 | 0 |
| Official Instruct | 2.692 | 8.944 | 1 |
| Direct SFT (D) | 21.154 | 7.188 | 14 |
| CPT then SFT (F) | 14.626 | 7.533 | 13 |
| Conversation continuation | 16.384 | 12.142 | 1 |

The controlled model scored slightly higher than direct SFT on English to Urdu overlap and lower on Urdu to English. The small sample does not support a general translation claim. The separate AI meaning review in evidence/translation-review.md found that none of F's 20 translations preserved the core meaning. No independent human evaluation was performed.

To reproduce these supplemental figures from the extracted directory in the activated environment, run

```bash
python -m pip install sacrebleu==2.5.1
python -m unittest test_supplement
python supplement.py > reproduced.json
cmp reproduced.json supplementary-scores.json
sha256sum -c SHA256SUMS
sha256sum -c SUPPLEMENT.sha256
```

The script checks question identifiers and metadata before aligning predictions. It preserves truncations and reads the two F outputs from different directories. See [SacreBLEU's chrF implementation](https://github.com/mjpost/sacrebleu/blob/v2.5.1/sacrebleu/metrics/chrf.py) for the metric and supplementary-scores.json for its signature. The interface has been refreshed. All models and reported experiments are unchanged.
