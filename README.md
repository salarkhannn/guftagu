# Guftagu V4 · گفتگو

CS 417 semester project by Sohaib Amir Bukhari (482061) and Jameel Anwar (454290). The controlled assignment compares Qwen2.5-0.5B continual pretraining at two Urdu ratios and identical instruction tuning with or without that pretraining. Use the controlled F model for the main comparison. The conversation demo adds a separately evaluated continuation. See Report.pdf and PRESENTATION.md.

## Run the local Gradio demo

Use Python 3.11 on Linux. In the extracted project directory, with internet access to fetch the pinned base model and Instruct tokenizer on first use, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
./start-controlled.sh
```

Open http://127.0.0.1:7863 for F. In a separate terminal, run `./start-demo.sh` for the conversation demo at http://127.0.0.1:7862. The first launch merges C80 and the selected SFT adapter in order. Later launches reuse models/guftagu-v4-F or models/guftagu-v4 respectively. Use a fresh directory for each release. The included adapters avoid dependence on private repository access. This is a research demo. Verify all factual answers.
With the conversation server running, use `python browser_check.py` in a second activated terminal with Chrome installed to regenerate the two browser transcripts and screenshots. Use a working copy to preserve the originals.

## Local chat history

Use the same browser and URL to return to previous conversations. Clearing site data removes local history. Use the sidebar to search or delete chats. With the conversation server running, run `python history_check.py http://127.0.0.1:7862` in a second activated terminal for the new browser checks.

## Reproduction

The bundled results and adapters are frozen outputs. Use a separate clean copy for any reproduction. The assignment corpus includes course-only Express News text. No raw or tokenized training corpora are distributed. Obtain authorized train.txt, val.txt and test.txt from the original Assignment 1 Drive folder. Place them in private/. Source scripts verify hashes, document counts and sizes against evidence/assignment1.json. This step requires the complete files.

With the environment activated, fetch the tokenizers and rebuild from the pinned source revisions. Downloading and running the training notebook requires adequate space, an internet connection and GPU access.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
from pipeline import REVISIONS
for name,rev in REVISIONS.items():
    repo="Qwen/Qwen2.5-0.5B"+("-Instruct" if name=="instruct" else "")
    snapshot_download(repo,revision=rev,allow_patterns=["*.json","*.jinja","*.txt"],local_dir="models/"+name)
PY
./rebuild.sh
.agents/verify.sh
```

Upload only the resulting private/v4-core.zip to your own private My Drive/Guftagu-v4 directory and use Guftagu.ipynb on one T4. The notebook reproduces the stages from scratch. We reused the V3 CPT checkpoints after confirming their exact data hashes, then ran the new tuning and evaluation via Colab CLI. Runtime versions, device and stochastic training can change numerical results. Check per-stage logs and never reuse earlier results in a new run.

The equivalent commands in a fresh private/fresh directory with GPU dependencies installed are

```bash
python experiment.py train --micro 2
python refine.py
python release_eval.py probe
# The following recovery stage uses the recorded C80 and epoch 4 lineage.
python recovery.py train
# Review dev0, dev1 and dev2, then write recovery/grades.json as described below.
python recovery.py select
# If best > 0, run python recovery.py extra, review dev3 and append its marks.
python recovery.py select
python recovery.py test
python experiment.py evaluate --micro 2
python experiment.py judge
python release_eval.py generate
python demo_ppl.py
python release_eval.py judge
```

For the four-page IEEE-format report, use the release directory with its measured results, evidence and refinement folders. Run `python report.py` with Google Chrome installed. The renderer checks that the report stays within 4 to 6 pages.

## Data and scoring

- The pinned Qwen base and Instruct model identifiers and revisions are in pipeline.py. Attention and MLP projections use rank-16 LoRA.
- English replay uses four shards of Wikimedia Wikipedia 20231101.en. The private preparation manifest retains article IDs and URLs. Urdu source provenance is documented in Assignment 1.
- [Urdu-Instruct](https://huggingface.co/datasets/large-traversaal/urdu-instruct) and [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) supply general tasks. Retain their respective CC BY-SA 4.0 and CC BY-SA 3.0 terms. We filtered pairs, retained Dolly context and changed translation wrappers. dialogue.tsv and conversations.tsv include assistant-authored examples. Related variants stay in one split.
- The release uses 4,270 training examples and 227 validation examples. A prior user/assistant exchange is masked when learning the last reply. No greeting is answered by an inference rule.
- F is C80 followed by SFT. D is direct SFT. results/summary.json uses 60 original prompts for each of four models. Raw automated scores, copy flags, frozen prompts and judge checks are included. Shared model ancestry and copying can inflate the judge scores. The bootstrap interval only covers prompt variation.
- The optional search continues F on 570 rows per epoch with learning rate 0.0001 and 24 updates. It maximizes mean character n-gram similarity across Urdu, English, Roman Urdu and general tasks with a 0.05 per-group floor relative to F. Exact prompt echoes receive zero and repeated four-word sequences halve the score. Stop after two misses or six epochs. The 27 conversation validation rows plus 35 general development cases exclude a shared diagnostic question. Treat these metrics as proxies. The first 18 rows of the final checks are new scenarios and the next 18 are known regressions. Follow-up checks supply earlier assistant replies.

## Conversation review

After the lexical search, verify that selection.json in results names C80 and refinement/winner.json names epoch 4 before reproducing this particular continuation. If either differs, stop and document the different result. The recovery experiment starts from that specific adapter. It uses 819 generated examples from chat-patterns.json plus 300 replay examples, AdamW at 0.00008, batches of 40, and a fresh optimizer on the optional third pass.

Compare each devN.json with the 12 dev entries in extra-probes.tsv in order. Give one point only for a coherent reply that meets the reference in the requested language and script. Save a JSON array with one string of 12 binary digits for each pass including zero. Use new judgments on new replies. The earliest highest total wins if no group falls below pass zero. Stop after two misses or three passes. Evaluate the selected adapter once on 12 further examples plus 18 known regressions. Templates and test examples share task families. The small review measures narrow behavior. The scores in demo-results use the internal run label F for the separate demo adapter. See the cache metadata for its exact hash.

## Model archive

[Private Hugging Face release](https://huggingface.co/salarkhannn/Guftagu-Qwen2.5-0.5B-Urdu-English/tree/41c87ef80700d84b849e9e0cbea576fb71e71ebc) · see V4.md for loading instructions. The four hosted tensors were compared against local SHA-256 digests in evidence/hub.txt. The private repository requires viewer access. The ZIP contains these same adapters under runs/C80/adapter, runs/D/adapter, runs/F/adapter and recovery/pass2. It also includes the C70 comparison and the first search winner. Run `./start-controlled.sh` to launch the controlled model on http://127.0.0.1:7863. Use a fresh release directory to avoid reusing exports.

## Verification limits

The model files reconstructed on the original CPU with five OpenMP threads matched both live exports byte for byte. See evidence/exports.sha256. Three threads produced small floating-point differences in the conversation model, up to 7.46 × 10⁻⁹. Other hardware or library versions can also change greedy decoding. Transformers emitted a Mistral regex warning on the local Qwen export. The vocabulary and template token IDs agreed with the original Instruct tokenizer on all 60 benchmark prompts, 24 extra probes and the reported greeting.

See evidence/controlled for the matched model browser runs. The conversation runs are in evidence/ and the additional eight fresh chats are in evidence/regressions.json. Turn order matters. The full translation review in evidence/translation-review.md is separate from judge scores. The live answers and the conversation review were checked by an AI assistant. No independent human ratings are available.
