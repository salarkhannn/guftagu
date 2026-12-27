"""Render the five-page project report from completed experiment artifacts."""
from html import escape
import json
from math import floor, ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright


def load(name):
    return json.loads(Path(name).read_text(encoding="utf8"))


def table(headers, rows):
    head = "".join(f"<th>{escape(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row)
                   + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def chart(run, history):
    """Plot actual steps, allowing sparse validation updates."""
    points = [(row["step"], row[k]) for row in history for k in ("loss","dev_loss") if k in row]
    low = floor(min(v for _,v in points)*2)/2
    high = max(low + .5, ceil(max(v for _,v in points)*2)/2)
    last = history[-1]["step"]
    svg = f'<svg viewBox="0 0 320 150"><text x="6" y="15" font-weight="bold">{run}</text>'
    for v in (low, (low+high)/2, high):
        y = 126 - (v-low)/(high-low)*97
        svg += f'<path d="M40 {y}H310" stroke="#dae2ed"/><text x="4" y="{y+4}">{v:.2f}</text>'
    for k, color in (("loss","#184bad"),("dev_loss","#be4d14")):
        coords = [(40+(r["step"]-1)*270/max(last-1,1),126-(r[k]-low)/(high-low)*97)
                  for r in history if k in r]
        line = " ".join(f"{x:.2f},{y:.2f}" for x,y in coords)
        svg += f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="1.5"/>'
        if k == "dev_loss":
            svg += "".join(f'<circle cx="{x}" cy="{y}" r="2.6" fill="{color}"/>' for x,y in coords)
    return svg + f'<text x="40" y="144">1</text><text x="310" y="144" text-anchor="end">Step {last}</text></svg>'


CSS = """
@page{size:A4;margin:0}*{box-sizing:border-box}
body{margin:0;font:10.4pt/1.45 Arial,sans-serif;color:#132a48;-webkit-print-color-adjust:exact}
section{width:210mm;height:296.8mm;position:relative;padding:15mm 17mm 19mm;break-after:page}
section:last-child{break-after:auto}
header,footer{font-size:9pt;color:#1850ab;display:flex;justify-content:space-between;
letter-spacing:.8px;font-weight:bold;border-top:3px solid #184bad;padding-top:8px}
footer{position:absolute;bottom:12mm;left:17mm;right:17mm;border-top:1px solid #c7d1de}
h1{font:normal 29pt/1.1 Georgia,serif;letter-spacing:-1px;margin:24px 0 16px}
h2{font-size:13pt;margin:15px 0 5px;color:#144292}p{margin:6px 0 10px}
aside{background:#ecf3fc;padding:14px 17px;border-left:4px solid #1b50ab;margin:17px 0;font-size:11pt}
small{display:block;font-size:9pt;line-height:1.46;color:#465974;margin:8px 0}
table{width:100%;border-collapse:collapse;font-size:9.8pt;font-variant-numeric:tabular-nums;margin:10px 0}
th,td{text-align:right;border-bottom:1px solid #cfdbe8;padding:5px 8px}
th{background:#173960;color:white}th:first-child,td:first-child{text-align:left}
tr:nth-child(even){background:#f2f6fa}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:8px 0}
svg{width:100%;font:11px Arial;fill:#223553}
article{border-top:1px solid #cfdbe8;padding:10px 0;margin-top:12px}
article p{margin:4px 0;font-size:9.5pt;overflow-wrap:anywhere}
article b{color:#174ca6}article span{color:#a34115;font-weight:bold}
"""


def pages():
    manifest = Path("evidence/v3/manifest.json")
    stats = load(manifest if manifest.exists() else "evidence/data-manifest.json")["stats"]
    logs = {r:load(f"results/{r}_log.json") for r in ("C70","C80","D","F")}
    for run, log in logs.items():
        if len(log["history"]) != log["config"]["steps"]:
            raise ValueError(f"Incomplete training history for {run}")
    names = {"base":"Qwen base","instruct":"Qwen Instruct","C70":"C70","C80":"C80",
             "D":"Direct SFT","F":"CPT + SFT"}
    ppl = {r:load(f"results/{r}_ppl.json") for r in names}
    selection = load("results/selection.json")
    winner = selection["selected"]
    summary = load("results/summary.json")
    results = summary["runs"]
    scores = [json.loads(x) for x in Path("results/scores.jsonl").read_text().splitlines()]
    if len(scores) != 240 or any(results[r]["all"]["n"] != 60 for r in results):
        raise ValueError("Expected 60 answers per model")
    paired = summary["F_minus_D"]
    delta = paired["mean"]
    lo, hi = paired["ci95"]
    judge = load("results/calibration.json")
    if not all(x["good"] > x["bad"] for x in judge["checks"]):
        raise ValueError("Judge failed calibration")
    cfg = {k:v["config"] for k,v in logs.items()}
    if (cfg["C70"]["tokens"] != cfg["C80"]["tokens"] or cfg["D"]["tokens"] != cfg["F"]["tokens"]
            or cfg["F"]["parent"] != winner):
        raise ValueError("Training logs disagree with experiment design")
    def diff(a,b,lang):
        return ppl[a]["test"][lang]/ppl[b]["test"][lang]-1
    ur,en = (diff("C80","C70",lang) for lang in ("ur","en"))
    mix = table(["Split","Urdu docs","Urdu tokens","English docs","English tokens"],
                [[label]+[f'{stats[lang+"_"+split][k]:,}' for lang in ("ur","en") for k in ("documents","tokens")]
                 for label,split in (("Train pool","train"),("Validation","val"),("Test","test"))])
    yield "DATA", "Adapting Qwen2.5-0.5B<br>for Urdu and English", f"""
    <p><b>Sohaib Amir Bukhari</b> · 482061 &nbsp;&nbsp;&nbsp; <b>Jameel Anwar</b> · 454290</p>
    <aside>Raising the Urdu share from 70% to 80% changed held-out perplexity by <b>{ur:+.1%} in Urdu</b> and <b>{en:+.1%} in English</b>. After instruction tuning, the selected checkpoint scored <b>{delta:+.2f}</b> points relative to direct tuning on a five-point scale.</aside>
    <h2>Two questions, four training runs</h2>
    <p>Can a compact language model improve Urdu prediction while retaining English? Does that change help it follow bilingual instructions? We varied the language mix at a fixed token budget, then compared two starting points for the same supervised fine-tuning (SFT) procedure.</p>
    <h2>From the original collection to model inputs</h2>
    <p>Our Assignment 1 data card records 776,819 Urdu documents from Express News, Wikisource, Wikipedia, FineWeb-2 and CC-100. We preserved the original document splits and re-encoded selected text with Qwen’s tokenizer. English replay came from four shards of the November 2023 Wikipedia snapshot.</p>
    {mix}
    <small>Each training run uses a subset of the pool. Counts include document separators. Express News text remains restricted to course use.</small>
    <h2>Contamination controls</h2>
    <p>We reserved evaluation text before sampling training documents. NFC normalization, markup removal, script checks and repeated-template filtering reduced noise. A shared-word screen rejected {stats["ur_train"]["overlap"]:,} Urdu training candidates. It can miss paraphrases and reject unrelated articles with common boilerplate.</p>
    <p>We drew instructions from large-traversaal/urdu-instruct and databricks/databricks-dolly-15k. We retained 4,000 general training pairs and added 270 conversations in English, Urdu and Roman Urdu. Of 227 validation rows, 27 were conversations. The new examples include assistant-authored material and translated variants.</p>"""

    training = table(["Run","Parent","Input tokens","Updates","Peak LR","Final dev loss"],
        [[r, v["parent"],f'{v["tokens"]:,}',v["steps"],f'{v["lr"]:.0e}',f'{logs[r]["history"][-1]["dev_loss"]:.3f}']
         for r,v in cfg.items()])
    figures = "".join(chart(r, v["history"]) for r,v in logs.items())
    yield "METHOD", "What each model learned", f"""
    <p>C70 and C80 used continual pre-training (CPT) on 70% and 80% Urdu tokens, respectively. Both started from Qwen2.5-0.5B, sampled the same underlying streams and learned next-token prediction. English replay provided a direct control for retention.</p>
    {training}
    <p>D started from the untouched base. F merged the selected CPT adapter first. Both used fresh LoRA adapters, one pass over the same 4,270 examples and the Instruct template. Updates included all three conversation groups. Only the last reply and the base stop token contributed to SFT loss. We reused the verified V3 CPT runs with identical token streams.</p>
    <h2>Cross-entropy by optimizer step</h2>
    <small><b style="color:#184bad">Blue · training</b> &nbsp; <b style="color:#be4d14">Orange · validation</b> &nbsp; Independent vertical scales.</small>
    <div class="charts">{figures}</div>
    <small>CPT validation curves use short samples from both languages. SFT validation uses answer tokens. Losses across these two objectives are not directly comparable.</small>
    <h2>Compute and optimization</h2>
    <p>Rank-16 LoRA adapted attention and MLP projections (α 32, dropout 0.05). AdamW used 3% linear warmup, cosine decay and gradient clipping at 1.0. Sequences were capped at 1,024 tokens, with approximately 16,384 input tokens per update and seed 42.</p>
    <small>Recorded CPT hardware · {escape(cfg["C70"]["hardware"])} &nbsp; / &nbsp; {cfg["C70"]["dtype"]} &nbsp; / &nbsp; microbatch {cfg["C70"]["micro"]}</small>"""

    ptable = table(["Checkpoint","Urdu dev","English dev","Urdu test","English test"],
          [[name]+[f'{ppl[r][s][lang]:.3f}' for s in ("val","test") for lang in ("ur","en")] for r,name in names.items()])
    rule = ("The eligible checkpoint with the lowest Urdu validation perplexity was" if selection["retained"]
            else "Neither run met the guardrail. The smaller English regression came from")
    trade = ("Urdu prediction improved at an English cost." if ur<0<en else
             "Both languages improved." if ur<0 and en<0 else
             "Increasing the Urdu fraction did not lower Urdu test perplexity." if ur>=0 else
             "Urdu improved with unchanged English perplexity.")
    yield "EXPERIMENT 01", "Does more Urdu affect English retention?", f"""
    <p>We compared the probability assigned to unseen text in each language. Lower perplexity means the model predicted the observed tokens more accurately. This is a proxy for language modeling ability, with no guarantee of conversational fluency.</p>
    <h2>Perplexity on fixed held-out samples</h2>{ptable}
    <small>We summed negative log probabilities over all scored next tokens, divided by the scored token count and exponentiated. Every model used the same non-overlapping windows. Compare models within a language because tokenization differs across scripts.</small>
    <aside><b>{trade}</b> Moving ten percentage points of the training budget from English to Urdu changed Urdu test perplexity by {ur:+.2%} and English by {en:+.2%} relative to C70.</aside>
    <h2>Which checkpoint advanced?</h2>
    <p>We allowed an English validation increase of at most 5% over base, giving a cutoff of {1.05*ppl["base"]["val"]["en"]:.3f}. {rule} <b>{winner}</b>. Only validation metrics entered this choice.</p>
    <p>Against the untouched base, {winner} changed Urdu test perplexity by {diff(winner,"base","ur"):+.2%} and English by {diff(winner,"base","en"):+.2%}. The subsequent SFT stage changed the same metrics by {diff("F",winner,"ur"):+.2%} and {diff("F",winner,"en"):+.2%}, respectively, relative to {winner}.</p>
    <h2>What this comparison can establish</h2>
    <p>These runs isolate a budget trade-off between 70% and 80% Urdu. More Urdu exposure necessarily removes some English examples. Two ratios and one seed cannot establish an optimal mixture, separate both effects or resolve differences due to initialization.</p>"""

    order = ("base","instruct","D","F")
    by_task = table(["Checkpoint","All","Urdu","English","QA","Summary","Translation"],
                    [[names[r]]+[f'{results[r][g]["score"]:.2f}' for g in ("all","ur","en","qa","summary","translation")] for r in order])
    dimensions = table(["Checkpoint","Correctness","Instruction","Language","Script match","At cap"],
                       [[names[r]]+[f'{m[k]:.2f}' for k in ("correctness","instruction","language")]+
                        [f'{m["target_accuracy"]:.1%} / {m["target_n"]}' if m["target_n"] else "—",m["truncated"]]
                        for r in order for m in [results[r]["all"]]])
    verdict = ("The interval spans zero, so the comparison is inconclusive." if lo<=0<=hi else
               "The interval favors CPT followed by SFT." if lo>0 else "The interval favors direct SFT.")
    yield "EXPERIMENT 02", "Does CPT improve instruction following?", f"""
    <p>We wrote 60 prompts, ten per input language for each task. Translation required a response in the other language. Four models generated 240 answers using greedy decoding. The base received completion prompts and the assistants used chat formatting.</p>
    <h2>Mean judge scores · 1 to 5</h2>{by_task}
    <small>Each answer receives the mean of three equally weighted ratings. Language columns group prompts by input language. Task columns pool the two languages.</small>
    <aside><b>F minus D · {delta:+.3f} points</b> &nbsp; / &nbsp; 95% paired interval [{lo:+.3f}, {hi:+.3f}]<br>{verdict} We resampled the 60 prompt-level differences 10,000 times. The interval does not include uncertainty across training seeds.</aside>
    <h2>Rating dimensions and output checks</h2>{dimensions}
    <small>Script match shows the share and denominator of scorable answers whose majority script matched the target. Script alone cannot distinguish Urdu from Persian. The last column counts answers that reached the output limit.</small>
    <h2>How we evaluated answers</h2>
    <p>{escape(judge["judge"])} scored anonymized candidates against references. It ranked the good answer above the flawed answer in {len(judge["checks"])} calibration comparisons. These checks cover only simple contrasts. Shared model ancestry may favor similar response styles, so the scores should be treated as automated estimates.</p>
    <p>F scored {results["F"]["all"]["score"]-results["instruct"]["all"]["score"]:+.2f} points relative to the official Instruct baseline. Its training history differs, so the controlled estimate of CPT’s effect remains F minus D.</p>"""

    def excerpt(x):
        text = " ".join(x.split())
        return escape((text[:108]+"…" if len(text)>108 else text) or "[empty]")
    final = [r for r in scores if r["run"]=="F"]
    def example(lang):
        row = min((r for r in final if r["lang"]==lang), key=lambda r:(r["score"],len(r["prompt"])))
        direct = next(r for r in scores if r["run"]=="D" and r["id"]==row["id"])
        fields = "".join(f'<p><b>{name}</b> &nbsp; <bdi dir="auto">{excerpt(row[k])}</bdi></p>'
                         for k,name in [("prompt","Prompt"),("reference","Reference"),("answer","F output")])
        fields += f'<p><b>D output</b> &nbsp; <bdi dir="auto">{excerpt(direct["answer"])}</bdi></p>'
        issue = ("The output reached the token limit, so truncation may have affected the grade." if row["truncated"] else
                 "The dominant output script conflicts with the requested language." if row["target_ok"] is False else
                 "The answer was empty." if not row["answer"] else
                 "The weakest dimension was " + min(("correctness","instruction","language"),key=row.get) + ".")
        return f"""<article><b>{escape(row["id"])}</b> &nbsp; <span>F {row["score"]:.2f} · D {direct["score"]:.2f}</span>
        {fields}<small>{issue} Correctness {row["correctness"]}/5 · Instruction {row["instruction"]}/5 · Language {row["language"]}/5</small></article>"""
    weak = min(("qa","summary","translation"),key=lambda t:results["F"][t]["score"])
    search = load("refinement/winner.json")
    checks = load("recovery/checks.json")
    demo_ppl = load("demo-results/F_ppl.json")
    demo_scores = load("demo-results/summary.json") if search["epoch"] else results["F"]["all"]
    copied = sum(r["copied"] for r in scores if r["task"]=="summary" and r["run"]=="F")
    yield "ERROR ANALYSIS", "Where the final model struggled", f"""
    <p>These are the lowest-rated F responses for each input language, with ties broken by shorter prompts. Ellipses mark shortened excerpts. These are extreme cases.</p>
    {example("en")}{example("ur")}
    <h2>What changed in the live demo?</h2>
    <p>F scored {results["F"][weak]["score"]:.2f} on {weak}, its weakest task, and copied {copied}/20 summary sources. A separate AI review found that 0/20 translations preserved the core meaning, even when the script matched. Continuing F on 570 examples improved lexical overlap through epoch {search["epoch"]} but still failed a simple greeting. We then used 819 generated examples plus 300 replay items per pass. An AI assistant reviewed 12 development replies for meaning and script. Scores rose from 4 to 7 to 8 before falling to 7. We locked pass two.</p>
    <p>Asked <bdi dir="auto">{escape(checks[12]["turns"][0])}</bdi>, it replied <bdi dir="auto">{excerpt(checks[12]["actual"])}</bdi>. It passed 7/12 fresh checks (Urdu 2/4, Roman Urdu 2/4, English 3/4). It still mistook a question about a dozen for a request to ask a question.</p>
    <p>The demo scored {demo_scores["score"]:.2f}/5 on the same 60 prompts. Urdu validation perplexity rose from {ppl["F"]["val"]["ur"]:.2f} to {demo_ppl["val"]["ur"]:.2f}. We kept F for the controlled comparison. Familiar templates limit generalization and the review lacks an independent bilingual grader.</p>
    <small>Source trail · Assignment 1 DATA_CARD.md and cleaning scripts, Wikimedia Wikipedia 20231101.en, Urdu-Instruct and Dolly 15k. The dataset manifest records source revisions and file hashes. The accompanying code includes the prompt set, run logs, scores and sampling procedure.</small>"""


def main():
    html = '<!doctype html><meta charset="utf-8"><title>Guftagu · CS 417</title><style>'+CSS+'</style>'
    for n,(tag,title,body) in enumerate(pages(),1):
        html += f"""<section><header><span>GUFTAGU &nbsp; / &nbsp; CS 417</span><span>{tag}</span></header>
        <main><h1>{title}</h1>{body}</main><footer><span>URDU + ENGLISH &nbsp; / &nbsp; QWEN2.5</span><span>0{n} / 05</span></footer></section>"""
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        file = Path(tmp)/"report.html"
        file.write_text(html, encoding="utf8")
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(file.as_uri())
        page.emulate_media(media="print")
        page.evaluate("document.fonts.ready")
        for i,section in enumerate(page.locator("section").all(),1):
            for size in [10.4,10,9.6,9.2,9]:
                if section.evaluate("""(s,size) => {
                   s.style.fontSize = size+'pt';
                   return s.querySelector('main').getBoundingClientRect().bottom + 12 <
                          s.querySelector('footer').getBoundingClientRect().top;
                }""",size):
                    break
            else:
                raise ValueError(f"Content exceeds page {i}")
        page.pdf(path="Report.pdf", prefer_css_page_size=True, print_background=True)
        browser.close()


if __name__ == "__main__":
    main()
