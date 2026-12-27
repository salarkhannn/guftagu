"""Render the five-page project report from completed experiment artifacts."""
from html import escape
import json
import re
from math import floor, ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright


def load(name):
    return json.loads(Path(name).read_text(encoding="utf8"))


def table(headers, rows, caption):
    head = "".join(f"<th>{escape(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row)
                   + "</tr>" for row in rows)
    return (f'<figure class="tab"><figcaption>{escape(caption)}</figcaption>'
            f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></figure>")


def box(x, y, w, h, text, dark=False):
    lines = text.split("|")
    out = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{"#e6e6e6" if dark else "#fff"}" stroke="#000" stroke-width=".7"/>'
    for i, line in enumerate(lines):
        ty = y + h/2 + (i - (len(lines)-1)/2)*10 + 3.5
        out += f'<text x="{x+w/2}" y="{ty:.1f}" text-anchor="middle">{line}</text>'
    return out


def arrow(x1, y1, x2, y2):
    return f'<path d="M{x1} {y1}L{x2} {y2}" stroke="#000" stroke-width=".7" marker-end="url(#a)"/>'


def grouped(groups, series, values, top, ticks, height=150, legend_cols=2):
    """Grouped bar chart; values[series][group]."""
    shades = ("#ffffff","#d9d9d9","#a6a6a6","#737373","#404040","#000000")
    n, inner = len(series), 290/len(groups)
    bw = min(12, (inner-8)/n)
    base = height - 32
    svg = f'<svg viewBox="0 0 320 {height + 14*((n+legend_cols-1)//legend_cols) - 10}">'
    for t in ticks:
        y = base - t/top*(base-10)
        svg += f'<path d="M26 {y:.1f}H316" stroke="#ddd"/><text x="22" y="{y+3.5:.1f}" text-anchor="end">{t:g}</text>'
    for gi, g in enumerate(groups):
        x0 = 30 + gi*inner + (inner - bw*n)/2
        for si in range(n):
            h = values[si][gi]/top*(base-10)
            svg += f'<rect x="{x0+si*bw:.1f}" y="{base-h:.1f}" width="{bw-1:.1f}" height="{h:.1f}" fill="{shades[si]}" stroke="#000" stroke-width=".4"/>'
        svg += f'<text x="{x0+bw*n/2:.1f}" y="{base+13}" text-anchor="middle">{g}</text>'
    for si, name in enumerate(series):
        x, y = 40 + (si % legend_cols)*(280/legend_cols), base + 22 + (si//legend_cols)*14
        svg += f'<rect x="{x}" y="{y}" width="8" height="8" fill="{shades[si]}" stroke="#000" stroke-width=".4"/><text x="{x+12}" y="{y+8}">{name}</text>'
    return svg + "</svg>"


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
@page{size:A4;margin:19mm 14.3mm 22mm}*{box-sizing:border-box}
@font-face{font-family:Urdu;src:url(URDU_FONT);unicode-range:U+0600-06FF,U+0750-077F,U+FB50-FDFF,U+FE70-FEFF}
body{margin:0;counter-reset:sec tab fig;font:10pt/1.2 "Times New Roman",Times,"Liberation Serif",Urdu,serif;color:#000;text-align:justify;hyphens:auto}
.title{text-align:center;margin-bottom:14pt}
.title h1{font-size:22pt;font-weight:normal;line-height:1.15;margin:0 0 12pt}
.authors{display:flex;justify-content:center;gap:16mm;font-size:11pt;margin-bottom:8pt}
.authors span{display:block;font-size:9pt;font-style:italic}
.links{font-size:9pt;line-height:1.5}.links a{color:#000}
.cols{column-count:2;column-gap:4.2mm;column-fill:auto}
p{margin:0;text-indent:1em}.abstract{text-indent:0;font-size:9pt;margin-bottom:6pt}
h2{counter-increment:sec;counter-reset:sub;font-size:10pt;font-weight:normal;font-variant:small-caps;
text-align:center;margin:9pt 0 4pt;break-after:avoid}h2::before{content:counter(sec,upper-roman) ". "}
h2.ref::before{content:none}
h3{counter-increment:sub;font-size:10pt;font-weight:normal;font-style:italic;margin:6pt 0 2pt;break-after:avoid}
h3::before{content:counter(sub,upper-alpha) ". "}
aside{display:block;text-indent:1em}
small{display:block;font-size:8pt;line-height:1.25;margin:3pt 0 6pt;text-indent:0}
figure{margin:6pt 0;break-inside:avoid}
.tab figcaption{counter-increment:tab;text-align:center;font-size:8pt;font-variant:small-caps;margin-bottom:3pt}
.tab figcaption::before{content:"TABLE " counter(tab,upper-roman);display:block;font-variant:normal}
.fig figcaption{counter-increment:fig;font-size:8pt;text-align:justify;margin-top:3pt}
.fig figcaption::before{content:"Fig. " counter(fig) ". "}
table{width:100%;border-collapse:collapse;font-size:7.5pt;font-variant-numeric:tabular-nums;
border-top:1px solid #000;border-bottom:1px solid #000}
th,td{text-align:right;padding:1.5pt 2pt}th{border-bottom:.5px solid #000;font-weight:normal}
th:first-child,td:first-child{text-align:left}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:2pt}.fig svg+svg{margin-top:4pt}svg.flow text{font-size:9px}svg.hist text{font-size:10px}
svg{width:100%;font:13px "Times New Roman",serif;fill:#000}svg text{font-size:12px}
article{margin:4pt 0;padding:3pt 0;border-top:.5px solid #000;border-bottom:.5px solid #000;break-inside:avoid}
article p{text-indent:0;text-align:left;font-size:8.5pt;overflow-wrap:anywhere}
article small{margin:2pt 0 0}
ol.refs{font-size:8pt;padding-left:0;margin:0;list-style:none;counter-reset:ref;text-align:left}
ol.refs li{counter-increment:ref;padding-left:6mm;text-indent:-6mm;margin-bottom:2pt;overflow-wrap:anywhere}
ol.refs li::before{content:"[" counter(ref) "]";display:inline-block;width:6mm;text-indent:0}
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
    removed = table(["Split","Kept docs","Quality filter","Template","Overlap"],
        [[f'{"Urdu" if k.startswith("ur") else "English"} {k.split("_")[1]}', f'{v["documents"]:,}', f'{v.get("filtered",0):,}',
          f'{v.get("template",0):,}', f'{v.get("overlap",0):,}'] for k,v in stats.items()], "Documents removed by cleaning stage")
    mix = table(["Split","Urdu docs","Urdu tokens","English docs","English tokens"],
                [[label]+[f'{stats[lang+"_"+split][k]:,}' for lang in ("ur","en") for k in ("documents","tokens")]
                 for label,split in (("Train pool","train"),("Validation","val"),("Test","test"))], "Corpus statistics by split")
    def bars():
        groups = ("ur","en","qa","summary","translation")
        labels = ("Urdu","English","QA","Summary","Translation")
        shades = ("#d9d9d9","#a6a6a6","#595959","#000")
        svg = '<svg viewBox="0 0 320 170">'
        for v in range(1,6):
            y = 120 - (v-1)*25
            svg += f'<path d="M24 {y}H316" stroke="#ddd"/><text x="10" y="{y+4}">{v}</text>'
        for gi,(g,label) in enumerate(zip(groups,labels)):
            x0 = 30 + gi*58
            for ri,r in enumerate(order):
                h = (results[r][g]["score"]-1)*25
                svg += f'<rect x="{x0+ri*11}" y="{120-h:.1f}" width="10" height="{h:.1f}" fill="{shades[ri]}" stroke="#000" stroke-width=".4"/>'
            svg += f'<text x="{x0+22}" y="134" text-anchor="middle">{label}</text>'
        for ri,r in enumerate(order):
            x, y = 40 + (ri%2)*140, 144 + (ri//2)*14
            svg += f'<rect x="{x}" y="{y}" width="8" height="8" fill="{shades[ri]}" stroke="#000" stroke-width=".4"/><text x="{x+12}" y="{y+8}">{names[r]}</text>'
        return svg + "</svg>"
    verdict = ("The interval spans zero, so the comparison is inconclusive." if lo<=0<=hi else
               "The interval favors CPT followed by SFT." if lo>0 else "The interval favors direct SFT.")
    yield "ABSTRACT", "", f"""
    <p class="abstract"><b><i>Abstract</i>—We adapt Qwen2.5-0.5B [1] to Urdu and English with LoRA [2] continual pre-training (CPT) and supervised fine-tuning (SFT). Raising the Urdu share of a fixed CPT token budget from 70% to 80% changed held-out perplexity by {ur:+.1%} in Urdu and {en:+.1%} in English. After identical instruction tuning, the CPT-initialized model scored {delta:+.2f} points relative to direct tuning on a five-point AI-judged scale, with a 95% paired bootstrap interval of [{lo:+.3f}, {hi:+.3f}]. {verdict} We release the code, LoRA adapters and a bilingual Gradio demo.</b></p>
    <p class="abstract"><b><i>Index Terms</i>—Urdu, low-resource languages, continual pre-training, LoRA, instruction tuning, LLM-as-a-judge.</b></p>"""
    yield "DATA", "Introduction and Data", f"""
    <h3>Two questions, four training runs</h3>
    <p>Can a compact language model improve Urdu prediction while retaining English? Does that change help it follow bilingual instructions? We varied the language mix at a fixed token budget, then compared two starting points for the same supervised fine-tuning (SFT) procedure.</p>
    <figure class="fig"><svg class="flow" viewBox="0 0 320 196"><defs><marker id="a" viewBox="0 0 6 6" refX="6" refY="3" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L6 3L0 6z"/></marker></defs>
    {box(5,5,150,30,"Urdu corpus (Assignment 1)|+ English Wikipedia replay",True)}{box(165,5,150,30,"Qwen2.5-0.5B base",True)}
    {box(5,55,72,30,"CPT C70|70% Urdu")}{box(83,55,72,30,"CPT C80|80% Urdu")}
    {arrow(41,35,41,55)}{arrow(119,35,119,55)}{arrow(200,35,78,57)}{arrow(205,35,150,55)}
    {box(5,105,150,30,"Select: lowest Urdu val PPL|English val PPL within +5%")}
    {arrow(41,85,60,105)}{arrow(119,85,100,105)}
    {box(5,155,150,30,"F: CPT winner + SFT")}{box(165,155,150,30,"D: base + SFT (direct)")}
    {arrow(80,135,80,155)}{arrow(285,35,285,155)}
    {box(165,95,150,40,"Same SFT data and settings|60-prompt bilingual eval|AI judge, paired bootstrap",True)}
    {arrow(155,170,165,170)}</svg>
    <figcaption>Experimental design. Two CPT runs share a token budget and differ only in language mix. The selected CPT adapter and the untouched base receive identical SFT, and both are scored on the same prompts.</figcaption></figure>
    <h3>From the original collection to model inputs</h3>
    <p>Our Assignment 1 data card records 776,819 Urdu documents from Express News, Wikisource, Wikipedia, FineWeb-2 [6] and CC-100 [7]. We preserved the original document splits and re-encoded selected text with Qwen’s tokenizer. English replay came from four shards of the November 2023 Wikipedia snapshot [5].</p>
    {mix}
    <small>Each training run uses a subset of the pool. Counts include document separators. Express News text remains restricted to course use.</small>
    {removed}
    <h3>Contamination controls</h3>
    <p>We reserved evaluation text before sampling training documents. NFC normalization, markup removal, script checks and repeated-template filtering reduced noise. A shared-word screen rejected {stats["ur_train"]["overlap"]:,} Urdu training candidates. It can miss paraphrases and reject unrelated articles with common boilerplate.</p>
    <p>Table II shows where documents were removed. Urdu needed far more cleaning than English: {sum(stats["ur_train"].get(k,0) for k in ("filtered","template","overlap")):,} Urdu training candidates were dropped against {sum(stats["en_train"].get(k,0) for k in ("filtered","template","overlap")):,} English ones, mostly through the quality filter and the overlap screen. The repeated-template filter removed only Urdu documents.</p>
    <p>We drew instructions from large-traversaal/urdu-instruct [4] and databricks/databricks-dolly-15k [3]. We retained 4,000 general training pairs and added 270 conversations in English, Urdu and Roman Urdu. Of 227 validation rows, 27 were conversations. The new examples include assistant-authored material and translated variants.</p>"""

    training = table(["Run","Parent","Input tokens","Updates","Peak LR","Final dev loss"],
        [[r, v["parent"],f'{v["tokens"]:,}',v["steps"],f'{v["lr"]:.0e}',f'{logs[r]["history"][-1]["dev_loss"]:.3f}']
         for r,v in cfg.items()], "Training runs")
    cpt_fig = "".join(chart(r, logs[r]["history"]) for r in ("C70","C80"))
    sft_fig = "".join(chart(r, logs[r]["history"]) for r in ("D","F"))
    c = cfg["C70"]
    hyper = table(["Setting","Value"], [
        ["Base model / revision", "Qwen2.5-0.5B / " + c["revisions"]["base"][:7]],
        ["Adapter", "LoRA, rank 16, \u03b1 32, dropout 0.05"],
        ["Adapted modules", "attention and MLP projections"],
        ["Optimizer", "AdamW, gradient clipping 1.0"],
        ["Schedule", "3% linear warmup, cosine decay"],
        ["Peak LR (CPT / SFT)", f'{c["lr"]:.0e} / {cfg["F"]["lr"]:.0e}'],
        ["Sequence cap / tokens per update", "1,024 / \u224816,384"],
        ["Micro-batch / precision", f'{c["micro"]} / {c["dtype"].replace("torch.","")}'],
        ["Hardware / seed", f'{c["hardware"]} / {c["seed"]}']], "Shared hyperparameters")
    yield "METHOD", "Method", f"""
    <p>C70 and C80 used continual pre-training (CPT) on 70% and 80% Urdu tokens, respectively. Both started from Qwen2.5-0.5B [1], sampled the same underlying streams and learned next-token prediction. English replay provided a direct control for retention.</p>
    {training}
    <p>D started from the untouched base. F merged the selected CPT adapter first. Both used fresh LoRA adapters, one pass over the same 4,270 examples and the Instruct template. Updates included all three conversation groups. Only the last reply and the base stop token contributed to SFT loss. We reused the verified V3 CPT runs with identical token streams.</p>
    <figure class="fig">{cpt_fig}<figcaption>CPT training (blue) and validation (orange) cross-entropy by optimizer step. Validation uses short samples from both languages.</figcaption></figure>
    <figure class="fig">{sft_fig}<figcaption>SFT training (blue) and validation (orange) cross-entropy by optimizer step. Validation uses answer tokens, so these losses are not directly comparable with Fig. 2.</figcaption></figure>
    <h3>Compute and optimization</h3>
    {hyper}
    <p>We used Hugging Face Transformers [11] and PEFT [12]. Rank-16 LoRA [2] adapted attention and MLP projections (α 32, dropout 0.05). AdamW [8] used 3% linear warmup, cosine decay and gradient clipping at 1.0. Sequences were capped at 1,024 tokens, with approximately 16,384 input tokens per update and seed 42.</p>
    <small>Recorded CPT hardware · {escape(cfg["C70"]["hardware"])} &nbsp; / &nbsp; {cfg["C70"]["dtype"]} &nbsp; / &nbsp; microbatch {cfg["C70"]["micro"]}</small>"""

    ptable = table(["Checkpoint","Urdu dev","English dev","Urdu test","English test"],
          [[name]+[f'{ppl[r][s][lang]:.3f}' for s in ("val","test") for lang in ("ur","en")] for r,name in names.items()], "Held-out perplexity")
    rule = ("The eligible checkpoint with the lowest Urdu validation perplexity was" if selection["retained"]
            else "Neither run met the guardrail. The smaller English regression came from")
    trade = ("Urdu prediction improved at an English cost." if ur<0<en else
             "Both languages improved." if ur<0 and en<0 else
             "Increasing the Urdu fraction did not lower Urdu test perplexity." if ur>=0 else
             "Urdu improved with unchanged English perplexity.")
    yield "EXPERIMENT 01", "Experiment 1: Urdu Ratio and English Retention", f"""
    <p>We compared the probability assigned to unseen text in each language. Lower perplexity means the model predicted the observed tokens more accurately. This is a proxy for language modeling ability, with no guarantee of conversational fluency.</p>
    <h3>Perplexity on fixed held-out samples</h3>{ptable}
    <small>We summed negative log probabilities over all scored next tokens, divided by the scored token count and exponentiated. Every model used the same non-overlapping windows. Compare models within a language because tokenization differs across scripts.</small>
    <aside><b>{trade}</b> Moving ten percentage points of the training budget from English to Urdu changed Urdu test perplexity by {ur:+.2%} and English by {en:+.2%} relative to C70.</aside>
    <figure class="fig">{grouped(("Urdu test","English test"), [names[r] for r in names], [[ppl[r]["test"][l] for l in ("ur","en")] for r in names], 20, (0,5,10,15,20), legend_cols=3)}<figcaption>Held-out test perplexity by checkpoint (lower is better). Relative to the base, {winner} changed Urdu test perplexity by {diff(winner,"base","ur"):+.0%} and English by {diff(winner,"base","en"):+.0%}.</figcaption></figure>
    <h3>Which checkpoint advanced?</h3>
    <p>We allowed an English validation increase of at most 5% over base, giving a cutoff of {1.05*ppl["base"]["val"]["en"]:.3f}. {rule} <b>{winner}</b>. Only validation metrics entered this choice.</p>
    <p>Against the untouched base, {winner} changed Urdu test perplexity by {diff(winner,"base","ur"):+.2%} and English by {diff(winner,"base","en"):+.2%}. The subsequent SFT stage changed the same metrics by {diff("F",winner,"ur"):+.2%} and {diff("F",winner,"en"):+.2%}, respectively, relative to {winner}.</p>
    <h3>What this comparison can establish</h3>
    <p>These runs isolate a budget trade-off between 70% and 80% Urdu. More Urdu exposure necessarily removes some English examples. Two ratios and one seed cannot establish an optimal mixture, separate both effects or resolve differences due to initialization.</p>"""

    order = ("base","instruct","D","F")
    fs = {r["id"]:r["score"] for r in scores if r["run"]=="F"}
    ds = {r["id"]:r["score"] for r in scores if r["run"]=="D"}
    def wtl(ids):
        return [sum(fs[i]>ds[i] for i in ids), sum(fs[i]==ds[i] for i in ids), sum(fs[i]<ds[i] for i in ids)]
    tasks = {"QA":"qa","Summary":"summary","Translation":"translation"}
    wins = table(["Task","F better","Tie","D better","Mean F \u2212 D"],
        [[name]+wtl([i for i in fs if f"-{t}-" in i])+[f'{results["F"][t]["score"]-results["D"][t]["score"]:+.2f}'] for name,t in tasks.items()]
        +[["All"]+wtl(list(fs))+[f'{delta:+.2f}']], "Paired outcomes, F versus D (60 prompts)")
    gaps = [round((fs[i]-ds[i])*3) for i in fs]
    lo_b, hi_b = min(gaps), max(gaps)
    counts = [gaps.count(b) for b in range(lo_b, hi_b+1)]
    def histogram():
        top = max(counts)
        bw = 280/len(counts)
        svg = '<svg class="hist" viewBox="0 0 320 130">'
        for t in range(0, top+1, 10):
            y = 105 - t/top*90
            svg += f'<path d="M26 {y:.1f}H316" stroke="#ddd"/><text x="22" y="{y+3.5:.1f}" text-anchor="end">{t}</text>'
        for k,c in enumerate(counts):
            h = c/top*90
            b = lo_b + k
            svg += f'<rect x="{30+k*bw:.1f}" y="{105-h:.1f}" width="{bw-2:.1f}" height="{h:.1f}" fill="{"#000" if b>0 else "#bfbfbf" if b<0 else "#fff"}" stroke="#000" stroke-width=".4"/>'
            if b % 3 == 0:
                svg += f'<text x="{30+k*bw+bw/2:.1f}" y="118" text-anchor="middle">{(f"{b/3:+g}" if b else "0")}</text>'
        return svg + '<text x="171" y="129" text-anchor="middle">Per-prompt score difference, F \u2212 D</text></svg>'
    copied = {r:sum(x["copied"] for x in scores if x["run"]==r and x["task"]=="summary") for r in order}
    by_task = table(["Checkpoint","All","Urdu","English","QA","Summary","Translation"],
                    [[names[r]]+[f'{results[r][g]["score"]:.2f}' for g in ("all","ur","en","qa","summary","translation")] for r in order], "Mean judge scores (1 to 5)")
    dimensions = table(["Checkpoint","Correct.","Instr.","Lang.","Script match","At cap","Copied"],
                       [[names[r]]+[f'{m[k]:.2f}' for k in ("correctness","instruction","language")]+
                        [f'{m["target_accuracy"]:.1%} / {m["target_n"]}' if m["target_n"] else "—",m["truncated"],f"{copied[r]}/20"]
                        for r in order for m in [results[r]["all"]]], "Rating dimensions and output checks")
    yield "EXPERIMENT 02", "Experiment 2: CPT and Instruction Following", f"""
    <p>We wrote 60 prompts, ten per input language for each task. Translation required a response in the other language. Four models generated 240 answers using greedy decoding. The base received completion prompts and the assistants used chat formatting.</p>
    <h3>Mean judge scores · 1 to 5</h3>{by_task}
    <small>Each answer receives the mean of three equally weighted ratings. Language columns group prompts by input language. Task columns pool the two languages.</small>
    <aside><b>F minus D · {delta:+.3f} points</b> &nbsp; / &nbsp; 95% paired interval [{lo:+.3f}, {hi:+.3f}]<br>{verdict} We resampled the 60 prompt-level differences 10,000 times [10]. The interval does not include uncertainty across training seeds.</aside>
    {wins}
    <figure class="fig">{histogram()}<figcaption>Distribution of the 60 paired score differences. Black bars favor F, grey bars favor D and the white bar marks ties. Most prompts tie, and the wins roughly cancel.</figcaption></figure>
    <p>The paired view in Table VII and Fig. 5 explains the null result. F and D tied on {wtl(list(fs))[1]} of 60 prompts. Of the rest, F won {wtl(list(fs))[0]} and D won {wtl(list(fs))[2]}. Wins on QA were evenly split, so the small overall difference comes from summaries and translation in opposite directions.</p>
    <figure class="fig">{bars()}<figcaption>Mean judge score (1 to 5) by input language and task for the four evaluated checkpoints.</figcaption></figure>
    <h3>Rating dimensions and output checks</h3>{dimensions}
    <small>Script match shows the share and denominator of scorable answers whose majority script matched the target. Script alone cannot distinguish Urdu from Persian. At cap counts answers that reached the output limit. Copied counts summaries that reproduced the source text.</small>
    <p>Two failure modes separate the checkpoints more clearly than the mean score. The base model ran to the output limit on {results["base"]["all"]["truncated"]} of 60 prompts, against {results["F"]["all"]["truncated"]} for F, so SFT mainly taught the models when to stop. Both SFT models, however, copied {copied["D"]} and {copied["F"]} of 20 summary sources, which the judge partly rewarded because copied text overlaps with the reference.</p>
    <h3>How we evaluated answers</h3>
    <p>{escape(judge["judge"])} scored anonymized candidates against references [9]. It ranked the good answer above the flawed answer in {len(judge["checks"])} calibration comparisons. These checks cover only simple contrasts. Shared model ancestry may favor similar response styles, so the scores should be treated as automated estimates.</p>
    <p>F scored {results["F"]["all"]["score"]-results["instruct"]["all"]["score"]:+.2f} points relative to the official Instruct baseline. Its training history differs, so the controlled estimate of CPT’s effect remains F minus D.</p>"""

    def excerpt(x):
        text = " ".join(x.split())
        return escape((text[:108]+"…" if len(text)>108 else text) or "[empty]")
    final = [r for r in scores if r["run"]=="F"]
    def example(lang, best=False):
        pick = max if best else min
        row = pick((r for r in final if r["lang"]==lang), key=lambda r:(r["score"],-len(r["prompt"])) if best else (r["score"],len(r["prompt"])))
        direct = next(r for r in scores if r["run"]=="D" and r["id"]==row["id"])
        fields = "".join(f'<p><b>{name}</b> &nbsp; <bdi dir="auto">{excerpt(row[k])}</bdi></p>'
                         for k,name in [("prompt","Prompt"),("reference","Reference"),("answer","F output")])
        fields += f'<p><b>D output</b> &nbsp; <bdi dir="auto">{excerpt(direct["answer"])}</bdi></p>'
        issue = ("" if best else "The output reached the token limit, so truncation may have affected the grade." if row["truncated"] else
                 "The dominant output script conflicts with the requested language." if row["target_ok"] is False else
                 "The answer was empty." if not row["answer"] else
                 "The weakest dimension was " + min(("correctness","instruction","language"),key=row.get) + ".")
        issue = issue and issue + " "
        return f"""<article><b>{escape(row["id"])}</b> &nbsp; <span>F {row["score"]:.2f} · D {direct["score"]:.2f}</span>
        {fields}<small>{issue}Correctness {row["correctness"]}/5 · Instruction {row["instruction"]}/5 · Language {row["language"]}/5</small></article>"""
    weak = min(("qa","summary","translation"),key=lambda t:results["F"][t]["score"])
    search = load("refinement/winner.json")
    passes = load("recovery/selection.json")["counts"]
    checks = load("recovery/checks.json")
    demo_ppl = load("demo-results/F_ppl.json")
    demo_scores = load("demo-results/summary.json") if search["epoch"] else results["F"]["all"]
    copied = sum(r["copied"] for r in scores if r["task"]=="summary" and r["run"]=="F")
    yield "ERROR ANALYSIS", "Error Analysis and Live Demo", f"""
    <p>These are the lowest-rated F responses for each input language, with ties broken by shorter prompts. Ellipses mark shortened excerpts. These are extreme cases.</p>
    {example("en")}{example("ur")}
    <h3>Representative successes</h3>
    <p>For contrast, these are the highest-rated F responses for each input language, with ties broken by longer prompts.</p>
    {example("en", True)}{example("ur", True)}
    <h3>What changed in the live demo?</h3>
    <p>F scored {results["F"][weak]["score"]:.2f} on {weak}, its weakest task, and copied {copied}/20 summary sources. A separate AI review found that 0/20 translations preserved the core meaning, even when the script matched. Continuing F on 570 examples improved lexical overlap through epoch {search["epoch"]} but still failed a simple greeting. We then used 819 generated examples plus 300 replay items per pass. An AI assistant reviewed 12 development replies for meaning and script. Scores rose from 4 to 7 to 8 before falling to 7. We locked pass two.</p>
    <figure class="fig">{grouped(("Initial","Pass 1","Pass 2","Pass 3"), ("Urdu","Roman Urdu","English"), [[c[i] for c in passes] for i in range(3)], 4, (0,1,2,3,4), height=120, legend_cols=3)}<figcaption>Development replies judged correct (out of four per language) for each demo training pass. English was already strong. The gains came from Urdu and Roman Urdu, and Urdu fell again after pass two.</figcaption></figure>
    <p>Asked <bdi dir="auto">{escape(checks[12]["turns"][0])}</bdi>, it replied <bdi dir="auto">{excerpt(checks[12]["actual"])}</bdi>. It passed 7/12 fresh checks (Urdu 2/4, Roman Urdu 2/4, English 3/4). It still mistook a question about a dozen for a request to ask a question.</p>
    <p>The demo scored {demo_scores["score"]:.2f}/5 on the same 60 prompts. Urdu validation perplexity rose from {ppl["F"]["val"]["ur"]:.2f} to {demo_ppl["val"]["ur"]:.2f}. We kept F for the controlled comparison. Familiar templates limit generalization and the review lacks an independent bilingual grader.</p>
    <h2>Conclusion</h2>
    <p>Moving ten percentage points of a fixed CPT budget from English to Urdu changed Urdu test perplexity by {ur:+.2%} and English by {en:+.2%}. With identical SFT, starting from CPT changed the mean judge score by {delta:+.3f} points, 95% interval [{lo:+.3f}, {hi:+.3f}]. {verdict} The weakest task for F was {weak}. Further work should add training seeds, hand-labelled error categories and independent bilingual review before attributing small differences to CPT.</p>
    <small>Source trail · Assignment 1 DATA_CARD.md and cleaning scripts, Wikimedia Wikipedia 20231101.en, Urdu-Instruct and Dolly 15k. The dataset manifest records source revisions and file hashes. The accompanying code includes the prompt set, run logs, scores and sampling procedure.</small>"""


REPO = "https://github.com/salarkhannn/guftagu"
WEIGHTS = "https://huggingface.co/salarkhannn/Guftagu-Qwen2.5-0.5B-Urdu-English"
REFERENCES = [
    "Qwen Team, \u201cQwen2.5 technical report,\u201d arXiv:2412.15115, 2024.",
    "E. J. Hu <i>et al.</i>, \u201cLoRA: Low-rank adaptation of large language models,\u201d in <i>Proc. ICLR</i>, 2022.",
    "M. Conover <i>et al.</i>, \u201cFree Dolly: Introducing the world\u2019s first truly open instruction-tuned LLM,\u201d Databricks, 2023. [Online]. Available: https://huggingface.co/datasets/databricks/databricks-dolly-15k",
    "large-traversaal, \u201curdu-instruct,\u201d Hugging Face dataset. [Online]. Available: https://huggingface.co/datasets/large-traversaal/urdu-instruct",
    "Wikimedia Foundation, \u201cWikipedia 20231101.en,\u201d Hugging Face dataset. [Online]. Available: https://huggingface.co/datasets/wikimedia/wikipedia",
    "G. Penedo <i>et al.</i>, \u201cFineWeb2,\u201d Hugging Face dataset. [Online]. Available: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
    "A. Conneau <i>et al.</i>, \u201cUnsupervised cross-lingual representation learning at scale,\u201d in <i>Proc. ACL</i>, 2020, pp. 8440\u20138451.",
    "I. Loshchilov and F. Hutter, \u201cDecoupled weight decay regularization,\u201d in <i>Proc. ICLR</i>, 2019.",
    "L. Zheng <i>et al.</i>, \u201cJudging LLM-as-a-judge with MT-Bench and Chatbot Arena,\u201d in <i>Proc. NeurIPS Datasets and Benchmarks Track</i>, 2023.",
    "B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. New York, NY, USA: Chapman &amp; Hall, 1993.",
    "T. Wolf <i>et al.</i>, \u201cTransformers: State-of-the-art natural language processing,\u201d in <i>Proc. EMNLP: System Demonstrations</i>, 2020, pp. 38\u201345.",
    "S. Mangrulkar <i>et al.</i>, \u201cPEFT: State-of-the-art parameter-efficient fine-tuning methods,\u201d 2022. [Online]. Available: https://github.com/huggingface/peft",
]


def main():
    css = CSS.replace("URDU_FONT", (Path("ui")/"BalooBhaijaan2.ttf").resolve().as_uri())
    html = f"""<!doctype html><meta charset="utf-8"><title>Guftagu \u00b7 CS 417</title><style>{css}</style>
    <div class="title"><h1>Guftagu: Adapting Qwen2.5-0.5B for Urdu and English</h1>
    <div class="authors"><div>Jameel Anwar<span>Reg. No. 454290</span></div><div>Sohaib Amir Bukhari<span>Reg. No. 482061</span></div></div>
    <div class="links">CS 417 Semester Project, National University of Sciences and Technology (NUST)<br>
    Code: <a href="{REPO}">{REPO}</a><br>Model weights: <a href="{WEIGHTS}">{WEIGHTS}</a></div></div><div class="cols">"""
    for tag,title,body in pages():
        html += (f"<h2>{title}</h2>" if title else "") + body
    html += '<h2 class="ref">References</h2><ol class="refs">' + "".join(f"<li>{r}</li>" for r in REFERENCES) + "</ol></div>"
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        file = Path(tmp)/"report.html"
        file.write_text(html, encoding="utf8")
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(file.as_uri())
        page.emulate_media(media="print")
        page.evaluate("document.fonts.ready")
        pdf = page.pdf(path="Report.pdf", prefer_css_page_size=True, display_header_footer=True,
                       header_template="<span></span>",
                       footer_template='<div style="width:100%;text-align:center;font:8pt Times New Roman,serif"><span class="pageNumber"></span></div>')
        browser.close()
    pages_out = len(re.findall(rb"/Type\s*/Page[^s]", pdf))
    if not 4 <= pages_out <= 6:
        raise ValueError(f"Report has {pages_out} pages; the brief requires 4 to 6")


if __name__ == "__main__":
    main()
