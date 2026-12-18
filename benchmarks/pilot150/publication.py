"""Typeset the numerical report from the complete CSVs. Use the publication Python environment."""

import argparse
import csv
import io
from pathlib import Path

from matplotlib import get_data_path
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figures" / "pilot150"
TABLES = FIGS / "tables"
OUT = ROOT / "output" / "pdf"
W, H = 630, 835
M = 40
TW = W - 2 * M
INK = "#133044"
SUB = "#405f70"
TEAL = "#006d68"
PAPER = "#ffffff"
LIGHT = "#eff5f5"
GREEN = "#e2f1ed"
RULE = "#cbdce0"
ACCENT = "#ae4414"
ADJ = "gene_robustnb"
LOCAL = ADJ + "_normal_150_3"
STRONG = ADJ + "_normal_300_6"
PLANE = ADJ + "_plane_150_3"
MEAN = ADJ + "_mean_150_3"
DIF = ADJ + "_diff_binary_100_8_24"
THREE = DIF + "_first3"
SLOCAL = ADJ + "_normal_30_3"
SSTRONG = ADJ + "_normal_60_6"
SMEAN = ADJ + "_mean_60_6"
SDIFF = ADJ + "_diff_binary_20_8_24"
PANELS = {
    "shuffle": "Shuffled expression",
    "arc": "Open gradient",
    "gradient_noise": "Gradient + shuffled genes",
    "cycle": "Genuine cycle",
    "mixed": "Cycle + gradient",
}
PALETTE = {"R": "DejaVuSans.ttf", "B": "DejaVuSans-Bold.ttf", "S": "DejaVuSerif.ttf"}
for style, filename in PALETTE.items():
    pdfmetrics.registerFont(TTFont(style, str(Path(get_data_path()) / "fonts" / "ttf" / filename)))


def rows(filename):
    with (TABLES / (filename + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def pick(table, **filters):
    selected = [r for r in table if all(str(v) == r[k] for k, v in filters.items())]
    if len(selected) != 1:
        raise ValueError((filters, len(selected)))
    return selected[0]


def pct(x):
    return f"{float(x):.2%}".replace("-", "−")


def dec(x):
    return f"{float(x):.3f}".replace("-", "−")


def fraction(r, key="calls"):
    return r[key] + "/" + r["draws"]


class Page:
    def __init__(self, part, title, subtitle):
        self.output = io.BytesIO()
        self.c = Canvas(self.output, pagesize=(W, H), invariant=True, pageCompression=1)
        self.part = part
        self.text(M, 36, "cHunter     /     SYNTHETIC BENCHMARKS", 9, "B", TEAL)
        self.text(W - M, 36, part, 9, "B", SUB, "right")
        self.line(48)
        self.text(M, 83, title, 24, "S")
        self.y = 97
        self.p(subtitle, size=10.4, after=8)

    def line(self, top):
        self.c.setStrokeColor(HexColor(RULE))
        self.c.setLineWidth(0.55)
        self.c.line(M, H - top, W - M, H - top)

    def text(self, x, y, s, size=10, font="R", color=INK, align="left"):
        width = pdfmetrics.stringWidth(s, font, size)
        lo = x - width if align == "right" else x
        if lo < M - 0.1 or lo + width > W - M + 0.1:
            raise ValueError((self.part, x, y, s, width))
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(lo, H - y, s)

    def p(self, t, *, size=9.8, after=9, c=SUB, bold=False):
        font = "B" if bold else "R"
        for line in simpleSplit(t, font, size, TW - 0.1):
            self.text(M, self.y + size, line, size, font, c)
            self.y += size * 1.445
        self.y += after

    def h(self, t):
        self.y += 7
        self.text(M, self.y + 13, t, 13.2, "B")
        self.y += 22

    def table(self, labels, data, widths, *, highlight=(), height=23, fontsize=9.3):
        if sum(widths) != TW:
            raise ValueError(widths)
        for i, vals in enumerate([labels, *data]):
            if len(vals) != len(widths):
                raise ValueError(vals)
            bg = LIGHT if not i else GREEN if i - 1 in highlight else PAPER
            y = self.y
            self.c.setFillColor(HexColor(bg))
            self.c.rect(M, H - y - height, TW, height, fill=1, stroke=0)
            x = M
            for j, (s, width) in enumerate(zip(vals, widths)):
                font = "B" if i == 0 or i - 1 in highlight else "R"
                size = fontsize - 0.5 if not i else fontsize
                if pdfmetrics.stringWidth(s, font, size) > width - 13:
                    raise ValueError((self.part, s, width, pdfmetrics.stringWidth(s, font, size)))
                self.text(
                    x + 7 if j == 0 else x + width - 7,
                    y + height / 2 + size * 0.35,
                    s,
                    size,
                    font,
                    TEAL if i - 1 in highlight else SUB if not i else INK,
                    "left" if j == 0 else "right",
                )
                x += width
            self.y += height
            self.line(self.y)
        self.y += 8

    def finish(self, foot):
        if self.y > H - 48:
            raise ValueError((self.part, self.y, "page overflow"))
        print(self.part, round(self.y), "of", H - 48)
        self.line(H - 42)
        self.text(M, H - 24, foot, 8.4, "R", SUB)
        self.c.showPage()
        self.c.save()
        return self.output.getvalue()


def phase_page():
    table = rows("summary_3000")
    p = Page(
        "PHASE RECOVERY",
        "Recovering the cycle in a mixture",
        "The 20 new draws each contain 3,000 cells. We compare 150 cyclic genes alone with the same cells and genes plus 150 unrelated gradient genes. All fits use spliced counts and include every cell.",
    )
    p.h("Agreement with the simulated phase")
    methods = [
        ("PC1–2 angle", "polar_base"),
        ("Adjusted PC1–2 angle", "polar_" + ADJ),
        ("Original cHunter", "base"),
        ("Adjustment only", ADJ),
        ("Adjusted + local mean", MEAN),
        ("Adjusted + local PCA", LOCAL),
        ("Adjusted + diffusion", DIF),
        ("Stronger local PCA", STRONG),
    ]
    data = []
    for label, m in methods:
        a, b = (pick(table, method=m, panel=k) for k in ("cycle", "mixed"))
        if not all(r["draws"] == "20" and r["missing_phase"] == "0" for r in (a, b)):
            raise ValueError(m)
        data.append([label, dec(a["native"]), dec(a["rank"]), dec(b["native"]), dec(b["rank"]), pct(b["leakage"])])
    p.table(
        ["Estimator", "Solo raw", "Solo order", "Mixed raw", "Mixed order", "Leakage"],
        data,
        [158, 72, 79, 78, 90, 73],
        highlight=(5,),
        height=22,
    )
    p.p(
        "Raw agreement is the mean cosine of fitted minus true angle after allowing a global rotation and reversal. One is perfect. Order repeats this after replacing both angles with circular ranks. Both columns average all 20 fits, including draws without a ring call.",
        size=9.3,
    )
    p.p(
        "Leakage is the percentage reduction in five-fold prediction error for the unrelated gradient from adding one sine and cosine of ranked phase to an intercept. Lower is better. A negative value means worse prediction. Only the prediction regression is cross-validated.",
        size=9.3,
    )
    pairs = rows("paired_3000")
    if [
        pick(pairs, panel=g, method=LOCAL, reference="polar_" + ADJ, measure="native")["better"]
        for g in ("cycle", "mixed")
    ] != ["0", "20"]:
        raise ValueError("Revisit the paired contrast")
    p.h("Why the mixture matters")
    p.p(
        "On the isolated cycle, the angle of the first two adjusted PCs was more accurate than the primary local PCA fit on every new draw. In the mixture, that angle tracks the unrelated gradient. Local PCA followed by cHunter recovered phase more accurately on all 20 mixtures. Using its ranked phase reduced prediction error for the gradient by just 0.59%."
    )
    p.p(
        "The adjustment uses negative binomial residuals. Local smoothing uses three half steps towards the mean of 150 neighbours. Local PCA removes the step along the leading local PC. The stronger version uses six passes and 300 neighbours. Diffusion uses 24 modes from a graph of the three adjusted PCs."
    )
    p.h("Two separate questions")
    p.p(
        "Phase recovery asks where a cell lies on a known cycle. Detection asks whether the dataset contains an unusually persistent loop. The 600-cell detection benchmark uses six passes and 60 neighbours, the same 10% neighbourhood as the stronger method here."
    )
    p.p(
        "The primary local PCA and diffusion recipes were set before these draws. The mean, adjustment alone and stronger local PCA in mixtures are exploratory. Figures select the nearest to median and the lowest raw agreement for primary local PCA on isolated cycles and diffusion on mixtures.",
        size=9.2,
    )
    return p.finish(
        "Independent phase evaluation   /   Seeds 21101–21120     •     cHunter is used in all rows below the two angles."
    )


def controls_page():
    table = rows("summary_3000")
    proj = rows("projection_summary")
    pairs = rows("projection_pairs")
    p = Page(
        "PROJECTION CHECKS",
        "Does the choice of axes explain it?",
        "In a mixed cloud, one of the first two axes can encode the gradient. We also tried other coordinate pairs and a simple way of choosing the pair without using the true phase. These are exploratory checks on the same 20 mixed draws of 3,000 cells.",
    )
    p.h("Different ways to extract an angle from the same data")

    def row(label, r):
        return [label, dec(r["native"]), dec(r["rank"]), pct(r["leakage"])]

    data = []
    for name, method, axes in [
        ("Adjusted PCs 1–2", ADJ, "12"),
        ("Adjusted PCs 1–3", ADJ, "13"),
        ("Adjusted PCs 2–3", ADJ, "23"),
        ("Adjusted PCs, pair chosen by radius", ADJ, "radius"),
        ("Local PCA, pair chosen by radius", LOCAL, "radius"),
        ("Diffusion D1–D2", DIF, "12"),
        ("Diffusion, pair chosen by radius", DIF, "radius"),
    ]:
        data.append(row(name, pick(proj, panel="mixed", method=method, projection=axes)))
    for name, m in [
        ("cHunter after local PCA", LOCAL),
        ("cHunter on diffusion modes 1–3", THREE),
        ("cHunter on 24 diffusion modes", DIF),
        ("cHunter preserving two local directions", PLANE),
    ]:
        data.append(row(name, pick(table, panel="mixed", method=m)))
    p.table(["Method", "Raw", "Order", "Leakage"], data, [285, 82, 82, 101], height=22.5, highlight=(7,))
    p.p(
        "The pair chosen by radius has the smallest standard deviation of distance to the origin divided by the mean distance, considering each pair of the first three axes. We use its ordinary polar angle. This rule was added after inspecting the initial comparison."
    )
    r = pick(pairs, panel="mixed", method=ADJ, projection="radius", measure="native")
    p.h("The gap narrows against a stronger projection")
    p.p(
        f"Relative to the adjusted PC pair chosen by radius, the local PCA pipeline gained {dec(r['mean'])} in mean raw agreement, with a paired 95% bootstrap interval of {dec(r['lower'])} to {dec(r['upper'])}. It won {r['better']} of 20 draws. Its median gain was {dec(r['median'])}. Large gains in a subset of simulations account for much of the mean difference."
    )
    delta = pick(rows("paired_3000"), panel="mixed", method=LOCAL, reference=MEAN, measure="native")
    p.p(
        f"An ordinary local mean was competitive. Compared with that mean, local PCA gained {dec(delta['mean'])} on average in mixtures, with a paired interval from {dec(delta['lower'])} to {dec(delta['upper'])}. This experiment supports count adjustment followed by smoothing. It does not settle which smoother is generally preferable."
    )
    p.p(
        "Intervals resample the 20 paired draw differences 10,000 times and take the 2.5th and 97.5th percentiles. They describe variability within this simulator. Raw, order and leakage are defined on the phase page.",
        size=9.2,
    )
    return p.finish(
        "Both diffusion fits use the same graph and the same root mean square distance to the cloud centre."
    )


def development_page():
    dev = rows("development")
    ref = rows("internal")
    p = Page(
        "DEVELOPMENT",
        "What changed the point cloud?",
        "The initial comparison uses draw 19001 with 3,000 cells and 150 cyclic genes. We evaluated many settings here. The numbers below describe development and should not be read as independent validation.",
    )
    p.h("Selected steps from the isolated-cycle screen")
    data = []
    for label, m in [
        ("Original log counts + PCA", "base"),
        ("One local step, 55 neighbours", "normal_55_1"),
        ("Local PCA without adjustment", "normal_150_3"),
        ("Corrected resistance, 24 modes", "res_binary_15_1_24"),
        ("Unadjusted diffusion, 24 modes", "diff_binary_100_8_24"),
        ("MAGIC on the same 150 genes", "magic_10_3_20"),
        ("Count adjustment alone", ADJ),
        ("Adjusted + local mean", MEAN),
        ("Adjusted + local PCA", LOCAL),
        ("Adjusted + stronger local PCA", STRONG),
        ("Adjusted + diffusion", DIF),
    ]:
        r = pick(dev, panel="cycle", method=m)
        data.append([label, dec(r["native"]), dec(r["rank"]), f"{float(r['arc90']):.1f}°", f"{float(r['ratio']):.2f}×"])
    p.table(
        ["cHunter input", "Raw", "Order", "90% arc", "Life ratio"],
        data,
        [221, 71, 74, 89, 95],
        height=21.5,
        highlight=(8,),
    )
    p.p(
        "The 90% arc is the shortest arc containing 90% of fitted angles. The life ratio divides the longest loop lifetime by the second longest. Lifetime is death minus birth in the persistence diagram. Neither diagnostic measures phase accuracy by itself.",
        size=9.4,
    )
    p.h("Nineteen internal follow-ups")
    data = []
    for name, m in [
        ("Original cHunter", "base"),
        ("Count adjustment alone", ADJ),
        ("Local PCA alone", "normal_150_3"),
        ("Adjusted + local mean", MEAN),
        ("Adjusted + local PCA", LOCAL),
        ("Adjusted + diffusion", DIF),
    ]:
        r = pick(ref, panel="cycle", method=m)
        data.append([name, dec(r["native"]), dec(r["rank"]), dec(r["native_min"]), dec(r["native_max"])])
    p.table(
        ["Isolated cycle", "Raw", "Order", "Min raw", "Max raw"],
        data,
        [220, 73, 73, 92, 92],
        height=20.5,
        highlight=(4,),
    )
    p.p(
        "The adjustment and smoothing work well together. The mean shift alone performed similarly to local PCA once the counts were adjusted. The stronger local fit used 300 neighbours and six passes. The distance-to-measure alternative left many cells disconnected. The full screen is in development.csv.",
        size=9.25,
    )
    return p.finish(
        "Development 19001   /   Internal 19002–19020     •     Raw and order are mean phase agreements. Higher is better."
    )


def large_detection_page():
    table = rows("replication")
    cal = rows("calibration_summary")
    p = Page(
        "INDEPENDENT DETECTION  /  3,000 CELLS",
        "A loop test on the larger panels",
        "For the within-gene permutation test at 3,000 cells we fixed adjusted diffusion after the internal comparisons. The same 20 new simulations also support a separate score cutoff learned from 39 other draws with no closed cycle.",
    )
    p.h("Test 1   /   Shuffle the genes in each observed dataset")
    data = []
    for panel in ("shuffle", "arc", "cycle", "mixed"):
        r = pick(table, panel=panel)
        data.append(
            [
                PANELS[panel],
                r["genes"],
                fraction(r),
                f"{float(r['median_p']):.2f}",
                f"{float(r['wilson_lower']):.1%} to {float(r['wilson_upper']):.1%}",
            ]
        )
    p.table(["Geometry", "Genes", "Calls", "Median p", "95% interval"], data, [175, 71, 76, 91, 137])
    p.p(
        "Each call requires p ≤ 0.05. We permute the cells separately in every gene and refit the entire pipeline 99 times. The p-value is one plus the number of scores at least as large as observed, divided by 100. The 95% Wilson intervals describe the fraction of datasets called within each row."
    )
    w = pick(rows("illustrations"), split="evaluation", criterion="weakest", panel="mixed")
    trial = pick(rows("replication_by_draw"), panel="mixed", seed=w["seed"])
    arc = pick(table, panel="arc")["calls"]
    p.p(
        "The score subtracts half the second-longest loop lifetime, one quarter of the third and so on from the longest, then divides by the cloud diameter times √3 / 2. Lifetime is death distance minus birth distance.",
        size=9.3,
    )
    p.p(
        f"A low p-value is evidence against independent shuffling. The test also called {arc} open gradients. The weakest mixed phase for diffusion, draw {w['seed']}, passed at p = {float(trial['p']):.2f} despite raw agreement of only {dec(w['native'])}.",
        size=9.6,
    )
    p.h("Test 2   /   Learn cutoffs from separate negative simulations")
    data = []
    for name, m, width in [
        ("Original PCA", "base", 150),
        ("Adjusted + local PCA", LOCAL, 150),
        ("Adjusted + stronger local PCA", STRONG, 150),
        ("Adjusted + diffusion", DIF, 150),
        ("Adjusted + diffusion", DIF, 300),
    ]:
        order = ("shuffle", "arc", "cycle") if width == 150 else ("noise300", "gradient_noise", "mixed")
        a, b, c = [pick(cal, method=m, genes=width, panel=kind) for kind in order]
        data.append([name, str(width), f"{float(a['cutoff']):.4f}", *(fraction(r, "positive") for r in (a, b, c))])
    p.table(
        ["cHunter input", "Genes", "Cutoff", "Shuffle", "Gradient", "Cycle"],
        data,
        [184, 56, 70, 77, 90, 73],
        height=21.5,
    )
    p.p(
        "For 150 genes the positive is an isolated cycle. For 300 genes it is a cycle plus a gradient. The 300-gene gradient control retains 150 gradient genes alongside 150 shuffled genes. The shuffle control randomizes every gene within its own panel. The full-width comparison uses its own cutoff."
    )
    p.p(
        "For each recipe and width, take the second-highest ring score among 39 shuffled controls and the second-highest among 39 open controls. Call a new panel only if it strictly exceeds both. With exchangeable draws each individual cutoff is exceeded with probability at most 2/40 on average over calibration sets. A fixed calibration sample can give a different rate."
    )
    p.p(
        "These are different decision rules. The second requires representative negative simulations and has no established threshold for biological data. Do not pool counts or choose the more favourable rule per panel.",
        size=9.3,
    )
    return p.finish(
        "Both rules use the same diameter-normalized persistence score. No simulation phase is used for detection."
    )


def save_pdf(label, pages, title):
    writer = PdfWriter()
    for heading, part in pages:
        stream = io.BytesIO(part) if isinstance(part, bytes) else part
        reader = PdfReader(stream)
        if len(reader.pages) != 1:
            raise ValueError(heading)
        writer.add_page(reader.pages[0])
        writer.add_outline_item(title=heading, page_number=len(writer.pages) - 1)
    writer.add_metadata({"/Title": title, "/Subject": "Spliced count simulations and cHunter phase reconstruction"})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (label + ".pdf")
    with path.open("wb") as dest:
        writer.write(dest)
    result = PdfReader(path)
    if len(result.pages) != len(pages) or any(len(p.extract_text()) < 85 for p in result.pages):
        raise ValueError("Incomplete PDF")
    print(path, len(result.pages), "pages")


def phase_report():
    examples = rows("illustrations")

    def example(split, panel, kind):
        r = pick(examples, split=split, panel=panel, criterion=kind)
        return (f"{split.title()} • {kind} {panel} • {r['seed']}", FIGS / f"{split}-{panel}-{kind}.pdf")

    pages = [
        ("Independent phase accuracy", phase_page()),
        ("Projections and smoothing", controls_page()),
        ("Ring detection at 3,000 cells", large_detection_page()),
        example("evaluation", "cycle", "typical"),
        example("evaluation", "cycle", "weakest"),
        example("evaluation", "mixed", "typical"),
        example("evaluation", "mixed", "weakest"),
        ("Development and internal comparisons", development_page()),
        ("First 55-neighbour pass", FIGS.parent / "embedding" / "manifold_150.pdf"),
        ("Development • 19001", FIGS / "development.pdf"),
        example("internal", "cycle", "typical"),
        example("internal", "cycle", "weakest"),
        example("internal", "mixed", "typical"),
        example("internal", "mixed", "weakest"),
    ]
    save_pdf("preprocessing-150", pages, "Finding a cycle in a mixture · 150 genes per programme")


def independent_page():
    data = rows("ring_summary")
    p = Page(
        "RING DETECTION  /  600 CELLS",
        "Does the dataset support a ring?",
        "We compared the original cHunter preprocessing with count adjustment followed by local PCA on 100 new simulated datasets per geometry. Each row uses the same 100 seeds. The five rows are paired conditions.",
    )
    p.h("Independent evaluation")
    body = []
    for panel, label in PANELS.items():
        base, local = (pick(data, panel=panel, method=m, split="confirmation") for m in ("base", SSTRONG))
        if base["draws"] != local["draws"] or base["draws"] != "100":
            raise ValueError(panel)
        ci = f"{float(local['wilson_lower']):.1%} to {float(local['wilson_upper']):.1%}"
        body.append([label, base["genes"], fraction(base), fraction(local), ci])
    p.table(
        ["Simulated geometry", "Genes", "Original", "Adjusted + local PCA", "95% interval"],
        body,
        [160, 55, 75, 139, 121],
        highlight=(3, 4),
        height=26,
    )
    p.p(
        "Entries are datasets with a ring call. Green rows contain a true cycle. Calls in the first three rows are false positives for a closed cycle. Each interval is a 95% Wilson interval for the adjusted method’s call rate across 100 independent draws.",
        size=9.5,
    )
    p.h("What counts as a detection?")
    p.p(
        "The ring score measures how much the longest loop stands out. Each loop has a lifetime, the distance at which it disappears minus the distance at which it appears. From the longest lifetime, subtract half the second longest, a quarter of the third and so on. Divide by the cloud diameter times √3 / 2."
    )
    p.p(
        "For each panel, shuffle expression across cells independently in every gene 99 times. Refit the entire procedure on each shuffle. The p-value is one plus the number of shuffled scores at least as large as observed, divided by 100. Call a ring at p ≤ 0.05, so at most four shuffles can match or beat the observation."
    )
    p.h("What changed?")
    p.p(
        "Both methods use the same 600 cells, the same spliced counts and the same 99 permutations. The original uses three principal components of log counts per 10,000. The alternative uses three principal components of negative binomial residuals, then six local PCA steps. Each step moves halfway towards the mean of 60 neighbours, only perpendicular to the leading local direction. The persistence score is unchanged."
    )
    p.p(
        "The open gradient spans roughly half of a separately simulated cycle. The wider negative panel preserves that gradient and replaces the cyclic genes by independently shuffled expression. This controls for the extra 150 genes in the mixed positive."
    )
    p.h("How to interpret a call")
    p.p(
        "The shuffle test asks whether a dataset has more ring structure than expected under gene independence. A structured open trajectory can also pass. These simulations assess that risk for two particular open controls. They cannot establish biological cycling or a universal false positive rate.",
        size=9.5,
    )
    return p.finish(
        "Fixed before the 100 new draws   /   Seeds 22001–22100     •     One recipe per column, one test per dataset."
    )


def recipe_page():
    data = rows("ring_summary")
    p = Page(
        "RING DETECTION  /  RECIPE CHECKS",
        "What did the smoothing add?",
        "We first revisited the original simulations, then locked a stronger recipe and created new draws for confirmation. The settings and samples below are reported separately. All columns count calls at p ≤ 0.05.",
    )
    p.h("Original table revisited   /   20 draws per geometry")
    body = []
    for panel in ("shuffle", "arc", "cycle", "mixed"):
        recs = [pick(data, panel=panel, method=m, split="reanalysis") for m in ("base", SLOCAL, SDIFF, SSTRONG)]
        body.append([PANELS[panel], *[fraction(r) for r in recs]])
    p.table(
        ["Simulated geometry", "Original", "Local 30 × 3", "Diffusion", "Local 60 × 6"],
        body,
        [171, 82, 103, 88, 106],
        highlight=(2, 3),
    )
    p.p(
        "The original column reproduces the archived p-values for all 80 datasets. The other columns include count adjustment. Local 30 × 3 uses 30 neighbours over three passes. Local 60 × 6 uses 60 over six passes. The stronger recipe was chosen after viewing some of these results."
    )
    p.h("Independent comparisons   /   100 draws per geometry")
    body = []
    for label, m in [
        ("Original PCA", "base"),
        ("Adjustment only", ADJ),
        ("Adjusted + mean", SMEAN),
        ("Adjusted + diffusion", SDIFF),
        ("Adjusted + local PCA", SSTRONG),
    ]:
        recs = [pick(data, panel=g, method=m, split="confirmation") for g in PANELS]
        body.append([label, *[fraction(r) for r in recs]])
    p.table(
        ["Recipe", "Shuffle", "Open", "Open + noise", "Cycle", "Mixture"],
        body,
        [148, 71, 66, 110, 71, 84],
        highlight=(4,),
        height=22,
    )
    p.p(
        "Open + noise preserves the gradient and shuffles the cycle panel. Mean uses the same six half steps and 60 neighbours as local PCA but moves in every direction. Diffusion uses a graph connecting 20 nearest neighbours in either direction, eight walk steps and 24 nonconstant coordinates. Every variant has its own permutation distribution.",
        size=9.5,
    )
    p.h("How many changed calls?")
    pairs = rows("ring_pairs")
    body = []
    for g in ("cycle", "mixed"):
        r = pick(pairs, panel=g, method=SSTRONG, split="confirmation")
        body.append([PANELS[g], r["both"], r["base_only"], r["method_only"], r["neither"]])
    p.table(
        ["Positive geometry", "Both", "Original only", "Local PCA only", "Neither"],
        body,
        [163, 68, 109, 129, 81],
        height=21.5,
    )
    p.p(
        "Each paired row adds to 100. It counts the draws where both pipelines, the original alone, the adjusted local pipeline alone or neither made a call. We do not choose the best p-value across settings.",
        size=9.4,
    )
    contrast = pick(rows("local_vs_mean"), panel="mixed")
    p.p(
        f"Of 100 mixtures, local PCA alone detected {contrast['method_only']} and averaging alone detected {contrast['mean_only']}. The gain was {100 * float(contrast['mean']):.0f} percentage points (95% interval {100 * float(contrast['lower']):.0f} to {100 * float(contrast['upper']):.0f}, 10,000 paired bootstrap samples). This comparison was added after viewing partial results.",
        size=9.4,
    )
    return p.finish(
        "The original 20 draws and the 100 new draws are disjoint. Negative and positive rows within a draw share inputs."
    )


def small_phase_page():
    data = rows("phase_summary")
    calls = rows("phase_by_call")
    p = Page(
        "RING DETECTION  /  PHASE CHECK",
        "Was the right cycle recovered?",
        "We scored all 100 new draws of each positive geometry, including every missed detection. The first two rows give ordinary angles of the first two PCs. The remaining rows use cHunter on the longest loop.",
    )
    p.h("Mean agreement across every 600-cell draw")
    body = []
    for label, m in [
        ("PC1–2 angle", "polar_base"),
        ("Adjusted PC1–2 angle", "polar_" + ADJ),
        ("Original cHunter", "base"),
        ("Adjustment only", ADJ),
        ("Adjusted + mean", SMEAN),
        ("Adjusted + diffusion", SDIFF),
        ("Adjusted + local PCA", SSTRONG),
    ]:
        a, b = [pick(data, split="confirmation", panel=g, method=m) for g in ("cycle", "mixed")]
        if any(r["draws"] != "100" or r["missing_phase"] != "0" for r in (a, b)):
            raise ValueError((label, "Report missing phase explicitly"))
        body.append([label, dec(a["native"]), dec(a["rank"]), dec(b["native"]), dec(b["rank"]), pct(b["leakage"])])
    p.table(
        ["Estimator", "Solo raw", "Solo order", "Mixed raw", "Mixed order", "Leakage"],
        body,
        [158, 72, 79, 78, 90, 73],
        highlight=(6,),
        height=23.5,
    )
    p.p(
        "Raw agreement is mean cosine agreement with true phase after global rotation and optional reversal. One is perfect. Order repeats it after replacing angles with circular ranks. Leakage is the reduction in held-out squared error for the gradient when predicting it with one sine and cosine of ranked phase instead of just an intercept. Lower is better.",
        size=9.4,
    )
    p.h("Calls and misses for the adjusted local PCA method")
    body = []
    for g in ("cycle", "mixed"):
        for call in (1, 0):
            subset = [r for r in calls if r["panel"] == g and r["method"] == SSTRONG and r["positive"] == str(call)]
            if not subset:
                continue
            r = subset[0]
            body.append(
                [
                    PANELS[g],
                    "Call" if call else "Miss",
                    r["draws"],
                    dec(r["native"]),
                    dec(r["native_min"]),
                    dec(r["native_max"]),
                ]
            )
    p.table(
        ["Geometry", "Decision", "Draws", "Mean raw", "Min raw", "Max raw"], body, [155, 80, 67, 86, 81, 81], height=22
    )
    p.p(
        "The conditional means describe subsets selected by the test. Use the first table for the overall comparison. Individual draws can recover a useful phase with a weak ring score or the reverse."
    )
    seed = 22001
    obs = pick(rows("ring_by_draw"), panel="mixed", split="confirmation", seed=seed, method=SSTRONG)
    control = pick(rows("ring_by_draw"), panel="gradient_noise", split="confirmation", seed=seed, method=SSTRONG)
    phase = pick(rows("phase_by_draw"), panel="mixed", split="confirmation", seed=seed, method=SSTRONG)
    p.h("A useful counterexample")
    p.p(
        f"In the first independent draw, {seed}, the mixed phase agreement reached {dec(phase['native'])} even though the test missed the cycle (p = {float(obs['p']):.2f}). In that same draw the gradient with shuffled genes triggered a false ring call (p = {float(control['p']):.2f}). The following plots keep this example alongside a typical one."
    )
    p.p(
        "The typical example has the adjusted local PCA agreement nearest the median among 100 mixed draws. The weakest example has the lowest agreement. Colours use one global alignment for each fit.",
        size=9.3,
    )
    return p.finish(
        "All results on this page use the new 600-cell evaluation set. A negative leakage value indicates worse prediction."
    )


def small_projections_page():
    data = rows("projection_600_summary")
    phase = rows("phase_summary")
    pairs = rows("projection_600_pairs")
    p = Page(
        "RING DETECTION  /  PHASE DIAGNOSTIC",
        "How close can a projection get?",
        "We checked a stronger angle baseline after reviewing the 600-cell study. These results reuse the same 100 mixtures, including every missed detection. Choosing an angle is a separate task from testing for a ring.",
    )
    p.h("Recovering phase in the mixed panel")

    def line(label, r):
        return [label, dec(r["native"]), dec(r["rank"]), pct(r["leakage"])]

    body = []
    for label, m, axes in [
        ("Adjusted PCs 1–2", ADJ, "12"),
        ("Adjusted PCs 1–3", ADJ, "13"),
        ("Adjusted PCs 2–3", ADJ, "23"),
        ("Adjusted PCs, pair chosen by radius", ADJ, "radius"),
        ("After local mean, pair chosen by radius", SMEAN, "radius"),
        ("After diffusion, pair chosen by radius", SDIFF, "radius"),
        ("After local PCA, pair chosen by radius", SSTRONG, "radius"),
    ]:
        body.append(line(label, pick(data, panel="mixed", method=m, projection=axes)))
    body.append(line("cHunter after local PCA", pick(phase, panel="mixed", method=SSTRONG, split="confirmation")))
    p.table(["Estimator", "Raw", "Order", "Leakage"], body, [285, 82, 82, 101], height=23, highlight=(7,))
    p.p(
        "For each pair among the first three axes, take each point’s distance from the origin. Choose the pair with the smallest standard deviation of distances divided by their mean. Use its polar angle. This uses the observed cloud alone. True phase is used only for scoring. The previous page defines the three measures."
    )
    p.h("The choice of baseline changes the conclusion")
    ag = pick(pairs, panel="mixed", method=ADJ, projection="radius", measure="native")
    p.p(
        f"Compared with the adjusted PC pair chosen by radius, cHunter after local PCA differed by {dec(ag['mean'])} in mean raw agreement (95% paired interval {dec(ag['lower'])} to {dec(ag['upper'])}). It scored higher on {ag['better']} of 100 draws. These data do not establish a general advantage for phase accuracy."
    )
    p.p(
        "Choosing the projection on the smoothed cloud also gave competitive raw agreement. The cHunter angle recovered circular order more closely on average and predicted less of the unrelated gradient in the one-harmonic regression. None of the angle comparisons enters the detection rule."
    )
    p.p(
        "The interval uses the 2.5th and 97.5th percentiles of 10,000 means after resampling the 100 paired differences. The analysis is exploratory.",
        size=9.4,
    )
    examples = rows("ring_examples")
    first = pick(examples, first_correct=1)["seed"]
    count = sum(int(r["all_five_correct"]) for r in examples)
    p.h("How the examples were selected")
    p.p(
        f"We show the original draw 19001 and first independent draw 22001, followed by the first complete success, draw {first}. The adjusted method detected both positives and made no calls on all three controls on {count} of 100 draws. This example illustrates success by design. Typical and weakest phase fits follow."
    )
    return p.finish(
        "The 3,000-cell study uses a different set of draws. See the phase report for the larger-panel comparison."
    )


def ring_report():
    selected = rows("illustrations_600")
    success = pick(rows("ring_examples"), first_correct=1)["seed"]
    seed = pick(selected, panel="mixed", criterion="typical")["seed"]
    pages = [
        ("Ring calls in 100 new draws", independent_page()),
        ("Original comparison and follow-ups", recipe_page()),
        ("Phase recovery on every positive", small_phase_page()),
        ("Projection diagnostic", small_projections_page()),
        ("Original draw 19001", FIGS / "ring-19001.pdf"),
        ("First independent draw 22001", FIGS / "ring-22001.pdf"),
        ("First complete success " + success, FIGS / f"ring-{success}.pdf"),
        ("Phase in the same mixture", FIGS / "confirmation-mixed-example.pdf"),
        ("Typical mixed draw " + seed, FIGS / f"ring-{seed}.pdf"),
        ("Typical mixed phase", FIGS / "confirmation-mixed-typical.pdf"),
        ("Weakest mixed phase", FIGS / "confirmation-mixed-weakest.pdf"),
        ("Typical isolated phase", FIGS / "confirmation-cycle-typical.pdf"),
        ("Weakest isolated phase", FIGS / "confirmation-cycle-weakest.pdf"),
    ]
    save_pdf("ring-detection", pages, "Ring-score calls in synthetic expression panels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("phase", "ring", "all"))
    choice = parser.parse_args().part
    if choice in ("phase", "all"):
        phase_report()
    if choice in ("ring", "all"):
        ring_report()
