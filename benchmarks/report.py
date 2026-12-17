"""Typeset the benchmark brief and place the scientific figures as vector artwork."""

import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from .evidence import CORE, DISPLAY, Evidence, interval, percent
from .storage import HERE, OUT

WIDTH, HEIGHT = A4
LEFT = 45
RIGHT = WIDTH - LEFT
TEXT = RIGHT - LEFT
NAVY = "#142E3A"
INK = "#213C47"
TEAL = "#006F67"
MUTED = "#526572"
LINE = "#CBD8DA"
BG = "#EEF4F3"
SOURCE = "https://github.com/kmaggs/cocycle-hunter/tree/benchmarks/velocycle-scprisma/benchmarks"
OUTFILE = HERE / "output/pdf/benchmark-report.pdf"
PAGES = 9


def fonts():
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for label, file in [("Body", "DejaVuSans.ttf"), ("Bold", "DejaVuSans-Bold.ttf"), ("Heading", "DejaVuSerif.ttf")]:
        pdfmetrics.registerFont(TTFont(label, str(folder / file)))


class Brief:
    def __init__(self):
        fonts()
        self.stream = io.BytesIO()
        self.c = canvas.Canvas(self.stream, pagesize=A4, pageCompression=1, invariant=1)
        self.page = 0
        self.art = {}

    def line(self, y):
        self.c.setLineWidth(0.6)
        self.c.setStrokeColor(HexColor(LINE))
        self.c.line(LEFT, HEIGHT - y, RIGHT, HEIGHT - y)

    def text(self, x, y, s, size=10, font="Body", color=INK, align="left", limit=None):
        s = str(s)
        width = pdfmetrics.stringWidth(s, font, size)
        if width > (limit or TEXT) + 0.5:
            raise ValueError(f"Long line on page {self.page} ({width:.1f} pt): {s}")
        if y > HEIGHT - 18:
            raise ValueError(f"Footer overflow: {s}")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        fn = {"left": self.c.drawString, "right": self.c.drawRightString, "center": self.c.drawCentredString}[align]
        fn(x, HEIGHT - y, s)

    def para(self, y, s, size=9.6, color=INK, width=TEXT, x=LEFT):
        style = ParagraphStyle("body", fontName="Body", fontSize=size, leading=size * 1.43, textColor=HexColor(color))
        p = Paragraph(escape(s), style)
        _, h = p.wrap(width, HEIGHT)
        if y + h > HEIGHT - 58:
            raise ValueError(f"Body overrun on page {self.page} at {y + h:.1f} pt: {s[:90]}")
        p.drawOn(self.c, x, HEIGHT - y - h)
        return y + h

    def title(self, section, heading, intro):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.c.bookmarkPage(f"page{self.page}")
        self.c.addOutlineEntry(heading, f"page{self.page}")
        self.text(LEFT, 34, "cHunter   /   SINGLE-CELL BENCHMARKS", 8.2, "Bold", TEAL)
        self.text(RIGHT, 34, section.upper(), 8.2, "Bold", MUTED, "right")
        self.line(46)
        self.text(LEFT, 82, heading, 22, "Heading", NAVY)
        y = self.para(96, intro, 10.2, MUTED)
        self.line(HEIGHT - 45)
        self.text(LEFT, HEIGHT - 27, "Analysis code and source tables", 8.5, "Bold", TEAL)
        self.c.linkURL(SOURCE, (LEFT, 21, LEFT + 167, 37), relative=0, thickness=0)
        self.text(RIGHT, HEIGHT - 27, f"{self.page}   /   {PAGES}", 8.4, "Bold", MUTED, "right")
        return y

    def section(self, y, heading):
        self.text(LEFT, y + 13, heading, 11.2, "Bold", NAVY)
        return y + 20

    def table(self, y, heads, rows, widths, step=22, font=8.6):
        if abs(sum(widths) - 1) > 0.001:
            raise ValueError("Column widths must sum to 1")
        for i, row in enumerate([heads, *rows]):
            base = y + i * step
            if i == 0 or row[0] == "scPrisma*":
                self.c.setFillColor(HexColor(BG if not i else "#F5F1F8"))
                self.c.rect(LEFT, HEIGHT - base - step, TEXT, step, fill=1, stroke=0)
            x = LEFT
            for j, (value, share) in enumerate(zip(row, widths, strict=True)):
                w = TEXT * share
                self.text(
                    x + 5 if not j else x + w - 5,
                    base + step / 2 + font * 0.34,
                    value,
                    font - 0.7 if i == 0 else font,
                    "Bold" if not i or not j else "Body",
                    TEAL if not i else INK,
                    "left" if not j else "right",
                    w - 9,
                )
                x += w
            if i:
                self.line(base + step)
        return y + step * (1 + len(rows))

    def figure(self, name, top, width=TEXT):
        path = HERE / "figures" / (name + ".pdf")
        art = PdfReader(path).pages[0]
        ratio = width / float(art.mediabox.width)
        height = ratio * float(art.mediabox.height)
        self.art[self.page - 1] = (art, ratio, (WIDTH - width) / 2, HEIGHT - top - height)
        return top + height

    def link(self, y, text, url):
        self.text(LEFT, y, text, 8.7, "Bold", TEAL)
        self.c.linkURL(
            url,
            (LEFT, HEIGHT - y - 3, LEFT + pdfmetrics.stringWidth(text, "Bold", 8.7), HEIGHT - y + 10),
            relative=0,
            thickness=0,
        )

    def save(self):
        if self.page != PAGES:
            raise ValueError("Unexpected report length")
        self.c.save()
        self.stream.seek(0)
        doc = PdfReader(self.stream)
        writer = PdfWriter()
        writer.clone_document_from_reader(doc)
        for idx, (art, ratio, x, y) in self.art.items():
            writer.pages[idx].merge_transformed_page(art, Transformation().scale(ratio).translate(x, y))
        writer.add_metadata(
            {"/Title": "Three tests of cyclic order in single-cell data", "/Author": "cHunter benchmarks"}
        )
        OUTFILE.parent.mkdir(exist_ok=True, parents=True)
        with OUTFILE.open("wb") as f:
            writer.write(f)


def overview(doc, e):
    meta = e.summary()
    y = doc.title(
        "Comparison overview",
        "Three tests of cyclic order",
        "We gave cHunter, PCA, VeloCycle and scPrisma the same cells and genes within each test. Only the simulations have a known phase for every cell.",
    )
    y = doc.table(
        y + 18,
        ["Method", "Isolated", "With gradient", "Fibroblasts", "Prostate", "Adj. P"],
        e.primary(),
        [0.19, 0.135, 0.19, 0.18, 0.16, 0.145],
        step=24,
        font=9.2,
    )
    y = doc.para(
        y + 9,
        "All scores use circular ranks. Simulation columns give mean agreement with true phase (0 to 1). Fibroblasts show median error reduction for withheld genes on the small panel. Prostate shows the fraction of correctly ordered stage triplets. P values apply only to prostate, with Holm adjustment across four methods. *The additional scPrisma run estimates alpha from the data. This post hoc check lies outside the four tests.",
        8.4,
        MUTED,
    )
    y = doc.section(y + 21, "1    Can the method separate a cycle from a gradient?")
    y = doc.para(
        y,
        f"Mean agreement changed by {e.change('chunter')['mean']:+.3f} for cHunter, {e.change('pca')['mean']:+.3f} for PCA, {e.change('velocycle')['mean']:+.3f} for VeloCycle and {e.change('scprisma')['mean']:+.3f} for scPrisma after adding an independent gradient. Each comparison uses the same 20 simulation draws.",
    )
    y = doc.section(y + 18, "2    Does the order predict genes that were left out?")
    delta = e.one("marker_contrasts", panel="cap", scale="rank", adjustment="depth", first="chunter", minus="velocycle")
    y = doc.para(
        y,
        f"cHunter had greater error reduction than VeloCycle for {int(delta['positive'])} of 73 markers. Taking the median of within-gene differences gives {100 * delta['median']:+.2f} percentage points. The table instead takes each method’s median over genes. No sequenced cell had its phase measured independently.",
    )
    y = doc.section(y + 18, "3    Can the order recover a known intervention sequence?")
    y = doc.para(
        y,
        f"We hid collection times during fitting. After adjustment, {meta['positive']} of the four methods reached P ≤ 0.05 for stage ordering. Linear PC1 and diffusion orderings scored {percent(e.stage('pc1').agreement)} and {percent(e.stage('dpt').agreement)}. Agreement with this sequence alone cannot demonstrate a closed cycle.",
    )
    y = doc.section(y + 19, "How to read the comparison")
    doc.para(
        y,
        "Phase accuracy and evidence for a cycle are separate questions. The prostate VeloCycle fit uses one count matrix outside the paired cell-cycle workflow. Pages 6–7 examine angle spacing and joint outcomes in mixtures. Pages 8–9 give software checks and methods.",
        9.3,
        MUTED,
    )


def simulation_page(doc, e):
    y = doc.title(
        "01   /   Simulations",
        "Recovering a known cycle",
        "Each of 20 draws pairs a 3,000-cell, 300-gene circle with a mixture containing a further 300 genes along an independent gradient. All inferred orders are compared up to rotation and one reversal.",
    )
    y = doc.figure("simulation", y + 9, 477)
    y = doc.para(
        y + 7,
        "A, B. Small points are independent draws. Large symbols and lines show means and 95% paired-draw bootstrap intervals. High agreement and little prediction of the unrelated gradient are jointly desirable. C. Actual angle spacing versus ranks on the mixtures. D. A separate RNA model tests the order of cells and gene peaks. E. Counts of nominal ring tests against 99 within-gene shuffles per draw. Reduced tests use 600 cells and 150 genes per block. We added tests on 3,000 cells with 300 genes per block after viewing those results. F. Predictability of the gradient and cycle from the original data, scPrisma filtering or harmonic residuals. More remaining signal gives a higher score.",
        8.4,
        MUTED,
    )
    y = doc.section(y + 14, "Paired differences in the mixture")
    doc.para(
        y,
        f"For cHunter minus VeloCycle the mean difference in rank agreement was {interval(e.compare('chunter', 'velocycle'))}. For cHunter minus scPrisma it was {interval(e.compare('chunter', 'scprisma'))}. Brackets show 95% bootstrap intervals over draws. The ring tests address disrupted gene associations separately.",
        9.3,
    )


def cap_page(doc, e):
    y = doc.title(
        "02   /   Cultured fibroblasts",
        "Predicting withheld expression",
        "The phase model never sees the test markers. Five folds withhold 73 different S and G2/M genes in total. Eight additional genes orient the cycle. All readouts use the original unsmoothed RNA data.",
    )
    y = doc.figure("fibroblasts", y + 11, 491)
    y = doc.para(
        y + 7,
        "A, B. Each dot represents one gene. Large dots and lines show medians and interquartile ranges. We compare a depth-only baseline with a model that adds a sine and cosine of phase. C, D. Positive offsets indicate a later spliced peak under the orientation set by the eight anchors. The plots use circular ranks for all methods.",
        8.5,
        MUTED,
    )
    y = doc.section(y + 12, "How much does the training panel matter?")
    y = doc.table(
        y + 3,
        ["Method", "Small gain", "Large gain", "Later peaks", "Signed lag", "Abs. lag"],
        e.validation(),
        [0.19, 0.17, 0.17, 0.18, 0.155, 0.135],
        step=20,
        font=8.5,
    )
    doc.para(
        y + 9,
        "Both gains are median reductions in held-out squared error. The last three columns refer to the small panel and show the positive count, median signed offset and median absolute offset in radians. The direction depends on the S-to-G2/M convention. These offsets are neither elapsed time nor estimates of RNA velocity.",
        8.5,
        MUTED,
    )


def prostate_page(doc, e):
    y = doc.title(
        "03   /   Mouse prostate",
        "Reconstructing withdrawal and recovery",
        "Each draw samples 50 luminal L1 cells from each of 22 libraries before shared panel exclusions. The 11 stages cover intact tissue, four collections after castration and six after androgen add-back.",
    )
    y = doc.figure("regeneration", y + 6, 441)
    y = doc.para(
        y + 6,
        "A. The first draw, with intact centered at zero and one display reversal allowed. Curves show phase density (von Mises kernel, concentration 8) and dots mark stage means. C and R labels give days since castration and add-back. B, C. Points are 20 refits. Lines span their range, filled symbols show means and diamonds show mean chance agreement. A positive distance contrast means day 28 of regeneration lies closer to intact than day 28 after castration. D. Mean concentration across refits with interquartile ranges. A low resultant R makes a stage direction unstable.",
        8.2,
        MUTED,
    )
    y = doc.table(
        y + 9,
        ["Method", "Both", "Series 1", "Series 2", "Adj. P", "Return", "Refit"],
        e.chronology(),
        [0.188, 0.14, 0.14, 0.14, 0.13, 0.135, 0.127],
        step=18,
        font=8.2,
    )
    doc.para(
        y + 7,
        "All panels use rank angles. Return is the mean contrast in rank radians. Refit is median agreement on overlapping cells. The two series are descriptive checks. Twenty draws reuse cells and do not provide biological replication.",
        8.2,
        MUTED,
    )


def composition_page(doc, e):
    meta = e.exchanges()
    y = doc.title(
        "03   /   Mouse prostate   /   Sensitivity",
        "Does including L2 and L3 change the order?",
        f"This post hoc analysis pools {meta['people']:,} eligible L1, L2 and L3 cells. Each paired sample keeps 50 cells per library and substitutes {meta['low']} to {meta['high']} of 1,100 L1 cells with L2 or L3. We refit all methods on each sample.",
    )
    y = doc.figure("composition", y + 12, 481)
    y = doc.para(
        y + 6,
        "A. Bars show the average fraction of sampled cells from each additional subtype. Diamonds show the combined fraction among all eligible luminal cells at that stage. Balancing libraries changes these proportions. C and R denote days after castration and add-back. B, C. Each point is a paired difference in stage triplet agreement, pooled minus L1. Lines span the range and large dots show means across 20 draws per panel.",
        8.4,
        MUTED,
    )
    y = doc.section(y + 12, "Changes on the main androgen-response panel")
    y = doc.table(
        y + 4,
        ["Method", "L1", "All three", "Mean Δ", "Abs. Δ", "Shared Δ", "Return Δ", "Order"],
        e.composition(),
        [0.158, 0.10, 0.125, 0.118, 0.108, 0.134, 0.136, 0.121],
        step=19,
        font=8.3,
    )
    y = doc.para(
        y + 7,
        "Mean Δ and Abs. Δ are the signed and absolute changes in rank triplet agreement, averaged over pairs in percentage points. Shared Δ uses only shared L1 cells with each fit’s full spacing. Return Δ is the change in angular contrast in radians. Order gives median rank agreement on shared L1 cells.",
        8.4,
        MUTED,
    )
    y = doc.section(y + 11, "How to interpret the differences")
    doc.para(
        y,
        "The detection screen retained Mak in one additional pooled sample. The feature sets were identical within the other 39 pairs. Both comparisons keep the same 22 libraries. They measure sensitivity to cellular composition under the raw-count workflow. Small average shifts alone cannot establish equivalence.",
        9.2,
    )


def spacing_page(doc, e):
    y = doc.title(
        "Checks   /   Angle spacing",
        "How much does angle spacing matter?",
        "Circular ranks place cells at equal intervals around the circle, with midranks for ties. Native angles keep the spacing of the fit. The same cells and fitted orders underlie both sets of scores.",
    )
    y = doc.section(y + 15, "Mixture phase recovery and fibroblast marker prediction")
    rows = [
        [
            DISPLAY[m],
            f"{e.sim(m)['mean']:.3f}",
            f"{e.sim(m, metric='native')['mean']:.3f}",
            percent(e.markers(m)["median"]),
            percent(e.markers(m, scale="native")["median"]),
            percent(e.markers(m, "cap_large")["median"]),
            percent(e.markers(m, "cap_large", "native")["median"]),
        ]
        for m in CORE
    ]
    y = doc.table(
        y + 4,
        ["Method", "Mix rank", "Mix native", "Small rank", "Small native", "Large rank", "Large native"],
        rows,
        [0.165, 0.119, 0.131, 0.14, 0.153, 0.14, 0.152],
        step=19.5,
        font=8.2,
    )
    y = doc.para(
        y + 7,
        "Mix gives mean phase agreement across 20 simulations. The small and large panels give median error reductions for the same 73 withheld fibroblast genes. scPrisma supplies a permutation, so both versions of its phase use equal spacing.",
        8.6,
        MUTED,
    )
    for pooled in (False, True):
        label = "L1, L2 and L3" if pooled else "L1 only"
        y = doc.section(y + 16, "Prostate chronology and return toward intact samples, " + label)
        rows = []
        for m in CORE:
            score = e.pooled(m)
            subset = e.select("luminal_fits" if pooled else "fits", panel="prostate", method=m)
            if len(subset) != 20:
                raise ValueError("Incomplete prostate concentration check")
            rows.append(
                [
                    DISPLAY[m],
                    percent(score.pooled if pooled else score.l1),
                    percent(score.native_pooled if pooled else score.native_l1),
                    f"{(score.return_pooled if pooled else score.return_l1):+.2f}",
                    f"{(score.native_return_pooled if pooled else score.native_return_l1):+.2f}",
                    f"{int((subset.native_resultant > 0.90).sum())}/20",
                ]
            )
        y = doc.table(
            y + 4,
            ["Method", "Rank order", "Native order", "Rank return", "Native return", "R > 0.90"],
            rows,
            [0.18, 0.153, 0.175, 0.165, 0.181, 0.146],
            step=19.5,
            font=8.3,
        )
    y = doc.para(
        y + 8,
        "Order is mean agreement over 165 stage triplets per fit. Return is the mean difference between the distances from intact to late castration and late regeneration, in radians on the corresponding scale. Both tables use the main androgen-response panel. Only the L1 rank scores entered the four primary tests.",
        8.6,
        MUTED,
    )
    y = doc.section(y + 15, "Why the two readings can differ")
    doc.para(
        y,
        "R here measures how tightly all native cell angles in a fit cluster, across stages. High values flag fits in which ranking can expand a narrow arc around the circle. Changing the spacing can move the mean direction of each stage even when individual cells retain their order. A return measured in rank angles describes relative position in this sample. Neither scale provides a clock.",
        9.5,
    )


def joint_page(doc, e):
    y = doc.title(
        "Checks   /   Simulated mixtures",
        "Two outcomes in the same draw",
        "Did one method recover the cycle better while also picking up less of the unrelated gradient? We compared fitted orders on the same 3,000 cells in each of 20 simulations.",
    )
    y = doc.figure("joint", y + 12, 471)
    y = doc.para(
        y + 3,
        "Each dot compares cHunter with the method above the panel. To the right of zero, cHunter tracks the true cycle more closely. Above zero, it predicts less of the gradient (comparator gain minus cHunter gain). The upper right favors cHunter on both measures. The lower left favors the comparator on both. Some dots overlap.",
        8.7,
        MUTED,
    )
    for gradient, label in (("arc_gain", "A    Circular ranks"), ("arc_native", "B    Original spacing")):
        y = doc.section(y + 8, label)
        rows = []
        for m in (*CORE[1:], "scprisma_alpha"):
            v = e.joint(m, gradient)
            rows.append(
                [
                    DISPLAY.get(m, "scPrisma*"),
                    v.first_both,
                    v.second_both,
                    v.first_phase_only,
                    v.first_gradient_only,
                    v.ties,
                ]
            )
        y = doc.table(
            y + 3,
            ["Comparator", "cHunter both", "Other both", "Cycle only", "Gradient only", "Tied"],
            rows,
            [0.22, 0.165, 0.165, 0.16, 0.18, 0.11],
            step=16,
            font=8.4,
        )
    doc.para(
        y + 9,
        "Cycle only and Gradient only count draws favoring cHunter on just that measure and its comparator on the other. Tied includes a tie on either measure. The star marks fitted α. We added this descriptive check after seeing partial results. Counts ignore the size of a difference. Both orders can be weak even when one scores better.",
        8.5,
        MUTED,
    )


def sensitivity_page(doc, e):
    y = doc.title(
        "Checks   /   Model choices",
        "Which results depend on the settings?",
        "Sensitivity analyses use fixed alternatives on matched data. Within each method, the first row gives the main configuration. No parameter was chosen by its score.",
    )
    y = doc.section(y + 11, "Training settings and RNA representation")
    rows = []
    for m, label in (
        ("chunter", "cHunter, 3 PCs"),
        ("chunter2", "cHunter, 2 PCs"),
        ("chunter_su", "cHunter, 3 PCs, S + U"),
        ("chunter2_su", "cHunter, 2 PCs, S + U"),
        ("pca", "PCA"),
        ("pca_su", "PCA, S + U"),
        ("velocycle", "VeloCycle, 5,000 steps"),
        ("velocycle200", "VeloCycle, 200 steps"),
        ("scprisma", "scPrisma, 100 steps"),
        ("scprisma_alpha", "scPrisma, fitted alpha"),
        ("scprisma300", "scPrisma, 300 steps"),
        ("scprisma_numpy", "scPrisma, NumPy"),
    ):
        large = m not in ("scprisma300", "scprisma_numpy")
        real = not (m.endswith("_su") or m == "velocycle200")
        rows.append(
            [
                label,
                f"{e.sim(m, 'circle')['mean']:.3f}" if large else "n/a",
                f"{e.sim(m)['mean']:.3f}" if large else "n/a",
                f"{e.sim(m, 'mixed', 'native')['mean']:.3f}" if large else "n/a",
                percent(e.markers(m)["median"]) if real else "n/a",
                percent(e.stage(m).agreement) if real else "n/a",
            ]
        )
    y = doc.table(
        y + 3,
        ["Configuration", "Isolated", "Mixture", "Native", "Fibroblasts", "Prostate"],
        rows,
        [0.337, 0.127, 0.12, 0.108, 0.162, 0.146],
        step=17.7,
        font=8.15,
    )
    y = doc.para(
        y + 8,
        "S + U denotes separate spliced and unspliced features. The first two scores measure phase order, while Native keeps the original angles for the mixture. Fibroblasts use the small marker panel. Prostate uses the main androgen panel. The 300-step and NumPy runs also fit alpha. We show n/a for untested settings.",
        8.4,
        MUTED,
    )
    y = doc.section(y + 13, "Concentration and solver behavior")
    warnings = sum(int(e.tables[name].matmul.sum()) for name in ("fits", "luminal_fits"))
    high = [int(e.fit("chunter", p).high_concentration) for p in ("circle", "mixed")]
    y = doc.para(
        y,
        f"cHunter had native resultant length above 0.90 in {high[0]} of 20 isolated cycles and {high[1]} of 20 mixtures. A concentrated angle can look well spread after ranking. A soft row or column sum differed from one by more than 0.1 in {e.solver_errors('scprisma')}/40 large scPrisma tutorial fits and {e.solver_errors('scprisma_alpha')}/40 with fitted alpha. All rounded permutations were checked. Across all configurations, {warnings} runs logged matrix multiplication warnings. Each successful result passed a finite-value check.",
        9.1,
    )
    y = doc.section(y + 13, "Prostate panel and VeloCycle input sensitivity")
    sub = ", ".join(f"{DISPLAY[m]} {percent(e.stage(m, 'prostate_legacy').agreement)}" for m in CORE)
    meta = e.summary()
    match = "matched exactly" if meta["all_agree"] else "showed differences"
    y = doc.para(
        y,
        f"With the historical 29-gene panel, mean stage scores were {sub}. In fibroblasts, the VeloCycle paired helper and spliced-only adapter {match}. Replacing the spliced input with the sum of the two RNA layers gave order agreement of {meta['min_proxy']:.3f} to {meta['max_proxy']:.3f} with the spliced fit. This does not validate the prostate count proxy.",
        9.1,
    )
    y = doc.section(y + 13, "Software check")
    replay = e.backend()
    numerical = ""
    if replay:
        numerical = f" In {replay['n']} paired cHunter fits, {replay['warnings']} logged matrix warnings with Accelerate and {replay['alternative']} with OpenBLAS. The maximum aligned angle difference was {replay['maximum']:.3g} rad."
    doc.para(
        y,
        f"The first draw of eight panels was repeated with the original VeloCycle dependency pins. The minimum rank agreement between installations was {meta['min_stack']:.6f}. This is a check of software reproducibility.{numerical}",
        9.1,
    )


def methods_page(doc, e):
    meta = e.summary()
    design = json.loads((OUT / "prostate_design.json").read_text())
    extra = e.exchanges()
    y = doc.title(
        "Checks   /   Sources",
        "How the comparisons were made",
        f"The analysis recorded {meta['completed']:,} successful fits out of {meta['fits']:,} attempts, including controls and alternative settings. The pooled-subtype sensitivity added {extra['completed']} successful fits out of {extra['fits']}. Fit counts do not measure biological replication.",
    )
    y = doc.section(y + 11, "Inputs and phase models")
    y = doc.para(
        y,
        "The comparison uses the same cells and genes per panel. cHunter uses the longest-lived H1 class in three principal components. PCA uses the angle in the first two. Both and scPrisma use log-normalized counts. VeloCycle uses an empirical one-harmonic phase model, raw counts and a panel-specific count offset. Only its phase stage is compared. Fewer than 100 genes is below the upstream recommendation in several panels, including the switch and prostate.",
        9.3,
    )
    y = doc.section(y + 13, "Simulation and expression scores")
    y = doc.para(
        y,
        "Rank agreement measures the mean resultant length of phase differences after rank spacing, allowing one reversal. Twenty independent draws support 10,000 paired bootstrap resamples. The recurrent model uses complete periods between peaks of a fixed deterministic transcript. In fibroblasts we cross-fit only the readout regression, using five cell folds. Harmonic gain equals one minus the ratio of held-out squared errors with and without the harmonic. Negative values are retained.",
        9.3,
    )
    y = doc.section(y + 13, "Sampling and inference for prostate")
    count = (
        str(meta["mouse_min"])
        if meta["mouse_min"] == meta["mouse_max"]
        else f"{meta['mouse_min']} to {meta['mouse_max']}"
    )
    y = doc.para(
        y,
        f"Of {design['l1_all']:,} annotated L1 cells, {design['l1_selected']:,} came from the specified time-course libraries and {design['l1_after_qc']:,} passed the 200-gene threshold. The main panel retained {count} cells per draw. Each draw supplies 165 dependent stage triplets. Ties receive half credit. One overall reversal is allowed for each fit, including under label permutations. An independent exhaustive check covers all 1,814,400 assignments up to rotation and reversal. Linear controls are closed solely for the order score.",
        9.3,
    )
    y = doc.section(y + 13, "Limits of interpretation")
    y = doc.para(
        y,
        "Earlier and later samples come from separate collections. The label test asks whether chronology aligns with the inferred stage directions. A concentration near zero leaves a direction poorly identified. Return toward the intact profile, even together with good ordering, cannot demonstrate repeated cycling. The original paper and sample metadata differ on the pellet name, so we describe androgen add-back.",
        9.3,
    )
    y = doc.section(y + 15, "Papers, data and code")
    links = [
        ("Lederer et al.  |  VeloCycle, Nature Methods (2024)", "https://doi.org/10.1038/s41592-024-02471-8"),
        (
            "Karin, Bornfeld & Nitzan  |  scPrisma, Nature Biotechnology (2023)",
            "https://doi.org/10.1038/s41587-023-01663-5",
        ),
        ("Capolupo cycling fibroblasts  |  GSE167209, paired layers via Zenodo", "https://zenodo.org/records/12517650"),
        ("Karthaus et al.  |  Mouse prostate, Science (2020)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7313621/"),
        (
            "GSE146811  |  Raw count matrix and cell annotations",
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146811",
        ),
        ("Frozen protocol, documented additions and reproducible analysis", SOURCE),
    ]
    for text, url in links:
        y += 17
        doc.link(y, text, url)
    if y > HEIGHT - 55:
        raise ValueError("References exceed the page")


if __name__ == "__main__":
    report = Brief()
    evidence = Evidence()
    for page in (
        overview,
        simulation_page,
        cap_page,
        prostate_page,
        composition_page,
        spacing_page,
        joint_page,
        sensitivity_page,
        methods_page,
    ):
        page(report, evidence)
    report.save()
