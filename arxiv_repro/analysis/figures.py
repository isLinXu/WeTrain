"""Generate vector figures for the paper with ReportLab from the study summaries."""

import json
import shutil
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

pdfmetrics.registerFont(TTFont("Body", "Vera.ttf"))
pdfmetrics.registerFont(TTFont("Heavy", "VeraBd.ttf"))
root = Path.cwd()
navy = "#112d47"
teal = "#006c67"
red = "#ac4938"
grey = "#486178"
rule = "#c3d1dc"


def start(i, h):
    global c, H
    H = h
    # Extra headroom for the panel titles in the two-column seed chart.
    side, top, bottom = (14, 18, 8) if i == 5 else (6, 8, 4)
    c = Canvas(
        str(root / f"fig{i}.pdf"), pagesize=(620 + 2 * side, h + top + bottom), invariant=1, initialFontName="Body"
    )
    c.translate(side, bottom)
    c.setTitle(f"WeTrain study chart {i}")


def line(x, y, X, Y, col=rule, w=0.8):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.line(x, H - y, X, H - Y)


def label(x, y, s, size=11, col=navy, b=False, align=0):
    c.setFillColor(HexColor(col))
    c.setFont("Heavy" if b else "Body", size * 0.9)
    [c.drawString, c.drawCentredString, c.drawRightString][align](x, H - y, s)


def dot(x, y, col, r=3):
    c.setFillColor(HexColor(col))
    c.circle(x, H - y, r, stroke=0, fill=1)


def rect(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


# Number outputs by caption order. TeX keeps the original artwork directory IDs.
artwork = Path(__file__).resolve().parents[1] / "paper" / "figures"
for number, source_id in ((1, 1), (3, 5), (4, 3)):
    shutil.copyfile(artwork / f"fig{source_id}" / "1/picture.pdf", root / f"fig{number}.pdf")

d = json.loads((root / "schedulers.json").read_text())
start(2, 230)
label(2, 14, "A   Clean DDPM runs", 14, navy, True)
label(317, 14, "B   False positives on clean steps", 14, navy, True)
label(2, 31, "MSE difference from cosine by paired seed", 11, grey)
label(317, 31, "Loss-ratio threshold increases from left to right", 11, grey)
line(302, 0, 302, 227)
raw = d["ddpm_10seed"]["raw_mse"]
diff = [x - y for x, y in zip(raw["wetrain"], raw["cosine"], strict=True)]
for t in [0, 0.04, 0.08, 0.12, 0.16]:
    y = 171 - 770 * t
    line(32, y, 286, y, grey if not t else rule)
    label(27, y + 3, f"{t:.2f}", 10, grey, False, 2)
for i, v in enumerate(diff):
    x = 46 + i * 25
    line(x, 171, x, 171 - 770 * v, red if v > 0 else teal, 2)
    dot(x, 171 - 770 * v, red if v > 0 else teal, 3.3)
    label(x, 193, str(i + 1), 10, grey, False, 1)
label(155, 214, "Positive values favor cosine", 11, red, True, 1)
s = d["fpr_tpr_sweep"]
xs = ["2.0", "2.8", "3.5", "4.5", "6.0"]
for j, k in enumerate(xs):
    label(418 + 44 * j, 57, k, 11, navy, True, 1)
for i, (name, key) in enumerate(
    [("Ray Train", "ray_train"), ("veRL", "verl"), ("AReaL", "areal"), ("OpenRLHF", "openrlhf"), ("TRL", "trl")]
):
    y = 78 + i * 24
    label(317, y, name, 11, navy, True)
    for j, k in enumerate(xs):
        v = s[key][k]["clean_fpr_pct"]
        assert set(s[key][k]["tpr_pct"].values()) == {100.0}
        rect(397 + 44 * j, y - 14, 42, 20, "#f8dfd8" if v >= 5 else "#e2f3f0" if v <= 1.15 else "#eef2f5")
        label(418 + 44 * j, y, f"{v:.2f}", 10, navy, False, 1)
label(464, 213, "False-positive rate (%) across five proxy tasks", 11, teal, True, 1)
c.save()

s = json.loads((root / "paired.json").read_text())
start(5, 254)
label(2, 15, "A   Accuracy by seed", 14, navy, True)
label(2, 32, "4B, eight steps (%)", 11, grey)
label(258, 15, "B   Curriculum minus GRPO", 14, navy, True)
label(258, 32, "Paired differences and 95% bootstrap intervals (pp)", 11, grey)
line(246, 0, 246, 248)
for y in [60, 65, 70, 75, 80]:
    Y = 206 - (y - 60) * 7.7
    label(22, Y + 3, str(y), 10, grey, False, 2)
    line(29, Y, 232, Y)
for i, name in enumerate(["GRPO", "Curr."]):
    label(80 + 110 * i, 225, name, 11, navy, True, 1)
for i, col in enumerate([teal, red, navy]):
    x, y = [206 - (s["4B"]["summary"][k]["seeds"][i] - 60) * 7.7 for k in ["grpo", "wetrain_no_surprisal"]]
    line(80, x, 190, y, col, 1.6)
    dot(80, x, col)
    dot(190, y, col)
    label(71, x + 3, str(i + 42), 10, col, True, 2)
label(130, 248, "Lines pair training seeds 42-44", 10, grey, False, 1)


def pos(x):
    return 478 + x * 7.8


for k in [-10, -5, 0, 5, 10]:
    line(pos(k), 49, pos(k), 205, grey if not k else rule, 1.1 if not k else 0.5)
    label(pos(k), 221, str(k), 10, grey, False, 1)
for i, (name, key) in enumerate(
    [
        ("4B, 8 steps (3)", "4B"),
        ("4B, 24 steps (1)", "long"),
        ("Dense 27B (1)", "27B"),
        ("MoE 35B, high LR (1)", "35B-high"),
        ("MoE 35B, low LR (3)", "35B"),
    ]
):
    r = s[key]["contrasts"]["wetrain_no_surprisal-grpo"]
    y = 62 + 32 * i
    label(258, y + 3, name, 11, navy, i == 0)
    a, b = [pos(t) for t in r["ci"]]
    col = teal if i == 0 else grey
    line(a, y, b, y, col, 1.8)
    for x in (a, b):
        line(x, y - 4, x, y + 4, col, 1.5)
    dot(pos(r["pp"]), y, col, 4)
    label(616, y + 4, f"{r['pp']:+.2f}", 11, col, True, 2)
label(435, 248, "Parentheses give seed counts. Positive values favor curriculum.", 10, grey, False, 1)
c.save()
