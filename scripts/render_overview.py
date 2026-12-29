"""Generate the README and Pages overview from the public CPU demos."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name):
    raw = subprocess.check_output([sys.executable, "-m", "wetrain", "demo", name, "--json"], cwd=ROOT / "src")
    return json.loads(raw)


def render(data, zh, mobile):
    def tr(en, cn):
        return cn if zh else en

    w, h = (540, 754) if mobile else (1060, 448)
    mint, coral, white, muted = "#5af0c1", "#ff967e", "#f3f9ff", "#b3c8d8"
    title = tr("What happens after one bad label?", "一个错误标签，会怎样影响训练？")
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
        f'<title>{title}</title><rect width="100%" height="100%" rx="20" fill="#0b1c30"/>',
        '<style>text{font-family:Arial,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}</style>',
    ]

    def text(x, y, label, size=17, fill=muted, weight=500, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{label}</text>'
        )

    def line(x, y, end, bottom, color="#29415a", dash="none"):
        svg.append(f'<path d="M{x} {y}L{end} {bottom}" stroke="{color}" stroke-dasharray="{dash}"/>')

    safety = data["safety"]
    base, _, gate = safety["runs"]
    text(28, 36, tr("CPU DEMO    /    ADAMW", "CPU 模拟实验    /    ADAMW"), 16, mint, 700)
    text(28, 77, title, 26 if mobile else 31, white, 700)
    end = 502 if mobile else 650

    def x(i):
        return 55 + (end - 55) * i / safety["steps"]

    def y(v):
        return 306 - v * 81

    text(28, 115, tr("Model weight", "模型权重"), 17)
    for level in (0, 1, 2):
        text(34, y(level) + 6, level, 16, muted, 500, "end")
        line(55, y(level), end, y(level), "#66849c" if level == 2 else "#29415a", "5 5" if level == 2 else "none")
    text(end, 129, tr("Target = 2", "目标值 = 2"), 16, muted, 500, "end")
    bad = safety["fault_step"]
    line(x(bad), 137, x(bad), 307, coral, "4 5")
    text(x(bad), 127, tr("Bad label", "错误标签"), 17, coral, 700, "middle")
    for i in (0, bad, 16, 24):
        text(x(i), 332, i, 17, coral if i == bad else muted, 600, "middle")
    text(end - 35, 332, tr("Step", "步数"), 15, muted, 500, "end")
    for row, color, label, offset in [
        (base, coral, tr("No gate", "未启用保护"), -13),
        (gate, mint, "WeTrain", 46),
    ]:
        pts = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(row["weights"]))
        svg.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="4" stroke-linejoin="round" fill="none"/>')
        cy = y(row["weights"][-1])
        svg.append(f'<circle cx="{end}" cy="{cy}" r="6" fill="{color}"/>')
        text(end - 8, cy + offset, label, 18, color, 700, "end")
    if mobile:
        svg.append('<g transform="translate(-669 238)">')
    svg.append(
        f'<rect x="695" y="{"118" if mobile else "30"}" width="{488 if mobile else 335}" height="{178 if mobile else 302}" rx="14" fill="#142e47"/>'
    )
    text(716, 149 if mobile else 68, tr("Final validation MSE ↓", "最终验证均方误差 ↓"), 19, white, 700)
    for i, (row, color, name) in enumerate([(base, coral, tr("No gate", "未启用保护")), (gate, mint, "WeTrain")]):
        cy = 205 + i * 60 if mobile else 110 + i * 110
        text(716, cy, name, 18, color, 600)
        text(
            1156 if mobile else 716,
            cy if mobile else cy + 49,
            f"{row['mse']:.6f}",
            34 if mobile else 42,
            color,
            700,
            "end" if mobile else "start",
        )
    if mobile:
        svg.append("</g>")
    dist, rec, agent = data["distributed"], data["recovery"], data["agent"]["violations"]
    stats = [
        (
            tr("Replica disagreement", "各进程决策不一致的步数"),
            dist["independent"]["split_steps"],
            dist["shared"]["split_steps"],
        ),
        (tr("Updates to recover", "恢复所需更新次数"), rec["restart_updates"], rec["resume_updates"]),
        (tr("Out-of-policy writes", "越界写入次数"), agent["pass_through"], agent["governed"]),
    ]
    line(28, 554 if mobile else 355, w - 28, 554 if mobile else 355)
    for i, (name, a, b) in enumerate(stats):
        left = 30 if mobile else 32 + i * 347
        cy = 597 + i * 59 if mobile else 388
        text(left, cy, name, 19 if mobile else 17)
        text(
            507 if mobile else left,
            cy if mobile else cy + 37,
            f"{a}  →  {b}",
            26,
            mint,
            700,
            "end" if mobile else "start",
        )
    return "\n".join(svg + ["</svg>"]) + "\n"


if __name__ == "__main__":
    data = {name: run(name) for name in ("safety", "distributed", "recovery", "agent")}
    for zh in (False, True):
        for mobile in (False, True):
            name = "impact" + (".mobile" if mobile else "") + (".zh-CN" if zh else "") + ".svg"
            (ROOT / "docs/assets" / name).write_text(render(data, zh, mobile), encoding="utf-8")
