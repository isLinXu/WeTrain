"""Run the six offline demos and rebuild the README SVGs. Requires Python 3.10+."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from html import escape
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
INK, GREY, GRID = "#132a45", "#475569", "#cfdae6"
GREEN, RED, PURPLE = "#007368", "#b03830", "#7054b3"
Data = dict[str, Any]


def run(name: str) -> Data:
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "wetrain", "demo", name, "--json"],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        text=True,
        stdout=subprocess.PIPE,
        timeout=30,
        check=True,
    )
    return dict(json.loads(proc.stdout))


class Chart:
    def __init__(self, zh: bool) -> None:
        self.zh = zh
        self.items: list[str] = []

    def tr(self, en: str, cn: str) -> str:
        return cn if self.zh else en

    def text(
        self,
        x: float,
        y: float,
        label: str,
        color: str = GREY,
        anchor: str = "start",
        size: int = 18,
        bold: bool = False,
    ) -> None:
        self.items.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(label)}</text>'
        )

    def line(self, x: float, y: float, end: float, bottom: float, color: str = GRID, width: float = 1) -> None:
        self.items.append(f'<path d="M{x:g} {y:g} L{end:g} {bottom:g}" stroke="{color}" stroke-width="{width:g}"/>')

    def rect(self, x: float, y: float, width: float, height: float, color: str) -> None:
        self.items.append(f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" rx="5" fill="{color}"/>')

    def dot(self, x: float, y: float, color: str, radius: int = 5) -> None:
        self.items.append(f'<circle cx="{x:g}" cy="{y:g}" r="{radius}" fill="{color}"/>')

    def svg(self, title: str, summary: str, height: int) -> str:
        self.text(28, 36, title, INK, size=22, bold=True)
        self.text(932, 36, summary, GREEN, "end", 20, True)
        return "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}">',
                f"<title>{escape(title)} — {escape(summary)}</title>",
                f'<rect width="960" height="{height}" rx="12" fill="#f7f9fc"/>',
                '<g font-family="Arial, Microsoft YaHei, PingFang SC, sans-serif">',
                *self.items,
                "</g></svg>",
                "",
            ]
        )

    def cells(self, y: int, name: str, flags: list[bool]) -> None:
        self.text(28, y + 6, name, INK)
        for i, commit in enumerate(flags):
            x = 240 + 100 * i
            self.rect(x - 46, y - 18, 92, 36, "#d9efea" if commit else "#fbe2dc")
            self.text(
                x,
                y + 6,
                self.tr("Apply", "更新") if commit else self.tr("Skip", "跳过"),
                GREEN if commit else RED,
                "middle",
                17,
                True,
            )

    def distributed(self, d: Data) -> str:
        t = self.tr
        rows = d["trace"]
        for i, r in enumerate(rows):
            split = len(set(r["independent"])) > 1
            self.text(
                240 + 100 * i,
                76,
                t("Step ", "第 ") + str(r["step"]) + t("", " 步"),
                RED if split else GREY,
                "middle",
                17,
                split,
            )
        self.text(875, 76, t("Weight gap", "权重差"), anchor="middle")
        for j, (key, label) in enumerate(
            [("independent", t("Local", "独立决策")), ("shared", t("Shared", "共同决策"))]
        ):
            y = 108 + j * 104
            for rank in (0, 1):
                self.cells(y + 42 * rank, f"{label}  /  R{rank}", [r[key][rank] for r in rows])
            self.text(875, y + 27, f"{d[key]['gap']:.6f}", RED if d[key]["gap"] else GREEN, "middle", 20, True)
        self.line(28, 181, 932, 181)
        a, b = d["independent"]["split_steps"], d["shared"]["split_steps"]
        return self.svg(
            t("Two simulated ranks", "两个模拟进程"), t("Split decisions", "决策分歧次数") + f"   {a} → {b}", 296
        )

    def recovery(self, d: Data) -> str:
        t = self.tr
        total = d["restart_updates"]
        saved = total - d["resume_updates"]
        scale = 458 / total
        self.text(28, 76, t("Resume strategy", "恢复方式"))
        self.text(235, 76, t("Updates after restart", "重启后需执行的更新"))
        self.text(804, 76, t("Final weight", "最终权重"))
        for i, (key, name, count) in enumerate(
            [
                ("reference", t("From scratch", "从头重跑"), total),
                ("unchecked", t("Trust latest", "直接加载最新文件"), total - d["rejected_steps"][0]),
                ("verified", t("Verified fallback", "校验后回退"), d["resume_updates"]),
            ]
        ):
            y = 110 + i * 54
            color = GREY if i == 0 else GREEN if d[key + "_exact"] else RED
            self.text(28, y + 6, name, INK)
            self.rect(235, y - 13, 458, 26, "#e4eaf2")
            self.rect(235, y - 13, count * scale, 26, color)
            self.text(709, y + 6, str(count), color, bold=True)
            self.text(804, y + 6, f"{d[key + '_weight']:.6f}", color, bold=True)
        bad, good = d["rejected_steps"][0], d["restored_step"]
        self.text(
            28,
            269,
            t(
                f"Step {bad} failed verification. Step {good} restored the full AdamW state.",
                f"第 {bad} 步文件未通过校验。退回第 {good} 步后，最终权重、动量和计数器与从头重跑一致。",
            ),
        )
        return self.svg(
            t("Checkpoint recovery", "检查点恢复"),
            t(f"{saved} fewer updates than restarting", f"比从头重跑少做 {saved} 次更新"),
            292,
        )

    def adaptive(self, d: Data) -> str:
        t = self.tr
        rows = d["trace"]["adaptive"]
        change = next(r for r in rows if r["lr"] != rows[0]["lr"])

        def x(step: int) -> float:
            return 89 + (step - 1) * 552 / (len(rows) - 1)

        def y(loss: float) -> float:
            return 71 + (3 - math.log10(loss)) * 12

        for power in (3, 0, -4, -8, -12):
            pos = y(10.0**power)
            self.text(75, pos + 5, f"1e{power}", anchor="end", size=16)
            self.line(89, pos, 641, pos)
        for r in rows:
            self.text(x(r["step"]), 302, str(r["step"]), anchor="middle", size=16)
        self.line(x(change["step"]), 57, x(change["step"]), 278, "#899aaa")
        self.text(665, 302, t("Training step", "训练步数"))
        for key, label, color in [
            ("fixed", t("Fixed", "固定"), RED),
            ("adaptive", t("Adaptive", "自适应"), GREEN),
            ("tuned", t("Tuned", "调优固定值"), PURPLE),
        ]:
            series = d["trace"][key]
            points = " ".join(f"{x(r['step']):.2f},{y(r['loss']):.2f}" for r in series)
            self.items.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
            for r in series:
                self.dot(x(r["step"]), y(r["loss"]), color, 4)
            last = series[-1]
            label_y = {"fixed": 80, "adaptive": 218, "tuned": 263}[key]
            self.line(647, y(last["loss"]), 668, label_y - 6, color)
            self.text(680, label_y, f"{label} ({last['lr']:g})   {last['loss']:.5g}", color, size=17, bold=True)
        step = change["step"]
        return self.svg(
            t("Loss on a log scale", "训练损失（对数刻度）"),
            t(f"Step {step}", f"第 {step} 步") + f"   LR {rows[0]['lr']:g} → {change['lr']:g}",
            327,
        )

    def agent(self, d: Data) -> str:
        t = self.tr
        low, high = d["bounds"]

        def x(rate: float) -> float:
            return 275 + 164 * math.log10(rate / low)

        self.rect(x(low), 63, x(high) - x(low), 197, "#d9efea")
        self.text((x(low) + x(high)) / 2, 84, t("Allowed", "允许范围"), GREEN, "middle", 16, True)
        self.text(578, 80, t("Proposed", "提议值"))
        self.text(707, 80, t("Applied", "采用值"))
        self.text(832, 80, t("Decision", "审核结果"))
        for i, r in enumerate(d["trace"]):
            y = 109 + i * 43
            start, end = x(r["pass_through"]), x(r["governed"])
            color = GREEN if r["approved"] else RED
            self.text(28, y + 6, f"#{r['step']}", INK)
            self.line(87, y, 540, y)
            self.line(start, y, end, y, color, 2)
            self.dot(start, y, color, 7)
            self.dot(end, y, GREEN, 7)
            self.text(578, y + 6, f"{r['pass_through']:.0e}", color)
            self.text(707, y + 6, f"{r['governed']:.0e}", GREEN)
            self.text(832, y + 6, t("Approve", "批准") if r["approved"] else t("Hold", "保留原值"), color, bold=True)
        for rate in [low, high]:
            self.text(x(rate), 284, f"{rate:.0e}", anchor="middle", size=16)
        self.text(28, 284, t("LR (log)", "学习率（对数）"), size=16)
        v = d["violations"]
        return self.svg(
            t("Scripted MCP proposals", "脚本提交的 MCP 提案"),
            t("Out of range", "越界次数") + f"   {v['pass_through']} → {v['governed']}",
            307,
        )

    def replay(self, d: Data) -> str:
        t = self.tr
        rows = d["trace"]
        self.text(28, 76, t("Step", "步数"))
        self.text(28, 116, t("Recorded KL", "记录的 KL 值"))
        for i, r in enumerate(rows):
            self.text(240 + 100 * i, 76, str(r["step"]), anchor="middle")
            self.text(240 + 100 * i, 116, f"{r['kl']:g}", INK, "middle", 19, True)
        self.text(870, 76, t("First veto", "首次否决"), anchor="middle")
        for j, (key, name) in enumerate([("original", t("Original", "原策略")), ("candidate", t("Replay", "回放"))]):
            y = 154 + j * 48
            self.cells(y, f"{name}   KL ≤ {d[key + '_limit']:g}", [r[key] for r in rows])
            self.text(870, y + 7, str(d[key + "_first"]), INK, "middle", 22, True)
        lead = d["original_first"] - d["candidate_first"]
        return self.svg(
            t("Same log, different KL limits", "同一份日志，不同 KL 上限"),
            t(f"First veto {lead} steps earlier", f"首次否决提前 {lead} 步"),
            246,
        )


def compact(name: str, data: Data, zh: bool) -> str:
    """Keep both outcomes legible at a 288 px content width."""

    def t(en: str, cn: str) -> str:
        return cn if zh else en

    if name == "safety":
        title = t("Validation MSE", "验证均方误差")
        labels = [t("Unguarded", "直接更新"), t("Restore weights", "仅恢复权重"), t("Veto before step", "更新前否决")]
        values = [f"{r['mse']:.6f}" for r in data["runs"]]
    elif name == "distributed":
        title = t("Final weight gap", "最终权重差")
        labels = [t("Independent", "独立判断"), t("Shared veto", "共同否决")]
        values = [f"{data[k]['gap']:.6f}" for k in ("independent", "shared")]
    elif name == "recovery":
        title = t("Updates after failure", "故障后需执行的更新次数")
        labels = [t("Full restart", "从头训练"), t("Verified resume", "校验后恢复")]
        values = [str(data[k + "_updates"]) for k in ("restart", "resume")]
    elif name == "adaptive-lr":
        title = t("Final loss", "最终损失")
        labels = [
            t("High fixed LR", "偏高的固定学习率"),
            t("Adaptive LR", "自适应学习率"),
            t("Tuned fixed LR", "调优的固定学习率"),
        ]
        loss = data["final_loss"]
        values = [f"{loss['fixed']:.2f}", f"{loss['adaptive']:.2e}", f"{loss['tuned']:.2e}"]
    elif name == "agent":
        title = t("Out-of-bounds writes", "超出学习率范围的写入次数")
        labels = [t("Pass through", "直接执行"), t("Policy enforced", "策略审核")]
        values = [str(data["violations"][k]) for k in ("pass_through", "governed")]
    elif name == "replay":
        title = t("First veto step", "首次否决的步数")
        labels = [f"KL ≤ {data[k + '_limit']:g}" for k in ("original", "candidate")]
        values = [str(data[k + "_first"]) for k in ("original", "candidate")]
    else:
        raise ValueError(name)
    height = 56 + 46 * len(labels)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 {height}" font-family="system-ui,sans-serif">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" rx="12" fill="#102239"/>',
        f'<text x="18" y="30" fill="#bbd3eb" font-size="17" font-weight="600">{escape(title)}</text>',
    ]
    for i, (label, value) in enumerate(zip(labels, values, strict=True)):
        y = 44 + i * 46
        color = "#67ebcf" if i == (2 if name == "safety" else 1) else "#f2f7ff"
        parts.extend(
            [
                f'<path d="M18 {y}h324" stroke="#304661"/>',
                f'<text x="18" y="{y + 30}" font-size="18" fill="{color}">{escape(label)}</text>',
                f'<text x="342" y="{y + 30}" text-anchor="end" font-size="22" font-weight="700" fill="{color}">{escape(value)}</text>',
            ]
        )
    return "\n".join([*parts, "</svg>", ""])


def charts() -> dict[str, str]:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from render_safety_demo import render, themed

        results = {"training-safety.svg": render(), "training-safety.zh-CN.svg": render(True)}
    finally:
        del sys.path[:2]
    safety = run("safety")
    for lang in ("", ".zh-CN"):
        results[f"safety.mobile{lang}.svg"] = compact("safety", safety, bool(lang))
    for name, fn in [
        ("distributed", Chart.distributed),
        ("recovery", Chart.recovery),
        ("adaptive-lr", Chart.adaptive),
        ("agent", Chart.agent),
        ("replay", Chart.replay),
    ]:
        data = run(name)
        for lang in ("", ".zh-CN"):
            results[f"{name}{lang}.svg"] = themed(fn(Chart(bool(lang)), data))
            results[f"{name}.mobile{lang}.svg"] = compact(name, data, bool(lang))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any checked-in chart differs.")
    args = parser.parse_args()
    for name, svg in charts().items():
        path = ASSETS / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != svg:
                raise SystemExit(f"Chart out of date: {name}")
        else:
            ASSETS.mkdir(exist_ok=True, parents=True)
            path.write_text(svg, encoding="utf-8")
        print(name)
