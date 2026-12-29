"""Regenerate the README chart with PYTHONPATH=src python scripts/render_safety_demo.py."""

from pathlib import Path

from wetrain.cli.safety_demo import FAULT_STEP, MODES, STEPS, _run


def themed(svg: str) -> str:
    """Preserve the light palette as a fallback for viewers without media queries."""
    palette = {
        "#f7f9fc": "#161f2e",
        "#132a45": "#f0f6fc",
        "#475569": "#cad5e2",
        "#007368": "#5fe4cb",
        "#b03830": "#ffa59b",
        "#7054b3": "#cbb3ff",
        "#d9efea": "#123d39",
        "#fbe2dc": "#49262c",
        "#e4eaf2": "#2c394d",
        "#a84817": "#ffb87b",
        "#708299": "#9dacc1",
        "#899aaa": "#9dacc1",
        "#d9e0eb": "#36465c",
        "#cfdae6": "#36465c",
    }
    rules = [
        f'[{attr}="{light}"]{{{attr}:{dark}}}'
        for light, dark in palette.items()
        for attr in ("fill", "stroke")
        if f'{attr}="{light}"' in svg
    ]
    style = "\n".join(["<style>@media (prefers-color-scheme: dark) {", *rules, "}</style>"])
    return svg.replace("</title>", "</title>\n" + style, 1)


def render(zh: bool = False) -> str:
    def t(en: str, cn: str) -> str:
        return cn if zh else en

    def x(step: int) -> float:
        return 64 + step * 624 / STEPS

    def y(weight: float) -> float:
        return 305 - weight * 118

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 366" width="960" height="366">',
        f"<title>{t('AdamW weight after a corrupted label at step 8', '第 8 步出现错误标签后的 AdamW 权重变化')}</title>",
        '<rect width="960" height="366" rx="12" fill="#f7f9fc"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#475569">',
        f'<text x="28" y="34" fill="#132a45" font-size="20" font-weight="bold">{t("Model weight", "模型权重")}</text>',
    ]
    for value in (0, 0.5, 1, 1.5, 2):
        color = "#708299" if value == 2 else "#d9e0eb"
        svg.extend(
            [
                f'<path d="M64 {y(value)} H688" stroke="{color}" stroke-dasharray="5 4"/>',
                f'<text x="48" y="{y(value) + 5}" text-anchor="end">{value}</text>',
            ]
        )
    for step in range(0, STEPS + 1, 4):
        svg.append(f'<text x="{x(step)}" y="334" text-anchor="middle">{step}</text>')
    svg.extend(
        [
            f'<text x="715" y="334">{t("Training step", "训练步数")}</text>',
            f'<text x="715" y="73">{t("Target = 2", "目标值 = 2")}</text>',
            f'<path d="M{x(FAULT_STEP)} 48 V305" stroke="#a84817" stroke-dasharray="4 4"/>',
            f'<text x="{x(FAULT_STEP)}" y="34" text-anchor="middle" fill="#a84817">{t("Bad label", "错误标签")}</text>',
        ]
    )
    styles = [
        (t("No protection", "直接更新"), "#b03830", 285),
        (t("Weights only", "仅恢复权重"), "#7054b3", 216),
        (t("WeTrain veto", "更新前否决"), "#007368", 110),
    ]
    for mode, (name, color, label_y) in zip(MODES, styles, strict=True):
        run = _run(mode, clean=False, limit=6.0)
        points = " ".join(f"{x(i):.1f},{y(w):.2f}" for i, w in enumerate(run["weights"]))
        end = y(run["weight"])
        svg.extend(
            [
                f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="3.5"/>',
                f'<circle cx="688" cy="{end}" r="3" fill="{color}"/>',
                f'<path d="M693 {end} L711 {label_y - 5}" stroke="{color}" fill="none"/>',
                f'<text x="719" y="{label_y}" fill="{color}" font-weight="bold">{name}  {run["weight"]:.4f}</text>',
            ]
        )
    return themed("\n".join([*svg, "</g></svg>", ""]))


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs/assets/training-safety.svg"
    path.parent.mkdir(exist_ok=True)
    path.write_text(render(), encoding="utf-8")
    path.with_name("training-safety.zh-CN.svg").write_text(render(True), encoding="utf-8")
