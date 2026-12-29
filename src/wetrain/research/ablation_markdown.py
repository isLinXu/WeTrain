"""Render paired evidence and the status of each conditional prediction."""

from __future__ import annotations

import json
from typing import Any


def render_ablation_markdown(report: dict[str, Any]) -> str:
    """Render a Chinese Markdown research report from AblationStudy.run or analyze."""
    plan, findings = report["plan"], report["findings"]
    names = {
        "benefit": "有实际收益",
        "harm": "有实际退步",
        "negligible": "差异在容差内",
        "uncertain": "证据不确定",
        "incomplete": "配对不完整",
    }
    verdicts = {"consistent": "与预测一致", "counterexample": "出现反例", "unresolved": "证据不足"}

    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    def number(value: float | None) -> str:
        return "—" if value is None else f"{value:.4g}"

    def level(value: Any) -> str:
        return cell(json.dumps(value, ensure_ascii=False, sort_keys=True))

    q = plan["question"]
    lines = [
        "# " + q["text"],
        "",
        f"主指标为 {cell(q['primary_metric'])}，用于比较的字段为 {cell(q['selection_metric'])}。"
        f"配对差已按优化方向校正，正数表示改善。实际效应门槛为 {number(plan['minimum_effect'])} 个指标单位。",
        "",
        "## 逐条件结果",
        "",
        "| 条件 | 单项改动 | 平均配对差 | 95% 区间 | 改善 / 持平 / 退步种子 | 完整配对 | 判断 |",
        "| --- | --- | ---: | --- | --- | ---: | --- |",
    ]
    by_change: dict[tuple[str, str], dict[str, list[str]]] = {}
    for f in findings.values():
        factor = f["factor"]
        change = (factor, level(f["value"]))
        groups = by_change.setdefault(change, {})
        groups.setdefault(f["outcome"], []).append(cell(f["condition"]))
        iv = f["interval"]
        bounds = "—" if iv is None else f"[{number(iv[0])}, {number(iv[1])}]"
        lines.append(
            f"| {cell(f['condition'])} | {cell(factor)} {level(plan['baseline'][factor])} → {change[1]} | "
            f"{number(f['mean_gain'])} | {bounds} | {f['wins']} / {f['ties']} / {f['losses']} | "
            f"{len(f['pairs'])}/{len(plan['seeds'])} | {names[f['outcome']]} |"
        )
    lines.extend(["", "## 从这些条件归纳出的结果", ""])
    for (factor, value), groups in by_change.items():
        statements = [f"{names[key]}的条件为 {'、'.join(labels)}" for key, labels in groups.items()]
        lines.append(f"- {cell(factor)} 取 {value} 时，" + "，".join(statements) + "。")
    exclusions = [(f["condition"], x) for f in findings.values() for x in f["exclusions"]]
    if exclusions:
        lines.extend(["", "## 未完成的配对", ""])
        for condition, x in exclusions:
            lines.append(f"- {cell(condition)}，种子 {x['seed']}，运行 {cell(x['run'])}，原因 {cell(x['reason'])}。")
    if plan["predictions"]:
        lines.extend(["", "## 从前提推导的预测及检验", ""])
    for rule in plan["predictions"]:
        result = report["deductions"][rule["id"]]
        checks = "、".join(
            f"{cell(findings[cid]['condition'])}（{verdicts[v]}）" for cid, v in result["evidence"].items()
        )
        lines.append(
            f"- **{cell(rule['id'])} · {verdicts[result['outcome']]}**。{rule['premise']} "
            f"预期效应为{names[rule['expect']]}。{checks}。"
        )
    lines.extend(
        [
            "",
            "区间按配对种子重采样 2,000 次，给出固定数据与条件下的描述性区间，未校正多重比较。"
            "缺失配对只展示已有数据的均值。预测与观测一致时，机制仍可能有其他解释。",
            "",
        ]
    )
    return "\n".join(lines)
