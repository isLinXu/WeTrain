"""Verify the GitHub demo gallery against fresh, offline CLI results."""

from pathlib import Path
from xml.etree import ElementTree

from scripts.render_demo_charts import charts

ROOT = Path(__file__).resolve().parents[2]


def test_bilingual_demo_gallery() -> None:
    rendered = charts()
    for lang in ("", ".zh-CN"):
        readme = (ROOT / f"README{lang}.md").read_text(encoding="utf-8")
        for demo in ("safety", "distributed", "recovery", "adaptive-lr", "agent", "replay"):
            mobile = f"{demo}.mobile{lang}.svg"
            section = readme.split(f"### {demo}\n", 1)[1].split("\n##", 1)[0]
            chart = "training-safety" if demo == "safety" else demo
            full = f"{chart}{lang}.svg"
            assert "prefers-color-scheme: dark" in rendered[full]
            assert (
                section.index(f'(max-width: 740px)" srcset="docs/assets/{mobile}"')
                < section.index(f'(prefers-reduced-motion: reduce)" srcset="docs/assets/{full}"')
                < section.index(f'src="docs/assets/terminal/{demo}.gif"')
            )
            assert f"<summary>{demo} " in section
            assert f"](docs/assets/terminal/{demo}.gif)" in section
            assert (ROOT / "docs/assets" / mobile).read_text(encoding="utf-8") == rendered[mobile]
            assert ElementTree.fromstring(rendered[mobile]).get("viewBox", "").startswith("0 0 360 ")
        for demo in ("distributed", "recovery", "adaptive-lr", "agent", "replay"):
            name = f"{demo}{lang}.svg"
            relative = f"docs/assets/{name}"
            section = readme.split(f"### {demo}\n", 1)[1].split("\n##", 1)[0]
            assert f"]({relative})" in section
            assert f"](#{demo})" in readme
            svg = rendered[name]
            assert (ROOT / relative).read_text(encoding="utf-8") == svg
            xml = ElementTree.fromstring(svg)
            assert xml.findtext("{http://www.w3.org/2000/svg}title")
            assert "href=" not in svg and "<script" not in svg


def test_overview_matches_cpu_demos() -> None:
    from scripts.render_overview import render, run

    data = {name: run(name) for name in ("safety", "distributed", "recovery", "agent")}
    for lang in ("", ".zh-CN"):
        readme = (ROOT / f"README{lang}.md").read_text(encoding="utf-8")
        assert "docs/assets/architecture.png" in readme
        for variant in ("", ".mobile"):
            path = f"docs/assets/impact{variant}{lang}.svg"
            assert path in readme
            assert (ROOT / path).read_text(encoding="utf-8") == render(data, bool(lang), bool(variant))
