import pytest
pytest.importorskip("reportlab")

from slcascore.interface.reporting import ...

from pathlib import Path
from slcascore.interface.reporting import (
    TemplateRenderer,
    html_to_pdf,
    build_exec_summary,
    embed_plot_json,
)


def test_template_renderer_html(tmp_path):
    # minimal template
    d = tmp_path
    (d / "t.html.j2").write_text("<p>{{ x }}</p>", encoding="utf8")

    r = TemplateRenderer(d)
    out = r.render_html("t.html.j2", {"x": "hello"})

    assert "<p>hello</p>" in out


def test_template_renderer_markdown(tmp_path):
    d = tmp_path
    (d / "t.md.j2").write_text("value: {{ x }}", encoding="utf8")

    r = TemplateRenderer(d)
    out = r.render_markdown("t.md.j2", {"x": "yes"})

    assert "yes" in out

def test_pdf_generation(tmp_path):
    html = "<p>pdf test</p>"
    out = tmp_path / "out.pdf"
    html_to_pdf(html, out)

    assert out.exists()
    assert out.stat().st_size > 0


def test_exec_summary(tmp_path):
    d = tmp_path
    (d / "exec_summary.md.j2").write_text("{{ x }}", encoding="utf8")

    md = build_exec_summary(d, {"x": "hello"})
    assert md.strip() == "hello"


def test_plot_embed():
    d = {"a": 1, "b": [1, 2, 3]}
    s = embed_plot_json(d)
    assert '"a": 1' in s
    assert '"b": [1, 2, 3]' in s

