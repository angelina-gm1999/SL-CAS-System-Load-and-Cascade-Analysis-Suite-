from __future__ import annotations
from typing import Dict, Any
from pathlib import Path
from .renderer import TemplateRenderer


def build_exec_summary(template_dir: str | Path,
                       context: Dict[str, Any]) -> str:
    renderer = TemplateRenderer(template_dir)
    md_text = renderer.render_markdown("exec_summary.md.j2", context)
    return md_text
