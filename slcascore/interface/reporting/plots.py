from __future__ import annotations
import json
from typing import Dict, Any


def embed_plot_json(data: Dict[str, Any]) -> str:
    """
    Convert adapter output into JSON string for embedding into HTML.
    """
    return json.dumps(data)
