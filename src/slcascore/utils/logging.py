from __future__ import annotations

import logging
from typing import Optional

_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

_CONFIGURED = False


def _configure_root_logger(level: int = logging.INFO) -> None:
    """
    Configure root logger once for the whole process.

    - StreamHandler to stderr
    - Simple, readable format
    - Idempotent: safe to call many times
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    root = logging.getLogger()

    # Avoid duplicate handlers if something else configured logging
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(handler)

    root.setLevel(level)
    _CONFIGURED = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger with standard SL-CAS formatting.

    Usage:
        from slcascore.utils.logging import get_logger
        logger = get_logger(__name__)
        logger.info("whatever")
    """
    _configure_root_logger()
    return logging.getLogger(name)
