"""Central logging configuration helper.

Usage:
    from utils.logging_config import get_logger, configure_logging
    configure_logging(level='INFO')  # optional
    logger = get_logger(__name__)
"""
from __future__ import annotations
import logging
from typing import Optional

_DEFAULT_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def configure_logging(level: Optional[str] = None):
    """Configure root logger. level can be a string like 'DEBUG', 'INFO'."""
    lvl = logging.INFO if level is None else getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=lvl, format=_DEFAULT_LOG_FORMAT)


def get_logger(name: str):
    return logging.getLogger(name)
