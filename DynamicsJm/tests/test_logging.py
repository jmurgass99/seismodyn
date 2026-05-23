"""Tests del configurador de logging."""
from __future__ import annotations
import logging
import pytest


def test_configure_logging_returns_logger():
    from dynamicsjm import configure_logging
    log = configure_logging(level=logging.WARNING)
    assert log.name == "dynamicsjm"
    assert log.level == logging.WARNING


def test_default_silent_no_handler_output(capsys):
    """Por defecto al import el logger no emite (NullHandler)."""
    import dynamicsjm
    dynamicsjm._root_logger.info("este mensaje no debe salir")
    captured = capsys.readouterr()
    assert "este mensaje no debe salir" not in captured.out


def test_configure_idempotent():
    from dynamicsjm import configure_logging
    a = configure_logging()
    b = configure_logging()
    assert a is b
