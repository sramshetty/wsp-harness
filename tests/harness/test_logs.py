"""Operator logging: where `configure_logging` sends each level. Each test says what it pins."""

import logging

import pytest

from wsp.harness.logs import LOG_FILE, configure_logging, shorten


@pytest.fixture(autouse=True)
def clean_wsp_logger():
    yield
    logger = logging.getLogger("wsp")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.propagate, logger.level = True, logging.NOTSET


def test_the_file_gets_every_level_and_the_console_only_the_chosen_one(tmp_path, capsys):
    # Pins: harness.log always holds DEBUG and up; the console shows only from console_level.
    configure_logging(str(tmp_path), "INFO")
    log = logging.getLogger("wsp.demo")
    log.debug("detail line")
    log.info("progress line")
    log.error("failure line")
    on_console = capsys.readouterr().err
    in_file = (tmp_path / LOG_FILE).read_text()
    assert "detail line" not in on_console and "progress line" in on_console and "failure line" in on_console
    assert all(text in in_file for text in ("detail line", "progress line", "failure line"))
    assert "DEBUG" in in_file and "wsp.demo" in in_file


def test_error_level_on_the_console_hides_info_and_debug(tmp_path, capsys):
    # Pins: console_level ERROR leaves only errors on the console.
    configure_logging(str(tmp_path), "ERROR")
    log = logging.getLogger("wsp.demo")
    log.info("progress line")
    log.error("failure line")
    on_console = capsys.readouterr().err
    assert "progress line" not in on_console and "failure line" in on_console


def test_configuring_twice_does_not_duplicate_lines(tmp_path):
    # Pins: calling configure_logging again replaces its handlers instead of adding more.
    configure_logging(str(tmp_path / "a"), "INFO")
    configure_logging(str(tmp_path / "b"), "INFO")
    logging.getLogger("wsp.demo").info("once")
    assert (tmp_path / "b" / LOG_FILE).read_text().count("once") == 1
    assert "once" not in (tmp_path / "a" / LOG_FILE).read_text()


def test_shorten_makes_one_line_and_cuts_long_text():
    # Pins: log messages hold one line, with the cut length stated.
    assert shorten("a\n  b\tc") == "a b c"
    assert shorten("x" * 50, limit=10) == "x" * 10 + "... (+40 chars)"
