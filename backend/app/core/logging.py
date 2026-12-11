"""Centralized logging configuration."""

import logging
import sys


def setup_logging(debug: bool = False) -> None:
    """Configure application-wide structured logging."""
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Avoid duplicate handlers on reload or repeated create_app() calls in tests.
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(formatter)

    # Reduce noisy third-party loggers and prevent HTTP/2 header secret leakage.
    logging.getLogger("uvicorn.access").setLevel(logging.INFO if not debug else logging.DEBUG)
    for noisy_logger in ("httpx", "httpcore", "hpack", "h2"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
