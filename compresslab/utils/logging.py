import logging
import sys

import colorlog

from .constant import LOGGING_SHOW_ABS_PATH

colors_config = {
    "DEBUG": "white",
    "INFO": "green",
    "WARNING": "yellow",
    "ERROR": "red",
    "CRITICAL": "bold_red",
}

_name_field = "pathname" if LOGGING_SHOW_ABS_PATH else "filename"

logging.captureWarnings(True)
logger = logging.getLogger()
logger.setLevel(logging.INFO)

if not logger.handlers:
    _console_handler = logging.StreamHandler(sys.stderr)
    _console_handler.setFormatter(
        colorlog.ColoredFormatter(
            fmt=f"%(log_color)s[%(asctime)s] %({_name_field})s -> %(funcName)s line:%(lineno)d [%(levelname)s] : %(message)s",
            datefmt="%m-%d %H:%M:%S",
            log_colors=colors_config,
            stream=sys.stderr,
        )
    )
    logger.addHandler(_console_handler)
