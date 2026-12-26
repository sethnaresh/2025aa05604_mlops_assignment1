"""Structured logging: one JSON object per line on stdout.

Containers send stdout to ``docker logs`` and ``kubectl logs``, and JSON lines can be
filtered by field. Patient values must never appear in a log line.
"""

import json
import logging
import re
import sys
import traceback
import uuid
from datetime import UTC, datetime

LOGGER_NAME = "heart_disease.api"
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{1,64}")


class JsonFormatter(logging.Formatter):
    """Format a record as JSON. Extra fields are passed as ``extra={"fields": {...}}``."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info and record.exc_info[1]:
            entry.update(describe_exception(record.exc_info[1]))
        return json.dumps(entry)


def describe_exception(error: BaseException) -> dict:
    """Type and code location of an error, without its message.

    Messages such as "could not convert string to float: '57'" can contain patient values.
    """
    frames = traceback.extract_tb(error.__traceback__)
    return {
        "error_type": type(error).__name__,
        "error_at": [f"{frame.filename}:{frame.lineno} {frame.name}" for frame in frames[-5:]],
    }


def is_safe_server_message(record: logging.LogRecord) -> bool:
    """Drop the uvicorn messages that contain the requested URL, which a caller may have
    filled with patient values: WebSocket requests, and its detailed DEBUG and TRACE output."""
    return record.levelno >= logging.INFO and "WebSocket %s" not in str(record.msg)


def configure_logging(level: str) -> logging.Logger:
    """Send our own and uvicorn's messages to stdout as JSON and return the API logger."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers = [handler]
    logger.setLevel(level.upper())
    logger.propagate = False

    # uvicorn sets up its loggers before it imports the app, so this replaces its format.
    uvicorn_handler = logging.StreamHandler(sys.stdout)
    uvicorn_handler.setFormatter(JsonFormatter())
    uvicorn_handler.addFilter(is_safe_server_message)
    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_logger.handlers = [uvicorn_handler]
    uvicorn_logger.propagate = False

    # Our request log covers every request, and uvicorn's would also show the raw URL.
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers = []
    access_logger.propagate = False
    return logger


def request_id_from(header: str | None) -> str:
    """Keep the caller's ID so a request can be followed across services, if it is safe."""
    if header and _SAFE_REQUEST_ID.fullmatch(header):
        return header
    return str(uuid.uuid4())
