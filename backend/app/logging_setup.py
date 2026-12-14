"""Safe, rotating terminal + file diagnostics for LangGraph execution."""
import contextvars
import logging
import os
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

request_context = contextvars.ContextVar("workflow_request_id", default="-")
_SENSITIVE = re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+|api[_-]?key\s*[:=]\s*|password\s*[:=]\s*|secret\s*[:=]\s*)[^\s,;]+")
_EMAIL = re.compile(r"(?<![\w.])([\w.+-]+)@([\w.-]+\.[A-Za-z]{2,})")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[ -]?){10,15}(?!\d)")

def scrub(value):
    value = _SENSITIVE.sub(r"\1[REDACTED]", str(value))
    value = _EMAIL.sub("[EMAIL_REDACTED]", value)
    return _PHONE.sub("[PHONE_REDACTED]", value)

class SafeFormatter(logging.Formatter):
    def format(self, record):
        original = record.getMessage()
        safe = scrub(original)
        clone = logging.makeLogRecord({**record.__dict__, "msg": safe, "args": ()})
        clone.workflow_request_id = request_context.get()
        return super().format(clone)

def configure_logging():
    level = getattr(
        logging,
        os.getenv("LOG_LEVEL", "INFO").upper(),
        logging.INFO
    )

    log_dir = Path(os.getenv("LOG_DIR", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    fmt = SafeFormatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )

    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers
    for handler in root.handlers[:]:
        if getattr(handler, "_retail_managed", False):
            root.removeHandler(handler)
            handler.close()

    console = logging.StreamHandler(sys.stdout)

    file_handler = RotatingFileHandler(
        log_dir / "agent_workflow.log",
        maxBytes=int(os.getenv("LOG_MAX_BYTES", "10485760")),
        backupCount=int(os.getenv("LOG_BACKUP_COUNT", "5")),
        encoding="utf-8"
    )

    for handler in (console, file_handler):
        handler._retail_managed = True
        handler.setFormatter(fmt)
        handler.setLevel(level)
        root.addHandler(handler)

    # Suppress unnecessary library logs
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
    logging.getLogger("presidio-anonymizer").setLevel(logging.ERROR)
    logging.getLogger("app.security.guardrails").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        "Logging initialized file=%s level=%s",
        log_dir / "agent_workflow.log",
        logging.getLevelName(level)
    )