"""The names :mod:`aios_connector_http` offers, which it loads on first use."""

from __future__ import annotations

from ._time import iso_from_ms
from .runner import (
    HttpConnector,
    ManagementHandlerError,
    SandboxPathError,
    management_handler,
    tool,
)
from .sandbox import (
    ATTACHMENT_CAP_ENV,
    FALLBACK_MARKER,
    MAX_ATTACHMENT_BYTES,
    MAX_IMAGE_ATTACHMENT_BYTES,
    Attachment,
    AttachmentError,
    SandboxPath,
    append_markers,
    coerce_size,
    document_attachment_cap,
    drop_attachment,
    effective_attachment_cap,
    format_size,
    is_failed_download,
    is_over_cap,
    rejection_marker,
    safe_marker,
)
from .spool import SqliteAnsweredSpool

__all__ = [
    "ATTACHMENT_CAP_ENV",
    "FALLBACK_MARKER",
    "MAX_ATTACHMENT_BYTES",
    "MAX_IMAGE_ATTACHMENT_BYTES",
    "Attachment",
    "AttachmentError",
    "HttpConnector",
    "ManagementHandlerError",
    "SandboxPath",
    "SandboxPathError",
    "SqliteAnsweredSpool",
    "append_markers",
    "coerce_size",
    "document_attachment_cap",
    "drop_attachment",
    "effective_attachment_cap",
    "format_size",
    "is_failed_download",
    "is_over_cap",
    "iso_from_ms",
    "management_handler",
    "rejection_marker",
    "safe_marker",
    "tool",
]
