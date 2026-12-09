"""Request checks for the GUI API: session token, Host and Origin headers, JSON-only bodies with a size cap.

Every refusal is a GuiRequestRejected carrying the HTTP status, a snake_case code, and a message that says what failed,
why, and what to do next. The server turns it into the error envelope from INTERFACES.md section 2.
"""

from __future__ import annotations

import hmac
import json
import secrets
from collections.abc import Mapping
from typing import Any, BinaryIO

SESSION_TOKEN_HEADER_NAME = "X-Observatory-Token"
MAXIMUM_REQUEST_BODY_BYTES = 1024 * 1024
LOOPBACK_HOST_NAMES = ("127.0.0.1", "localhost")
SESSION_TOKEN_BYTE_COUNT = 32


class GuiRequestRejected(Exception):
    """A refused request. `to_error_envelope()` is the JSON body; `status_code` is the HTTP status."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        parameter_name: str | None = None,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.parameter_name = parameter_name
        self.extra_fields = dict(extra_fields or {})

    def to_error_envelope(self) -> dict[str, Any]:
        envelope: dict[str, Any] = {"error": self.message, "parameter": self.parameter_name, "code": self.error_code}
        envelope.update(self.extra_fields)
        return envelope


def generate_session_token() -> str:
    return secrets.token_hex(SESSION_TOKEN_BYTE_COUNT)


def session_token_matches(presented_token: str | None, expected_token: str) -> bool:
    if presented_token is None:
        return False
    return hmac.compare_digest(presented_token.encode("utf-8"), expected_token.encode("utf-8"))


def is_allowed_host_header(host_header: str | None, port: int) -> bool:
    return host_header is not None and host_header in {f"{name}:{port}" for name in LOOPBACK_HOST_NAMES}


def is_allowed_origin_header(origin_header: str, port: int) -> bool:
    return origin_header in {f"http://{name}:{port}" for name in LOOPBACK_HOST_NAMES}


def read_bounded_json_request_body(content_type_header: str | None, content_length_header: str | None, stream: BinaryIO) -> bytes:
    """Check Content-Type and Content-Length, then read exactly that many bytes. Never reads past the cap."""
    media_type = (content_type_header or "").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise GuiRequestRejected(
            415,
            "unsupported_media_type",
            f"The request has Content-Type {content_type_header!r}. Send the body as application/json.",
        )
    if content_length_header is None:
        raise GuiRequestRejected(411, "length_required", "The request has no Content-Length header. Send a JSON body with a length.")
    try:
        declared_length_bytes = int(content_length_header)
    except ValueError as error:
        raise GuiRequestRejected(400, "invalid_content_length", f"Content-Length {content_length_header!r} is not a number.") from error
    if declared_length_bytes < 0:
        raise GuiRequestRejected(400, "invalid_content_length", f"Content-Length {declared_length_bytes} is negative.")
    if declared_length_bytes > MAXIMUM_REQUEST_BODY_BYTES:
        raise GuiRequestRejected(
            413,
            "body_too_large",
            f"The request body is {declared_length_bytes} bytes; the limit is {MAXIMUM_REQUEST_BODY_BYTES} bytes. "
            "Send a smaller request.",
        )
    body = stream.read(declared_length_bytes)
    if len(body) != declared_length_bytes:
        raise GuiRequestRejected(400, "incomplete_body", "The request ended before its declared body length arrived. Send it again.")
    return body


def parse_json_object_body(raw_body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GuiRequestRejected(400, "invalid_json", f"The request body is not valid UTF-8 JSON ({error}). Fix the JSON and send it again.") from error
    if not isinstance(parsed, dict):
        raise GuiRequestRejected(400, "json_body_must_be_object", "The request body must be a JSON object such as {}.")
    return parsed
