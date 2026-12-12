"""Access rules for user-added MCP servers (stdio is admin-only, SSE must be public)."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.routers.internal.mcp import _ensure_allowed, _is_public_address

ADMIN = SimpleNamespace(role="admin")
MEMBER = SimpleNamespace(role="user")


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize(
    "address,expected",
    [
        ("8.8.8.8", True),
        ("2606:4700::1111", True),
        ("127.0.0.1", False),
        ("10.0.0.5", False),
        ("192.168.1.2", False),
        ("172.17.0.1", False),
        ("169.254.169.254", False),
        ("100.64.0.1", False),
        ("0.0.0.0", False),
        ("::1", False),
        ("::ffff:127.0.0.1", False),
        ("fd00::1", False),
        ("224.0.0.1", False),
    ],
)
def test_is_public_address(address, expected):
    assert _is_public_address(address) is expected


def test_member_cannot_use_stdio():
    with pytest.raises(HTTPException) as exc:
        run(_ensure_allowed(MEMBER, "stdio", None))
    assert exc.value.status_code == 403


def test_member_cannot_use_unknown_transport():
    with pytest.raises(HTTPException):
        run(_ensure_allowed(MEMBER, "something-else", None))


def test_member_cannot_point_sse_at_local_addresses():
    for url in ("http://127.0.0.1:8000/sse", "http://localhost/sse", "http://10.0.0.1/sse"):
        with pytest.raises(HTTPException):
            run(_ensure_allowed(MEMBER, "sse", url))


def test_member_sse_needs_http_url():
    for url in (None, "", "file:///etc/passwd", "ftp://example.com/x"):
        with pytest.raises(HTTPException):
            run(_ensure_allowed(MEMBER, "sse", url))


def test_member_can_use_public_sse():
    run(_ensure_allowed(MEMBER, "sse", "https://1.1.1.1/sse"))


def test_admin_can_use_anything():
    run(_ensure_allowed(ADMIN, "stdio", None))
    run(_ensure_allowed(ADMIN, "sse", "http://127.0.0.1:8000/sse"))
