"""Internal MCP server management endpoints.

CRUD for MCP server configs, tool discovery, and tool execution.
Accepts X-User-Id header (trusted from middleware).
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
import uuid
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.lib.mcp_client import (
    McpServerConfig,
    call_tool,
    connect_server,
    disconnect_server,
    get_connection_status,
    list_tools,
)
from app.models import McpServer, User
from app.schemas.mcp import (
    McpServerCreate,
    McpServerResponse,
    McpServerUpdate,
    McpToolCallRequest,
    McpToolCallResponse,
    McpToolInfo,
    McpToolsResponse,
)

router = APIRouter(prefix="/internal/mcp", tags=["internal-mcp"])


# ---------------------------------------------------------------------------
# Access rules
# ---------------------------------------------------------------------------
#
# A stdio server runs a command on this host, so only admins may create,
# change or start one. An SSE server makes this host fetch a URL, so for
# non-admins the URL must be http(s) and resolve only to public addresses.


async def _load_user(db: AsyncSession, x_user_id: str) -> User:
    result = await db.execute(select(User).where(User.id == uuid.UUID(x_user_id)))
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return user


def _is_admin(user: User) -> bool:
    return user.role == "admin"


def _is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def _check_sse_url(url: str | None) -> None:
    if not url:
        raise HTTPException(status_code=400, detail="SSE transport requires a url")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="SSE url must be http(s) with a host")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
        )
    except (socket.gaierror, UnicodeError):
        raise HTTPException(status_code=400, detail="SSE url host does not resolve")
    addresses = {info[4][0] for info in infos}
    if not addresses or not all(_is_public_address(a) for a in addresses):
        raise HTTPException(
            status_code=403,
            detail="Only admins can add MCP servers on private or local addresses",
        )


async def _ensure_allowed(user: User, transport: str | None, url: str | None) -> None:
    if _is_admin(user):
        return
    if transport == "sse":
        await _check_sse_url(url)
        return
    # stdio, or anything unrecognised, runs on the host: admins only.
    raise HTTPException(status_code=403, detail="Only admins can use stdio MCP servers")


async def _is_allowed(user: User, server: McpServer) -> bool:
    try:
        await _ensure_allowed(user, server.transport, server.url)
    except HTTPException:
        return False
    return True


def _server_to_config(server: McpServer) -> McpServerConfig:
    return McpServerConfig(
        id=str(server.id),
        name=server.name,
        transport=server.transport,
        command=server.command,
        args=json.loads(server.args_json) if server.args_json else None,
        url=server.url,
        env=json.loads(server.env_json) if server.env_json else None,
    )


def _server_to_response(server: McpServer, user_id: str) -> dict:
    status = get_connection_status(user_id, str(server.id))
    return {
        "id": str(server.id),
        "name": server.name,
        "transport": server.transport,
        "command": server.command,
        "args": json.loads(server.args_json) if server.args_json else None,
        "url": server.url,
        "env": json.loads(server.env_json) if server.env_json else None,
        "enabled": server.enabled,
        "status": status,
        "error_message": None,
        "tool_count": 0,
        "created_at": server.created_at.isoformat() if server.created_at else "",
    }


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------


@router.get("/servers")
async def list_servers(
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> list[McpServerResponse]:
    user_id = uuid.UUID(x_user_id)
    result = await db.execute(
        select(McpServer).where(McpServer.user_id == user_id)
    )
    servers = result.scalars().all()
    user = await _load_user(db, x_user_id)
    responses = []
    for s in servers:
        resp = _server_to_response(s, x_user_id)
        # If connected, get tool count
        if resp["status"] == "connected" and await _is_allowed(user, s):
            try:
                tools = await list_tools(x_user_id, _server_to_config(s))
                resp["tool_count"] = len(tools)
            except Exception:
                pass
        responses.append(McpServerResponse(**resp))
    return responses


@router.post("/servers")
async def create_server(
    body: McpServerCreate,
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> McpServerResponse:
    user_id = uuid.UUID(x_user_id)

    # Verify user exists and may add this kind of server
    user = await _load_user(db, x_user_id)
    await _ensure_allowed(user, body.transport, body.url)

    server = McpServer(
        user_id=user_id,
        name=body.name,
        transport=body.transport,
        command=body.command,
        args_json=json.dumps(body.args) if body.args else None,
        url=body.url,
        env_json=json.dumps(body.env) if body.env else None,
        enabled=body.enabled,
    )
    db.add(server)
    await db.flush()

    return McpServerResponse(**_server_to_response(server, x_user_id))


@router.patch("/servers/{server_id}")
async def update_server(
    server_id: str,
    body: McpServerUpdate,
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> McpServerResponse:
    user_id = uuid.UUID(x_user_id)
    sid = uuid.UUID(server_id)

    result = await db.execute(
        select(McpServer).where(McpServer.id == sid, McpServer.user_id == user_id)
    )
    server = result.scalar_one_or_none()
    if server is None:
        raise HTTPException(status_code=404, detail="MCP server not found")

    user = await _load_user(db, x_user_id)
    await _ensure_allowed(
        user,
        body.transport if body.transport is not None else server.transport,
        body.url if body.url is not None else server.url,
    )

    if body.name is not None:
        server.name = body.name
    if body.transport is not None:
        server.transport = body.transport
    if body.command is not None:
        server.command = body.command
    if body.args is not None:
        server.args_json = json.dumps(body.args)
    if body.url is not None:
        server.url = body.url
    if body.env is not None:
        server.env_json = json.dumps(body.env)
    if body.enabled is not None:
        server.enabled = body.enabled

    # Disconnect if config changed so it reconnects with new settings
    await disconnect_server(x_user_id, server_id)

    return McpServerResponse(**_server_to_response(server, x_user_id))


@router.delete("/servers/{server_id}")
async def delete_server(
    server_id: str,
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> dict:
    user_id = uuid.UUID(x_user_id)
    sid = uuid.UUID(server_id)

    result = await db.execute(
        select(McpServer).where(McpServer.id == sid, McpServer.user_id == user_id)
    )
    server = result.scalar_one_or_none()
    if server is None:
        raise HTTPException(status_code=404, detail="MCP server not found")

    await disconnect_server(x_user_id, server_id)
    await db.delete(server)

    return {"ok": True}


# ---------------------------------------------------------------------------
# Tool discovery & execution
# ---------------------------------------------------------------------------


@router.get("/tools")
async def get_all_tools(
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> McpToolsResponse:
    """List tools from all enabled & connected MCP servers for this user."""
    user_id = uuid.UUID(x_user_id)
    result = await db.execute(
        select(McpServer).where(
            McpServer.user_id == user_id, McpServer.enabled == True
        )
    )
    servers = result.scalars().all()
    user = await _load_user(db, x_user_id)

    all_tools: list[McpToolInfo] = []
    for server in servers:
        if not await _is_allowed(user, server):
            continue
        config = _server_to_config(server)
        try:
            tools = await list_tools(x_user_id, config)
            for tool in tools:
                all_tools.append(
                    McpToolInfo(
                        server_id=str(server.id),
                        server_name=server.name,
                        name=tool["name"],
                        description=tool.get("description"),
                        parameters=tool.get("parameters"),
                    )
                )
        except Exception as exc:
            # Server failed to connect — skip it
            pass

    return McpToolsResponse(tools=all_tools)


@router.post("/tools/call")
async def call_mcp_tool(
    body: McpToolCallRequest,
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> McpToolCallResponse:
    """Execute a tool on a specific MCP server."""
    user_id = uuid.UUID(x_user_id)
    sid = uuid.UUID(body.server_id)

    result = await db.execute(
        select(McpServer).where(McpServer.id == sid, McpServer.user_id == user_id)
    )
    server = result.scalar_one_or_none()
    if server is None:
        raise HTTPException(status_code=404, detail="MCP server not found")

    user = await _load_user(db, x_user_id)
    await _ensure_allowed(user, server.transport, server.url)

    config = _server_to_config(server)
    tool_result = await call_tool(x_user_id, config, body.tool_name, body.arguments)

    return McpToolCallResponse(**tool_result)


@router.post("/servers/{server_id}/connect")
async def connect_mcp_server(
    server_id: str,
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> McpServerResponse:
    """Manually trigger a connection to an MCP server."""
    user_id = uuid.UUID(x_user_id)
    sid = uuid.UUID(server_id)

    result = await db.execute(
        select(McpServer).where(McpServer.id == sid, McpServer.user_id == user_id)
    )
    server = result.scalar_one_or_none()
    if server is None:
        raise HTTPException(status_code=404, detail="MCP server not found")

    user = await _load_user(db, x_user_id)
    await _ensure_allowed(user, server.transport, server.url)

    config = _server_to_config(server)
    resp = _server_to_response(server, x_user_id)

    try:
        conn = await connect_server(x_user_id, config)
        resp["status"] = "connected"
        resp["tool_count"] = len(conn.tools)
    except Exception as exc:
        resp["status"] = "error"
        resp["error_message"] = str(exc)

    return McpServerResponse(**resp)


@router.post("/servers/{server_id}/disconnect")
async def disconnect_mcp_server(
    server_id: str,
    x_user_id: str = Header(...),
    db: AsyncSession = Depends(get_db),
) -> McpServerResponse:
    """Disconnect from an MCP server."""
    user_id = uuid.UUID(x_user_id)
    sid = uuid.UUID(server_id)

    result = await db.execute(
        select(McpServer).where(McpServer.id == sid, McpServer.user_id == user_id)
    )
    server = result.scalar_one_or_none()
    if server is None:
        raise HTTPException(status_code=404, detail="MCP server not found")

    await disconnect_server(x_user_id, server_id)

    return McpServerResponse(**_server_to_response(server, x_user_id))
