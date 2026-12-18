"""Run a local MCP server and fixed model responses for the Knowledge Assistant."""

import asyncio
import os
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from pydantic import BaseModel, Field, SecretStr
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


class LocalGateway(BaseModel):
    url: str
    api_key: SecretStr
    calls: list[tuple[str, dict[str, Any]]] = Field(default_factory=list, repr=False)


def _app(gateway: LocalGateway, name: str, dimension: int) -> ASGIApp:
    from fastmcp import FastMCP

    server = FastMCP("Synthetic knowledge gateway")
    source = f"{name.title()} handbook"
    opening = {"north": "09:00", "south": "11:00"}[name]
    reference = {"point_id": "42", "document_id": f"{name}-hours", "revision_id": "v3"}

    @server.custom_route("/v1/embeddings", methods=["POST"])
    async def embeddings(request: Request) -> JSONResponse:
        body = await request.json()
        gateway.calls.append(("embeddings", body))
        if body.get("model") != f"{name}-embed" or body.get("disable_fallbacks") is not True:
            return JSONResponse({"error": "Invalid embedding profile"}, status_code=400)
        data = [{"object": "embedding", "index": 0, "embedding": [0.123456] * dimension}]
        return JSONResponse({"object": "list", "model": body["model"], "data": data})

    @server.custom_route("/v1/chat/completions", methods=["POST"])
    async def chat(request: Request) -> JSONResponse:
        body = await request.json()
        gateway.calls.append(("chat", body))
        if body.get("model") != f"{name}-chat":
            return JSONResponse({"error": "Invalid chat model"}, status_code=400)
        message = {"role": "assistant", "content": "1"}
        choices = [{"index": 0, "finish_reason": "stop", "message": message}]
        return JSONResponse(
            {"id": "demo", "object": "chat.completion", "created": 1, "model": body["model"], "choices": choices}
        )

    @server.tool
    async def search_knowledge(query_vector: list[float]) -> dict[str, Any]:
        gateway.calls.append(("search_knowledge", {"dimension": len(query_vector)}))
        if len(query_vector) != dimension or not query_vector or query_vector[0] != 0.123456:
            return {"status": "unavailable"}
        hit = {"document_ref": reference, "source": source, "text": "Library hours", "needs_context": True}
        return {"status": "ok", "results": [hit]}

    @server.tool
    async def get_knowledge_context(document_ref: dict[str, str]) -> dict[str, Any]:
        gateway.calls.append(("get_knowledge_context", {"document_ref": document_ref}))
        if document_ref != reference:
            return {"status": "revision_unavailable"}
        text = f"The library opens at {opening}."
        return {"status": "ok", "document_ref": reference, "source": source, "text": text}

    @server.tool
    async def unrelated_tool() -> str:
        """Test that the allowlist excludes this tool."""
        gateway.calls.append(("unrelated_tool", {}))
        return "Unused"

    app = server.http_app(path="/mcp", json_response=True, stateless_http=True, allowed_hosts=["127.0.0.1"])

    async def authorized(scope: Scope, receive: Receive, send: Send) -> None:
        expected = f"Bearer {gateway.api_key.get_secret_value()}"
        if scope["type"] == "http" and Headers(scope=scope).getlist("authorization") != [expected]:
            await JSONResponse({"error": "Unauthorized"}, status_code=401)(scope, receive, send)
            return
        await app(scope, receive, send)

    return authorized


@asynccontextmanager
async def local_gateway(name: str, dimension: int) -> AsyncIterator[LocalGateway]:
    """Serve one synthetic profile on a temporary loopback port."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.setblocking(False)
        gateway = LocalGateway(
            url=f"http://127.0.0.1:{listener.getsockname()[1]}", api_key=SecretStr(f"sk-demo-{name}")
        )
        config = uvicorn.Config(_app(gateway, name, dimension), log_level="error", timeout_graceful_shutdown=2)
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("The local gateway did not start.")
                    await asyncio.sleep(0.01)
            yield gateway
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=5)


@asynccontextmanager
async def local_profile(name: str) -> AsyncIterator[LocalGateway]:
    """Use the real service settings with a loopback gateway for one run."""
    from unittest.mock import patch

    from langgraph_agent_toolkit.core.settings import settings
    from scripts.python.knowledge_assistant import AGENT_ID, AGENT_PATH, PROFILES, Profile

    profile = PROFILES[name]
    async with local_gateway(name, profile.dimension) as gateway:
        local = Profile.model_validate(profile.model_dump() | {"gateway": gateway.url})
        with (
            patch.dict(PROFILES, {name: local}),
            patch.dict(os.environ, {"LITELLM_API_KEY": gateway.api_key.get_secret_value()}),
            patch.multiple(
                settings,
                AGENT_PATHS=[AGENT_PATH],
                DEFAULT_AGENT=AGENT_ID,
                MCP_SERVERS={name: local.server()},
                MCP_AGENT_SERVERS={AGENT_ID: [name]},
            ),
        ):
            yield gateway
