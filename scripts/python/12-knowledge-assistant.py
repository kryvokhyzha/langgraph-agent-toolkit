"""Run the Knowledge Assistant against two local gateways without cloud credentials."""

import asyncio
import os
from unittest.mock import patch

import httpx
import rootutils


rootutils.setup_root(search_from=__file__, indicator=".project-root", pythonpath=True, dotenv=False)


async def run() -> None:
    from langgraph_agent_toolkit.client import AgentClient
    from scripts.python.knowledge_assistant import AGENT_ID, PROFILES, UNAVAILABLE, create_app
    from scripts.python.knowledge_gateway import local_profile

    question = "When does the library open?"
    print(question)
    for name in tuple(PROFILES):
        async with local_profile(name):
            app = create_app()
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app)) as http,
                AgentClient(base_url="http://test", agent=AGENT_ID, get_info=False, async_http_client=http) as client,
            ):
                reply = await client.ainvoke({"message": question})
                if reply.content == UNAVAILABLE:
                    raise RuntimeError(f"The local {name} gateway could not supply evidence.")
                print(f"{name} — {reply.content}")


if __name__ == "__main__":
    # Do not use a developer's .env, API keys, proxy settings or tracing services.
    environment = {"ENV_MODE": "development", "LOG_LEVEL": "ERROR"}
    with patch.dict(os.environ, environment, clear=True), patch("dotenv.find_dotenv", return_value=""):
        asyncio.run(run())
