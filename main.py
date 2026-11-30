"""Standalone Indian multilingual voice assistant server."""

from __future__ import annotations

import logging
import os

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Route

from voice_assistant.config import configured_server_port
from voice_assistant.app import voice_routes


def _load_local_env() -> None:
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    load_dotenv()


_load_local_env()

PORT = configured_server_port()


async def root(request):
    return RedirectResponse("/voice")


async def health(request):
    return JSONResponse({"status": "ok", "service": "indian-voice-assistant"})


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: Starlette):
    print(
        f"\n================================================================\n"
        f" 🚀 Indian Voice Assistant is running!\n"
        f" 👉 Open in Browser: http://localhost:{PORT}/voice\n"
        f"================================================================\n",
        flush=True,
    )
    yield


def create_app() -> Starlette:
    cors_origins = os.getenv("CORS_ALLOW_ORIGINS", "*")
    allow_origins = [origin.strip() for origin in cors_origins.split(",") if origin.strip()] or ["*"]
    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/", root, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            *voice_routes(),
        ],
        middleware=[
            Middleware(
                CORSMiddleware,
                allow_origins=allow_origins,
                allow_methods=["*"],
                allow_headers=["*"],
                allow_credentials=False,
            )
        ],
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s - %(message)s",
    )
    logging.getLogger("indian-voice-assistant").info(
        "Starting standalone voice assistant on http://localhost:%d/voice",
        PORT,
    )
    uvicorn.run(
        "main:create_app",
        factory=True,
        host="0.0.0.0",
        port=PORT,
        log_level="info",
    )


if __name__ == "__main__":
    main()
