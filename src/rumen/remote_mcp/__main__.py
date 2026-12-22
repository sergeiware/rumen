from __future__ import annotations

import argparse
import os

import uvicorn

from rumen.remote_mcp.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve owner-only Rumen MCP search on loopback")
    parser.add_argument("--public-origin", default=os.environ.get("RUMEN_REMOTE_MCP_ORIGIN"))
    parser.add_argument("--port", type=int, default=os.environ.get("RUMEN_REMOTE_MCP_PORT") or 8791)
    args = parser.parse_args()
    if not args.public_origin or not 1 <= args.port <= 65535:
        parser.error("a public HTTPS origin and valid port are required")
    try:
        app = create_app(args.public_origin)
    except ValueError:
        parser.error("the public origin must be an HTTPS origin")
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=args.port,
        workers=1,
        proxy_headers=False,
        access_log=False,
        server_header=False,
        ws="none",
        limit_concurrency=32,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
