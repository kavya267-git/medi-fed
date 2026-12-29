"""Refuse request bodies that are too large before they fill the server's memory or disk.

FastAPI reads the whole body (and spools an uploaded file to disk) before a route can check the caller's token, so
without this anyone could send gigabytes. The declared length is checked first; a body sent without one is counted.
"""

from __future__ import annotations

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

#: Every request except a model update: sign-in, registration, heartbeats, evaluation reports.
DEFAULT_LIMIT = 10 * 1024 * 1024
#: Form fields sent next to the weights in a model update.
FORM_OVERHEAD = 1024 * 1024
MESSAGE = "The request is too large."


class BodySizeLimit:
    def __init__(self, app, max_update_bytes: int, default_limit: int = DEFAULT_LIMIT):
        self.app = app
        self.max_update_bytes = max_update_bytes
        self.default_limit = default_limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.default_limit
        if scope["path"].startswith("/api/federated/rounds/") and scope["path"].endswith("/updates"):
            limit = self.max_update_bytes + FORM_OVERHEAD
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            return await JSONResponse({"detail": MESSAGE}, status_code=413)(scope, receive, send)
        received = 0

        async def counted():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(status_code=413, detail=MESSAGE)
            return message

        return await self.app(scope, counted, send)
