"""Bound chat requests before FastAPI reads or parses their JSON bodies."""

from asyncio import timeout
from threading import BoundedSemaphore

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class ChatLimits:
    def __init__(self, app: ASGIApp, *, max_bytes: int, max_requests: int, read_seconds: float):
        self.app = app
        self.max_bytes = max_bytes
        self.slots = BoundedSemaphore(max_requests)
        self.read_seconds = read_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (scope["type"] != "http" or scope["method"] != "POST"
                or scope["path"].rstrip("/") not in {"/chat", "/chat/stream"}):
            await self.app(scope, receive, send)
            return

        for name, value in scope["headers"]:
            if name == b"content-length":
                if not value.isdigit() or len(value) > 20:
                    await JSONResponse({"detail": "Invalid request length."}, 400)(scope, receive, send)
                    return
                if int(value) > self.max_bytes:
                    await JSONResponse({"detail": "Chat request is too large."}, 413)(scope, receive, send)
                    return

        if not self.slots.acquire(blocking=False):
            await JSONResponse({"detail": "Chat is busy. Try again shortly."}, 429)(scope, receive, send)
            return

        try:
            body = bytearray()
            try:
                async with timeout(self.read_seconds):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > self.max_bytes:
                            await JSONResponse({"detail": "Chat request is too large."}, 413)(scope, receive, send)
                            return
                        body.extend(chunk)
                        if not message.get("more_body"):
                            break
            except TimeoutError:
                await JSONResponse({"detail": "Chat request timed out."}, 408)(scope, receive, send)
                return

            replay: Message | None = {"type": "http.request", "body": bytes(body)}
            del body

            async def replay_body() -> Message:
                nonlocal replay
                if replay is None:
                    return await receive()
                message, replay = replay, None
                return message

            await self.app(scope, replay_body, send)
        finally:
            self.slots.release()
