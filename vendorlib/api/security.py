"""Cross-site request protection for an unauthenticated API bound to localhost.

TrustedHostMiddleware (added in app.py) blocks DNS rebinding. OriginCheck blocks other web
pages from sending state-changing requests: form and multipart POSTs skip the CORS preflight,
so CORS alone would not stop a page from starting an upload. Requests without an Origin
header (curl, scripts) are allowed.
"""

from __future__ import annotations

from starlette.responses import PlainTextResponse

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class OriginCheck:
    def __init__(self, app, allowed_origins: list[str]):
        self.app = app
        self.allowed = {o.rstrip("/") for o in allowed_origins}

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS:
            headers = dict(scope["headers"])
            origin = headers.get(b"origin")
            if origin is not None:
                origin = origin.decode("latin-1").rstrip("/")
                own = f"{scope.get('scheme', 'http')}://{headers.get(b'host', b'').decode('latin-1')}"
                if origin != own and origin not in self.allowed:
                    response = PlainTextResponse("cross-origin request refused", status_code=403)
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)
