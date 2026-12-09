from collections import deque
from importlib.resources import files
from ipaddress import IPv6Address, ip_address
from math import ceil
import os
from secrets import token_urlsafe
from time import monotonic

from fastapi import Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

DEMO_BODY_BYTES = 4096
DEMO_PROMPT_CHARS = 800
DEMO_REPLY_TOKENS = 192


class DemoPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=DEMO_PROMPT_CHARS)


def demo_client_ip(request: Request, *, trust_render_edge: bool = False) -> str:
    if trust_render_edge and os.environ.get("RENDER") == "true":
        # The Free web service has public ingress only, through Cloudflare.
        connecting_ip = request.headers.getlist("CF-Connecting-IP")
        if len(connecting_ip) == 1:
            return connecting_ip[0].strip()
    if os.environ.get("SPACE_ID"):
        # Spaces is proxy-only ingress and appends the visitor IP on the right.
        forwarded = request.headers.getlist("X-Forwarded-For")
        if len(forwarded) == 1:
            return forwarded[0].rsplit(",", 1)[-1].strip()
    return request.client.host if request.client else "unknown"


class DemoLimiter:
    """Process-local sliding windows. Call from the single ASGI event loop."""

    def __init__(self):
        self.clients: dict[str, deque[float]] = {}
        self.total: deque[float] = deque()

    def check(self, host: str) -> int | None:
        try:
            address = ip_address(host)
            if isinstance(address, IPv6Address) and address.ipv4_mapped:
                address = address.ipv4_mapped
            host = address.compressed
        except ValueError:
            host = "unknown"

        now = monotonic()
        cutoff = now - 3600
        while self.total and self.total[0] <= cutoff:
            self.total.popleft()

        # The global cap also bounds the number of distinct active IP buckets.
        expired = []
        for ip, events in self.clients.items():
            while events and events[0] <= cutoff:
                events.popleft()
            if not events:
                expired.append(ip)
        for ip in expired:
            del self.clients[ip]

        events = self.clients.get(host)
        if events and len(events) >= 10:
            return ceil(events[0] + 3600 - now)
        if len(self.total) >= 30:
            return ceil(self.total[0] + 3600 - now)
        self.clients.setdefault(host, deque()).append(now)
        self.total.append(now)
        return None


def demo_page() -> HTMLResponse:
    nonce = token_urlsafe(24)
    page = files("gatekeeper").joinpath("demo.html").read_text(encoding="utf-8")
    return HTMLResponse(page.replace("__NONCE__", nonce), headers={
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                                   "connect-src 'self'; form-action 'self'; base-uri 'none'",
        "Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff",
    })
