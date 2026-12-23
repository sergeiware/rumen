from __future__ import annotations

from pathlib import Path

from starlette.responses import HTMLResponse, Response
from starlette.routing import Route

STYLE = "body{font:16px/1.5 system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem}"

HOME = (
    "<h1>Rumen</h1>"
    "<p>Rumen is a private, single-user search tool for one person's curated reading. "
    "It is not offered to the public.</p>"
    '<p><a href="/privacy">Privacy policy</a> | <a href="/terms">Terms</a></p>'
)

PRIVACY = """<h1>Rumen privacy policy</h1>
<p>Last updated: 2026-12-15</p>
<p>Rumen is a private, single-user tool. It is run by its owner for the owner's own use and is not
offered to the public.</p>
<p><strong>Who can sign in.</strong> Only one Google account, the owner's, is allowed. Any other
account is refused after sign-in.</p>
<p><strong>What Google sign-in gives Rumen.</strong> Rumen asks Google for the account's identity
(the account id and email address) and nothing else. It does not request access to Gmail, Drive,
Calendar, contacts or any other Google data.</p>
<p><strong>What Rumen stores.</strong> The sign-in check keeps no profile. Rumen stores short-lived
access tokens and rotating refresh tokens for the apps the owner connects (ChatGPT, Claude,
Gemini), and an audit log of when a search was made and allowed. The audit log does not contain
search text.</p>
<p><strong>What Rumen shares.</strong> Nothing is sold, shared or used for advertising. Search
results go only to the app the owner connected, at the owner's request.</p>
<p><strong>Retention and deletion.</strong> Tokens expire on their own (access tokens after 5
minutes, refresh tokens after 7 days). The owner can revoke an app at any time by removing the
Rumen connector from that app.</p>
<p><strong>Contact.</strong> Questions go to the owner at the contact address shown on the
site.</p>
<p><a href="/">Rumen home</a></p>"""

TERMS = (
    "<h1>Rumen terms</h1>"
    "<p>Rumen is a personal tool provided as is, with no warranty, for the owner's use only.</p>"
    '<p><a href="/">Rumen home</a></p>'
)


ICON_DIR = Path(__file__).parent / "icons"
ICON_FILES = {
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/favicon-16.png": ("favicon-16.png", "image/png"),
    "/favicon-32.png": ("favicon-32.png", "image/png"),
    "/apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
}
ICON_LINKS = (
    '<link rel="icon" href="/favicon.svg" type="image/svg+xml">'
    '<link rel="icon" href="/favicon-32.png" sizes="32x32" type="image/png">'
    '<link rel="icon" href="/favicon.ico" sizes="any">'
    '<link rel="apple-touch-icon" href="/apple-touch-icon.png">'
)


def _icon(filename: str, media_type: str):
    data = (ICON_DIR / filename).read_bytes()

    async def handler(_request):
        return Response(
            data, media_type=media_type, headers={"Cache-Control": "public, max-age=86400"}
        )

    return handler


def _page(title: str, body: str):
    html = (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"{ICON_LINKS}"
        f"<style>{STYLE}</style></head><body>{body}</body></html>"
    )

    async def handler(_request):
        return HTMLResponse(html)

    return handler


PUBLIC_PAGES = [
    Route("/", _page("Rumen", HOME), methods=["GET", "HEAD"]),
    Route("/privacy", _page("Rumen privacy policy", PRIVACY), methods=["GET", "HEAD"]),
    Route("/terms", _page("Rumen terms", TERMS), methods=["GET", "HEAD"]),
    *[
        Route(path, _icon(name, media), methods=["GET", "HEAD"])
        for path, (name, media) in ICON_FILES.items()
    ],
]
