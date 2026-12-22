"""Page native Likes GETs over CDP with the X client's own request headers.

The hidden target ends with the CDP connection. Each call allows one GET, and
a resumed scan substitutes its saved cursor in the first native request.
"""

from __future__ import annotations

import base64
import json
import re
import runpy
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from random import uniform
from time import monotonic, sleep
from urllib.parse import parse_qsl, urlencode, urlsplit

from rumen.adapters.base import StatefulFetchError
from rumen.adapters.likes import FetchPage

DEFAULT_CDP_CLIENT = "~/.local/share/rumen/cdp_client.py"
_LIKES_PATTERN = "https://api.x.com/graphql/*/likesQuery?*"
_TIMEOUT_SECONDS = 45


def _connect_cdp(port: int, client_path: str):
    client = runpy.run_path(str(Path(client_path).expanduser()))
    return client["Cdp"](client["browser_ws_url"](port))


@contextmanager
def open_likes_pages(
    profile_handle: str,
    *,
    port: int,
    client_path: str,
    min_delay: int,
    max_delay: int,
) -> Iterator[FetchPage]:
    try:
        cdp = _connect_cdp(port, client_path)
        try:
            target = cdp.call("Target.createTarget", {"url": "about:blank", "background": True})
            session = cdp.call(
                "Target.attachToTarget", {"targetId": target["targetId"], "flatten": True}
            )
            pages = _LikesPages(cdp, session["sessionId"], profile_handle, min_delay, max_delay)
            yield pages.fetch
        finally:
            cdp.close()
    except StatefulFetchError:
        raise
    except Exception:
        raise StatefulFetchError("X Likes CDP capture failed") from None


class _LikesPages:
    def __init__(self, cdp, session_id: str, profile_handle: str, min_delay: int, max_delay: int):
        self.cdp = cdp
        self.session_id = session_id
        self.profile_handle = profile_handle
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.previous_request: str | None = None
        self._call("Emulation.setFocusEmulationEnabled", {"enabled": True})
        self._call(
            "Emulation.setDeviceMetricsOverride",
            {"width": 1440, "height": 1000, "deviceScaleFactor": 1, "mobile": False},
        )
        self._call("Fetch.enable", {"patterns": [{"urlPattern": _LIKES_PATTERN}]})

    def _call(self, method: str, params: dict | None = None) -> dict:
        return self.cdp.call(method, params, session_id=self.session_id)

    def _wait_for_pause(self, *, scroll: bool = False, response_to: str | None = None) -> dict:
        """Pump the synchronous CDP client's event queue until the expected pause."""
        deadline = monotonic() + _TIMEOUT_SECONDS
        while monotonic() < deadline:
            for index, event in enumerate(self.cdp.events):
                if (
                    event.get("sessionId") != self.session_id
                    or event.get("method") != "Fetch.requestPaused"
                ):
                    continue
                paused = event["params"]
                is_response = "responseStatusCode" in paused or "responseErrorReason" in paused
                if (response_to is None and not is_response) or (
                    is_response and paused["requestId"] == response_to
                ):
                    del self.cdp.events[index]
                    return paused
            if scroll:
                self._call(
                    "Runtime.evaluate",
                    {
                        "expression": "document.querySelector('article')&&window.scrollTo(0,window.scrollY?0:document.documentElement.scrollHeight)"
                    },
                )
            else:
                self._call("Target.getTargetInfo")
            sleep(0.2)
        raise StatefulFetchError("X Likes GraphQL request timed out")

    def fetch(self, cursor: str | None) -> object:
        initial = self.previous_request is None
        sleep(uniform(self.min_delay, self.max_delay))
        if initial:
            self._call("Page.navigate", {"url": f"https://x.com/{self.profile_handle}/likes"})
        else:
            self._call("Fetch.continueResponse", {"requestId": self.previous_request})
        paused = self._wait_for_pause(scroll=True)
        while paused["request"]["method"] == "OPTIONS":
            self._call("Fetch.continueRequest", {"requestId": paused["requestId"]})
            paused = self._wait_for_pause(scroll=True)
        request = paused["request"]
        url = urlsplit(request["url"])
        query = dict(parse_qsl(url.query))
        if (
            request["method"] != "GET"
            or url.scheme != "https"
            or url.netloc != "api.x.com"
            or not re.fullmatch(r"/graphql/[^/]+/likesQuery", url.path)
            or "variables" not in query
        ):
            raise StatefulFetchError("X Likes received an unexpected request")
        params = {"requestId": paused["requestId"], "interceptResponse": True}
        variables = json.loads(query["variables"])
        if variables.get("cursor") != cursor:
            if cursor is None:
                variables.pop("cursor", None)
            else:
                variables["cursor"] = cursor
            query["variables"] = json.dumps(variables, separators=(",", ":"))
            params["url"] = url._replace(query=urlencode(query)).geturl()
        self._call("Fetch.continueRequest", params)
        response = self._wait_for_pause(response_to=paused["requestId"])
        status = response.get("responseStatusCode")
        if status == 429:
            raise StatefulFetchError("X Likes stopped at HTTP 429")
        if status != 200:
            raise StatefulFetchError("X Likes GraphQL request failed")
        self.previous_request = response["requestId"]
        body = self._call("Fetch.getResponseBody", {"requestId": self.previous_request})
        try:
            payload = base64.b64decode(body["body"]) if body["base64Encoded"] else body["body"]
            return json.loads(payload)
        except ValueError:
            return None
