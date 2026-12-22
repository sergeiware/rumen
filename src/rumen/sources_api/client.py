from __future__ import annotations

import ssl
from contextlib import aclosing, closing
from pathlib import Path


def _search_request(url, **filters):
    import httpx

    params = {key: value for key, value in filters.items() if value is not None}
    return httpx.Request(
        "GET", url, params=params, extensions={"timeout": httpx.Timeout(5).as_dict()}
    )


def _require_success(status: int) -> None:
    from rumen.sources_api.contract import ApiError

    if status == 400:
        raise ApiError("bad_request")
    if status == 403:
        raise ApiError("forbidden")
    if status == 404:
        raise ApiError("not_found")
    if status != 200:
        raise ApiError("unavailable")


def _socket_request(socket_path: Path, **filters):
    if not socket_path.is_absolute():
        from rumen.sources_api.contract import ApiError

        raise ApiError("bad_request")
    return _search_request("http://localhost/v1/items", **filters)


def search_items(
    *,
    base_url: str | None = None,
    socket_path: Path | None = None,
    q: str | None = None,
    source: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int | str | None = None,
    cursor: str | None = None,
    sort: str | None = None,
) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, SearchPage

    if (base_url is None) == (socket_path is None):
        raise ApiError("bad_request")
    filters = dict(
        q=q, source=source, since=since, until=until, limit=limit, cursor=cursor, sort=sort
    )
    try:
        if socket_path is not None:
            request = _socket_request(socket_path, **filters)
            transport = httpx.HTTPTransport(uds=str(socket_path), trust_env=False)
        else:
            endpoint = httpx.URL(base_url)
            if (
                endpoint.scheme != "https"
                or not endpoint.host
                or endpoint.userinfo
                or endpoint.query
                or endpoint.fragment
            ):
                raise ApiError("bad_request")
            url = endpoint.copy_with(path=endpoint.path.rstrip("/") + "/v1/items")
            request = _search_request(url, **filters)
            transport = httpx.HTTPTransport(verify=ssl.create_default_context(), trust_env=False)

        with transport, closing(transport.handle_request(request)) as response:
            _require_success(response.status_code)
            return SearchPage.model_validate_json(response.read(), strict=True).to_payload()
    except httpx.InvalidURL:
        raise ApiError("bad_request") from None
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


def list_sources(
    *,
    base_url: str | None = None,
    socket_path: Path | None = None,
) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, SourcesPage

    if (base_url is None) == (socket_path is None):
        raise ApiError("bad_request")
    try:
        if socket_path is not None:
            if not socket_path.is_absolute():
                raise ApiError("bad_request")
            request = _search_request("http://localhost/v1/sources")
            transport = httpx.HTTPTransport(uds=str(socket_path), trust_env=False)
        else:
            endpoint = httpx.URL(base_url)
            if (
                endpoint.scheme != "https"
                or not endpoint.host
                or endpoint.userinfo
                or endpoint.query
                or endpoint.fragment
            ):
                raise ApiError("bad_request")
            url = endpoint.copy_with(path=endpoint.path.rstrip("/") + "/v1/sources")
            request = _search_request(url)
            transport = httpx.HTTPTransport(verify=ssl.create_default_context(), trust_env=False)

        with transport, closing(transport.handle_request(request)) as response:
            _require_success(response.status_code)
            return SourcesPage.model_validate_json(response.read(), strict=True).model_dump()
    except httpx.InvalidURL:
        raise ApiError("bad_request") from None
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


async def search_local_items(socket_path: Path, **filters) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, SearchPage

    try:
        request = _socket_request(socket_path, **filters)
        async with httpx.AsyncHTTPTransport(uds=str(socket_path), trust_env=False) as transport:
            async with aclosing(await transport.handle_async_request(request)) as response:
                _require_success(response.status_code)
                return SearchPage.model_validate_json(
                    await response.aread(), strict=True
                ).to_payload()
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


async def list_local_sources(socket_path: Path) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, SourcesPage

    if not socket_path.is_absolute():
        raise ApiError("bad_request")
    try:
        request = _search_request("http://localhost/v1/sources")
        async with httpx.AsyncHTTPTransport(uds=str(socket_path), trust_env=False) as transport:
            async with aclosing(await transport.handle_async_request(request)) as response:
                _require_success(response.status_code)
                return SourcesPage.model_validate_json(
                    await response.aread(), strict=True
                ).model_dump()
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


def _entity_request(
    *,
    base_url: str | None,
    socket_path: Path | None,
    suffix: str,
    **params,
):
    import httpx

    from rumen.sources_api.contract import ApiError

    if (base_url is None) == (socket_path is None):
        raise ApiError("bad_request")
    if socket_path is not None:
        if not socket_path.is_absolute():
            raise ApiError("bad_request")
        request = _search_request(f"http://localhost{suffix}", **params)
        transport = httpx.HTTPTransport(uds=str(socket_path), trust_env=False)
        return request, transport
    endpoint = httpx.URL(base_url)
    if (
        endpoint.scheme != "https"
        or not endpoint.host
        or endpoint.userinfo
        or endpoint.query
        or endpoint.fragment
    ):
        raise ApiError("bad_request")
    url = endpoint.copy_with(path=endpoint.path.rstrip("/") + suffix)
    request = _search_request(url, **params)
    transport = httpx.HTTPTransport(verify=ssl.create_default_context(), trust_env=False)
    return request, transport


def get_entity(
    entity_id: int,
    *,
    base_url: str | None = None,
    socket_path: Path | None = None,
) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, EntityOut

    if isinstance(entity_id, bool) or not isinstance(entity_id, int) or entity_id < 1:
        raise ApiError("bad_request")
    try:
        request, transport = _entity_request(
            base_url=base_url, socket_path=socket_path, suffix=f"/v1/entities/{entity_id}"
        )
        with transport, closing(transport.handle_request(request)) as response:
            _require_success(response.status_code)
            return EntityOut.model_validate_json(response.read(), strict=True).to_payload()
    except httpx.InvalidURL:
        raise ApiError("bad_request") from None
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


async def get_local_entity(socket_path: Path, entity_id: int) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, EntityOut

    if not socket_path.is_absolute():
        raise ApiError("bad_request")
    if isinstance(entity_id, bool) or not isinstance(entity_id, int) or entity_id < 1:
        raise ApiError("bad_request")
    try:
        request = _search_request(f"http://localhost/v1/entities/{entity_id}")
        async with httpx.AsyncHTTPTransport(uds=str(socket_path), trust_env=False) as transport:
            async with aclosing(await transport.handle_async_request(request)) as response:
                _require_success(response.status_code)
                return EntityOut.model_validate_json(
                    await response.aread(), strict=True
                ).to_payload()
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


def _citation_payload(status: int, body: bytes) -> dict:
    import json

    from rumen.sources_api.contract import ApiError, CitationOut

    if status == 422:
        data = json.loads(body)
        missing = data.get("missing")
        if (
            data.get("error") != "insufficient_metadata"
            or not isinstance(missing, list)
            or not all(isinstance(name, str) for name in missing)
        ):
            raise ApiError("unavailable")
        raise ApiError("insufficient_metadata", tuple(missing))
    _require_success(status)
    return CitationOut.model_validate_json(body, strict=True).to_payload()


def cite_item(
    item_id: int,
    *,
    format: str = "text",
    base_url: str | None = None,
    socket_path: Path | None = None,
) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError

    if isinstance(item_id, bool) or not isinstance(item_id, int) or item_id < 1:
        raise ApiError("bad_request")
    try:
        request, transport = _entity_request(
            base_url=base_url,
            socket_path=socket_path,
            suffix=f"/v1/items/{item_id}/citation",
            format=format,
        )
        with transport, closing(transport.handle_request(request)) as response:
            return _citation_payload(response.status_code, response.read())
    except httpx.InvalidURL:
        raise ApiError("bad_request") from None
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


async def get_local_citation(socket_path: Path, item_id: int, format: str = "text") -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError

    if not socket_path.is_absolute():
        raise ApiError("bad_request")
    if isinstance(item_id, bool) or not isinstance(item_id, int) or item_id < 1:
        raise ApiError("bad_request")
    try:
        request = _search_request(f"http://localhost/v1/items/{item_id}/citation", format=format)
        async with httpx.AsyncHTTPTransport(uds=str(socket_path), trust_env=False) as transport:
            async with aclosing(await transport.handle_async_request(request)) as response:
                return _citation_payload(response.status_code, await response.aread())
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


def get_entity_neighbours(
    entity_id: int,
    *,
    limit: int | None = None,
    base_url: str | None = None,
    socket_path: Path | None = None,
) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, NeighboursPage

    if isinstance(entity_id, bool) or not isinstance(entity_id, int) or entity_id < 1:
        raise ApiError("bad_request")
    try:
        request, transport = _entity_request(
            base_url=base_url,
            socket_path=socket_path,
            suffix=f"/v1/entities/{entity_id}/neighbours",
            limit=limit,
        )
        with transport, closing(transport.handle_request(request)) as response:
            _require_success(response.status_code)
            return NeighboursPage.model_validate_json(response.read(), strict=True).model_dump()
    except httpx.InvalidURL:
        raise ApiError("bad_request") from None
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None


async def get_local_entity_neighbours(
    socket_path: Path, entity_id: int, *, limit: int | None = None
) -> dict:
    import httpx

    from rumen.sources_api.contract import ApiError, NeighboursPage

    if not socket_path.is_absolute():
        raise ApiError("bad_request")
    if isinstance(entity_id, bool) or not isinstance(entity_id, int) or entity_id < 1:
        raise ApiError("bad_request")
    try:
        request = _search_request(
            f"http://localhost/v1/entities/{entity_id}/neighbours", limit=limit
        )
        async with httpx.AsyncHTTPTransport(uds=str(socket_path), trust_env=False) as transport:
            async with aclosing(await transport.handle_async_request(request)) as response:
                _require_success(response.status_code)
                return NeighboursPage.model_validate_json(
                    await response.aread(), strict=True
                ).model_dump()
    except (httpx.HTTPError, OSError, ValueError):
        raise ApiError("unavailable") from None
