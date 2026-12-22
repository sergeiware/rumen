"""Server-rendered views over the engine query API."""

import json
from hmac import compare_digest
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import parse_qsl

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.engine import Engine

from rumen import mcp_tools
from rumen.backlog_mining.repository import CandidateNotFoundError
from rumen.digest import ACTION_SECTION_TITLES
from rumen.storage import CurationStore, FeedItemNotFoundError, SqlAlchemyCurationStore
from rumen.views import UnknownSortError, UnknownViewError
from rumen.web.backlog_review import REVIEW_ACTIONS, mount_backlog_review

_ITEM_LIMIT = 100
_ITEM_SORTS = {"published_at": "Date", "score": "Score", "source": "Source"}


async def _management_form(
    request: Request, hx_request: Annotated[Literal["true"], Header()]
) -> dict[str, str]:
    body = await request.body()
    if not body:
        return {}
    if (
        request.headers.get("content-type", "").split(";", 1)[0]
        != "application/x-www-form-urlencoded"
    ):
        raise HTTPException(415, "Expected a URL-encoded form")
    try:
        return dict(parse_qsl(body.decode("utf-8"), keep_blank_values=True, errors="strict"))
    except UnicodeError as exc:
        raise HTTPException(422, "Expected UTF-8 form values") from exc


_ManagementForm = Annotated[dict[str, str], Depends(_management_form)]


def _item_list_context(
    store: CurationStore,
    *,
    view: str = "",
    category: str = "",
    source: str = "",
    q: str = "",
    sort: str = "",
) -> dict:
    try:
        page = store.feed_items(
            view_name=view or None,
            category=category or None,
            source=source or None,
            query=q.strip(),
            sort_by=sort or None,
            limit=_ITEM_LIMIT,
            include_feedback=True,
        )
    except (UnknownViewError, UnknownSortError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"items": page.items, "feedback": page.feedback, "limit": _ITEM_LIMIT}


def create_app(
    engine: Engine | None = None,
    *,
    store: CurationStore | None = None,
    auth_token: str | None = None,
    host: str = "",
    port: int = 8000,
) -> FastAPI:
    if store is None:
        if engine is None:
            raise TypeError("create_app requires a store or a SQLAlchemy engine")
        store = SqlAlchemyCurationStore(engine)
    app = FastAPI(openapi_url=None)
    adapter = store
    root = Path(__file__).parent
    templates = Jinja2Templates(directory=root / "templates")
    app.mount("/static", StaticFiles(directory=root / "static"), name="static")
    backlog_writes = bool(auth_token and host.lower() in {"127.0.0.1", "::1", "localhost"})

    if auth_token:
        expected = auth_token.encode("ascii")

        @app.middleware("http")
        async def require_bearer(request: Request, call_next):
            headers = request.headers.getlist("authorization")
            authorization = headers[0] if len(headers) == 1 else ""
            scheme, _, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not compare_digest(
                token.lstrip(" ").encode("latin-1"), expected
            ):
                return JSONResponse(
                    {"detail": "Bearer authentication required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response

    if backlog_writes:
        mount_backlog_review(
            app, adapter, templates, host=host, port=port, form_parser=_management_form
        )

    @app.get("/", response_class=HTMLResponse)
    def run_status(request: Request) -> HTMLResponse:
        status = mcp_tools.get_feed_status(adapter)
        return templates.TemplateResponse(request, "status.html", status)

    @app.get("/items", response_class=HTMLResponse)
    def items_page(
        request: Request,
        view: str = "",
        category: str = "",
        source: str = "",
        q: str = "",
        sort: Literal["", "published_at", "score", "source"] = "",
    ) -> HTMLResponse:
        with adapter.feed_surface() as store:
            item_list = _item_list_context(
                store, view=view, category=category, source=source, q=q, sort=sort
            )
            return templates.TemplateResponse(
                request,
                "items.html",
                {
                    **item_list,
                    "views": store.list_views(),
                    "view": view,
                    "category": category,
                    "source": source,
                    "q": q,
                    "sort": sort,
                    "sorts": _ITEM_SORTS,
                },
            )

    @app.get("/views", response_class=HTMLResponse)
    def views_page(
        request: Request, view: str = "", hx_request: Annotated[str | None, Header()] = None
    ) -> HTMLResponse:
        with adapter.feed_surface() as store:
            views = store.list_views()
            selected_view = view or next((saved.name for saved in views if saved.is_default), "")
            item_list = _item_list_context(store, view=selected_view)
            return templates.TemplateResponse(
                request,
                "views_panel.html" if hx_request == "true" else "views.html",
                {**item_list, "views": views, "view": selected_view},
                headers={"Vary": "HX-Request"},
            )

    @app.get("/digest", response_class=HTMLResponse)
    def digest_page(request: Request) -> HTMLResponse:
        digest = mcp_tools.get_feed_digest(adapter)
        return templates.TemplateResponse(
            request, "digest.html", {"digest": digest, "section_titles": ACTION_SECTION_TITLES}
        )

    @app.get("/backlog", response_class=HTMLResponse)
    def backlog_page(request: Request, state: str = "") -> HTMLResponse:
        candidates = adapter.list_backlog_candidates(state=state)
        return templates.TemplateResponse(
            request, "backlog.html", {"candidates": candidates, "state": state}
        )

    @app.get("/backlog/{identifier}", response_class=HTMLResponse)
    def backlog_detail(request: Request, identifier: str) -> HTMLResponse:
        try:
            review = adapter.backlog_candidate_review(identifier)
        except CandidateNotFoundError as exc:
            raise HTTPException(404, "Candidate not found") from exc
        candidate = review["candidate"]
        sections = {
            "Candidate draft": candidate["content_snapshot"],
            "Assessment": candidate["assessment"],
            "Source claims": review["source_claims"],
            "Internal context": review["internal_context"],
            "Model inferences": review["model_inferences"],
            "Task links": review["task_matches"],
            "Disposition history": review["disposition_history"],
            "Recommendations": review["recommendations"],
        }
        return templates.TemplateResponse(
            request,
            "backlog_detail.html",
            {
                "candidate": candidate,
                "backlog_writes": backlog_writes,
                "review_actions": REVIEW_ACTIONS,
                "sections": {
                    title: json.dumps(data, indent=2, ensure_ascii=False, default=str)
                    if data
                    else ""
                    for title, data in sections.items()
                },
            },
        )

    def management_result(
        request: Request, *, row_template: str = "", error: str = "", **context
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "management_result.html",
            {"row_template": row_template, "error": error, **context},
            status_code=422 if error else 200,
        )

    @app.get("/keywords", response_class=HTMLResponse)
    def keywords_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "keywords.html", {"keywords": adapter.list_keywords()}
        )

    @app.post("/keywords/add", response_class=HTMLResponse)
    def add_keyword(request: Request, form: _ManagementForm) -> HTMLResponse:
        try:
            with adapter.feed_surface(write=True) as store:
                keyword = store.save_keyword(form.get("keyword", ""), form.get("keyword_type", ""))
                return management_result(request, row_template="keyword_row.html", keyword=keyword)
        except ValueError as exc:
            return management_result(request, error=str(exc))

    @app.post("/keywords/{keyword_id}/{action}", response_class=HTMLResponse)
    def change_keyword(
        request: Request, keyword_id: int, action: Literal["edit", "remove"], form: _ManagementForm
    ) -> HTMLResponse:
        try:
            with adapter.feed_surface(write=True) as store:
                if action == "remove":
                    store.remove_keyword(keyword_id)
                    return management_result(request)
                keyword = store.save_keyword(
                    form.get("keyword", ""),
                    form.get("keyword_type", ""),
                    keyword_id=keyword_id,
                )
                return management_result(request, row_template="keyword_row.html", keyword=keyword)
        except ValueError as exc:
            return management_result(request, error=str(exc))

    @app.get("/views/manage", response_class=HTMLResponse)
    def manage_views(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "manage_views.html", {"views": adapter.list_views()}
        )

    @app.post("/views/manage/create", response_class=HTMLResponse)
    def add_view(request: Request, form: _ManagementForm) -> HTMLResponse:
        try:
            with adapter.feed_surface(write=True) as store:
                saved = store.create_view(
                    form.get("name", ""),
                    category=form.get("category", ""),
                    source=form.get("source", ""),
                )
                return management_result(request, row_template="view_row.html", saved=saved)
        except ValueError as exc:
            return management_result(request, error=str(exc))

    @app.post("/views/manage/{view_id}/{action}", response_class=HTMLResponse)
    def change_view(
        request: Request, view_id: int, action: Literal["rename", "delete"], form: _ManagementForm
    ) -> HTMLResponse:
        try:
            with adapter.feed_surface(write=True) as store:
                if action == "delete":
                    store.delete_view(view_id)
                    return management_result(request)
                saved = store.rename_view(view_id, form.get("name", ""))
                return management_result(request, row_template="view_row.html", saved=saved)
        except ValueError as exc:
            return management_result(request, error=str(exc))

    @app.post("/items/{item_id}/rating/{rating}", response_class=HTMLResponse)
    def rate_item(
        request: Request,
        item_id: int,
        rating: int,
        hx_request: Annotated[Literal["true"], Header()],
    ) -> HTMLResponse:
        try:
            item, feedback = adapter.rate_feed_item(item_id, rating)
        except FeedItemNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return templates.TemplateResponse(
            request, "item_row.html", {"item": item, "feedback": feedback}
        )

    return app
