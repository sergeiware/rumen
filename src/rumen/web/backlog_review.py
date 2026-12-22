"""Backlog review forms for an authenticated loopback server."""

import json
from hmac import compare_digest, digest
from secrets import token_bytes
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from rumen.backlog_mining.promotion import PromotionError, PromotionExecutor, PromotionRequest
from rumen.backlog_mining.repository import CandidateNotFoundError, CandidateRepositoryError
from rumen.backlog_mining.review import (
    REVIEW_TASK_LABEL,
    REVIEW_TASK_PRIORITY,
)
from rumen.storage import CurationStore

REVIEW_ACTIONS = ("accept", "edit", "defer", "reject", "knowledge_only", "reopen")


def _same_origin(value: str, host: str, port: int, *, origin_header: bool = False) -> bool:
    try:
        url = urlsplit(value)
        return (
            url.scheme == "http"
            and url.hostname == host
            and (url.port if url.port is not None else 80) == port
            and url.username is None
            and (not origin_header or not (url.path or url.query or url.fragment))
        )
    except ValueError:
        return False


def mount_backlog_review(
    app: FastAPI,
    store: CurationStore,
    templates: Jinja2Templates,
    *,
    host: str,
    port: int,
    form_parser,
) -> None:
    host = host.lower()
    signing_key = token_bytes(32)
    confirm_lock = Lock()

    def require_same_origin(request: Request) -> None:
        origins = request.headers.getlist("origin")
        referers = request.headers.getlist("referer")
        bound_port = port or request.scope["server"][1]
        if (
            not (origins or referers)
            or not _same_origin(str(request.url), host, bound_port)
            or not all(
                _same_origin(value, host, bound_port, origin_header=True) for value in origins
            )
            or not all(_same_origin(value, host, bound_port) for value in referers)
        ):
            raise HTTPException(403, "Review requires a same-origin request")

    @app.post(
        "/backlog/{identifier}/review/{step}",
        response_class=HTMLResponse,
        dependencies=[Depends(require_same_origin)],
    )
    def backlog_review(
        request: Request, identifier: str, step: str, form: dict[str, str] = Depends(form_parser)
    ) -> HTMLResponse:
        if step not in {"preview", "confirm"}:
            raise HTTPException(404)
        if step == "confirm":
            with confirm_lock:
                return review_response(request, identifier, step, form)
        return review_response(request, identifier, step, form)

    def review_response(
        request: Request, identifier: str, step: str, form: dict[str, str]
    ) -> HTMLResponse:
        context = {}
        status = 200
        try:
            with store.backlog_review(write=step == "confirm") as review_store:
                candidate = review_store.backlog_review_target(identifier)
                action = form.get("action", "")
                rationale = (
                    form.get("rationale", "").replace("\r\n", "\n").replace("\r", "\n").strip()
                )
                create_task, promote = (
                    form.get("create_task") == "yes",
                    form.get("promote") == "yes",
                )
                existing_task = form.get("existing_task", "").strip() if promote else ""
                if action not in REVIEW_ACTIONS or not rationale:
                    raise ValueError("Choose a disposition and enter a rationale.")
                if create_task and promote:
                    raise ValueError("Choose either Create task or Promote.")
                if (create_task or promote) and action not in {"accept", "edit"}:
                    raise ValueError("Choose Accept or Edit before filing a task.")
                task_store = candidate.task_store
                selected_store, _, task_key = existing_task.partition(":")
                if promote and (selected_store != task_store or not task_key):
                    raise ValueError("Enter an existing task as store:key in the candidate store.")
                draft = (
                    review_store.render_backlog_candidate(candidate.id, review_task=True)
                    if create_task or promote
                    else None
                )
                if draft and not task_store:
                    raise ValueError("The candidate has no configured task store.")
                choices = {"action": action, "rationale": rationale, "existing_task": existing_task}
                if create_task:
                    choices["create_task"] = "yes"
                if promote:
                    choices["promote"] = "yes"
                ticket = form.get("confirmation", "")
                review_id = uuid4().hex if step == "preview" else ticket.partition(".")[0]
                signed = json.dumps(
                    [
                        candidate.id,
                        review_id,
                        choices,
                        draft.title if draft else None,
                        draft.body if draft else None,
                        task_store,
                        candidate.task_store_path,
                    ],
                    sort_keys=True,
                ).encode()
                signature = digest(signing_key, signed, "sha256").hex()
                confirmation = f"{review_id}.{signature}"
                if step == "preview":
                    context = {
                        "candidate_id": candidate.id,
                        "choices": choices,
                        "confirmation": confirmation,
                        "draft": draft,
                        "task_store": task_store,
                        "priority": REVIEW_TASK_PRIORITY,
                        "label": REVIEW_TASK_LABEL,
                    }
                else:
                    if not ticket.isascii() or not compare_digest(ticket, confirmation):
                        raise ValueError(
                            "The review preview is invalid or has changed. Preview again."
                        )
                    promotion = (
                        PromotionRequest(
                            primitive="related" if promote else "new",
                            actor="web",
                            existing_task=existing_task or None,
                            operation_id=f"web-task:{candidate.id}",
                            review_task_defaults=True,
                        )
                        if draft
                        else None
                    )
                    review_store.record_backlog_disposition(
                        str(candidate.id),
                        action=action,
                        actor="web",
                        rationale=rationale,
                        review_id=review_id,
                    )
                    context = {
                        "recorded": True,
                        "candidate_id": candidate.id,
                        "promotion": PromotionExecutor(review_store).promote(
                            candidate.id, promotion
                        )
                        if promotion
                        else None,
                    }
        except CandidateNotFoundError as exc:
            raise HTTPException(404, "Candidate not found") from exc
        except PromotionError:
            context = {"error": "Task filing failed. Retry confirmation to resume the operation."}
            status = 422
        except (CandidateRepositoryError, ValueError) as exc:
            context = {"error": str(exc)}
            status = 422
        return templates.TemplateResponse(
            request, "backlog_review.html", context, status_code=status
        )
