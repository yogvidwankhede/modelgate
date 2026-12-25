"""HTTP API. Run with `modelgate serve`.

Operator routes need `Authorization: Bearer <token>`; with no token configured they are disabled
rather than open. TLS, rate limiting and per-user identity belong to a proxy in front.
"""

import hmac
import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .registry import Conflict, Corrupt, GateFailed, Registry, RegistryError
from .rollout import RolloutPolicy, Router


class Predict(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    features: dict[str, float] = Field(max_length=1024)
    unit: str | None = Field(default=None, max_length=128, description="canary split key, e.g. a user id")


class Feedback(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    label: int = Field(ge=0, le=1)


class Fraction(BaseModel):
    fraction: float = Field(ge=0, le=1)


class Reason(BaseModel):
    reason: str = Field(min_length=1, max_length=500)


class Rollback(Reason):
    expected_production: int


def create_app(
    registry: Registry, policy: RolloutPolicy | None = None, token: str | None = None
) -> FastAPI:
    app = FastAPI(title="modelgate")
    router = Router(registry, policy)
    secret = token if token is not None else os.environ.get("MODELGATE_TOKEN", "")

    def operator(authorization: Annotated[str, Header()] = "") -> str:
        if not secret:
            raise HTTPException(403, "operator routes are disabled: set MODELGATE_TOKEN")
        if not hmac.compare_digest(authorization.encode(), f"Bearer {secret}".encode()):
            raise HTTPException(401, "bad token")
        return "operator"

    Operator = Annotated[str, Depends(operator)]

    def failure(status: int):
        def handler(_: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(exc)}, status)

        return handler

    for error, status in [(Conflict, 409), (GateFailed, 412), (Corrupt, 500), (RegistryError, 409),
                          (KeyError, 404), (ValueError, 422)]:
        app.add_exception_handler(error, failure(status))

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        version = registry.production()
        if version is None:
            raise HTTPException(503, "nothing in production")
        registry.load(version)
        return {"status": "ok", "production": version}

    @app.post("/predict")
    def predict(body: Predict) -> dict[str, object]:
        return router.predict(body.request_id, body.features, body.unit)

    @app.post("/feedback", status_code=204)
    def feedback(body: Feedback) -> None:
        router.feedback(body.request_id, body.label)

    @app.get("/status")
    def status() -> dict[str, object]:
        return router.status()

    @app.post("/rollout/fraction")
    def fraction(body: Fraction, actor: Operator) -> dict[str, object]:
        router.set_fraction(body.fraction, actor)
        return router.status()

    @app.post("/rollout/abort")
    def abort(body: Reason, actor: Operator) -> dict[str, object]:
        router.abort(body.reason, actor)
        return router.status()

    @app.post("/rollout/promote")
    def promote(actor: Operator) -> dict[str, object]:
        router.promote(actor)
        return router.status()

    @app.post("/rollback")
    def rollback(body: Rollback, actor: Operator) -> dict[str, object]:
        registry.rollback(body.reason, actor, body.expected_production)
        return router.status()

    @app.get("/audit")
    def audit(actor: Operator) -> dict[str, object]:
        return {"head": registry.verify_audit(), "entries": registry.audit_log()}

    return app
