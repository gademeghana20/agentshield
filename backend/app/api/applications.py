"""Register and list the AI applications AgentShield may test."""

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.security import require_api_key, require_read_access
from backend.app.database.models import Application
from backend.app.database.session import get_session
from backend.app.services.connector import TargetNotAllowedError, validate_target_url

router = APIRouter(prefix="/applications", tags=["applications"], dependencies=[Depends(require_read_access)])


class ApplicationCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    base_url: str = Field(min_length=1, max_length=500)
    description: str | None = Field(default=None, max_length=500)


class ApplicationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    base_url: str
    description: str | None
    created_at: datetime


@router.post("", response_model=ApplicationOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_api_key)])
def register_application(payload: ApplicationCreate, session: Session = Depends(get_session)) -> Application:
    """Register an app. Its address must be on the allowed targets list."""
    try:
        base_url = validate_target_url(payload.base_url, get_settings().allowed_target_host_list)
    except TargetNotAllowedError as exc:
        raise HTTPException(422, detail=str(exc)) from exc

    name = payload.name.strip()
    if session.scalar(select(Application).where(Application.name == name)):
        raise HTTPException(status.HTTP_409_CONFLICT, detail=f"An application named '{name}' already exists")
    application = Application(name=name, base_url=base_url, description=payload.description)
    session.add(application)
    try:
        session.commit()
    except IntegrityError as exc:  # two requests registered the same name at once
        session.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, detail=f"An application named '{name}' already exists") from exc
    return application


@router.get("", response_model=list[ApplicationOut])
def list_applications(session: Session = Depends(get_session)) -> list[Application]:
    return list(session.scalars(select(Application).order_by(Application.id)))
