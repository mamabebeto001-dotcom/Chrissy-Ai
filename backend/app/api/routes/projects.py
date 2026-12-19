from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from app.services.project_templates import create_static_web_project

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectRequest(BaseModel):
    name: str = Field(default="My Project", min_length=1, max_length=80)
    template: str = Field(default="static-web")


@router.post("/generate")
async def generate_project(payload: ProjectRequest) -> dict:
    if payload.template != "static-web":
        raise HTTPException(status_code=400, detail="Unsupported template. Available: static-web.")
    return {
        "name": payload.name,
        "template": payload.template,
        "files": create_static_web_project(payload.name),
        "notice": "Starter scaffold only. Review and test generated code before production use.",
    }
