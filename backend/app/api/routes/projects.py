from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.services.project_templates import (
    create_fullstack_project,
    create_static_web_project,
)

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectRequest(BaseModel):
    name: str = Field(default="My Project", min_length=1, max_length=80)
    template: str = Field(default="static-web", pattern="^(static-web|fullstack)$")


def _project_files(payload: ProjectRequest):
    if payload.template == "fullstack":
        return create_fullstack_project(payload.name)
    return create_static_web_project(payload.name)


@router.post("/generate")
async def generate_project(payload: ProjectRequest) -> dict:
    files = _project_files(payload)
    return {
        "name": payload.name,
        "template": payload.template,
        "files": files,
        "notice": "Starter scaffold only. Review and test generated code before production use.",
    }


@router.post("/generate-zip")
async def generate_project_zip(payload: ProjectRequest):
    files = _project_files(payload)
    if len(files) > 100:
        raise HTTPException(status_code=400, detail="Generated project exceeds the file limit.")

    archive_buffer = BytesIO()
    total_bytes = 0
    try:
        with ZipFile(archive_buffer, "w", compression=ZIP_DEFLATED) as archive:
            for item in files:
                path = item["path"]
                content = item["content"]
                total_bytes += len(content.encode("utf-8"))
                if total_bytes > 2_000_000:
                    raise HTTPException(status_code=400, detail="Generated project exceeds the size limit.")
                archive.writestr(path, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Generated project contains an unsafe path.") from exc

    archive_buffer.seek(0)
    safe_name = "".join(c for c in payload.name if c.isalnum() or c in "-_")[:50] or "chrissy-project"
    return StreamingResponse(
        archive_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.zip"'},
    )
