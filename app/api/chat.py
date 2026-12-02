import httpx
from agent.orchestrator import get_or_create_session, run_agent_turn
from agent.state import SessionData
from config import settings
from fastapi import APIRouter, Request, status
from openai import AsyncOpenAI
from pydantic import BaseModel

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    client_id: str | None = None


@router.post("/chat", status_code=status.HTTP_200_OK)
async def chat(body: ChatRequest, request: Request):
    groq: AsyncOpenAI = request.app.state.groq_client
    http: httpx.AsyncClient = request.app.state.http_client
    sessions: dict[str, SessionData] = request.app.state.sessions

    session = get_or_create_session(sessions, body.session_id)
    auth_header = request.headers.get("authorization") or (
        f"Bearer {settings.NODE_API_TOKEN}" if settings.NODE_API_TOKEN else None
    )

    reply = await run_agent_turn(
        groq=groq,
        http=http,
        session=session,
        message=body.message,
        client_id=body.client_id,
        auth_header=auth_header,
    )
    return {"reply": reply}
