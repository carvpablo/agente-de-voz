from contextlib import asynccontextmanager

import httpx
from api.chat import router as chat_router
from api.system import router as system_router
from config import settings
from fastapi import FastAPI
from openai import AsyncOpenAI


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Abre o pool de conexões quando a API inicia
    app.state.http_client = httpx.AsyncClient(timeout=settings.http_timeout)
    app.state.groq_client = AsyncOpenAI(
        api_key=settings.GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1",
    )
    app.state.sessions = {}
    yield
    # Fecha as conexões quando a API desliga
    await app.state.groq_client.close()
    await app.state.http_client.aclose()


app = FastAPI(lifespan=lifespan)

app.include_router(system_router)
app.include_router(chat_router)
