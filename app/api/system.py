from config import settings
from fastapi import APIRouter, HTTPException, Request, status
from openai import APIError, AsyncOpenAI
from services.booking_api import fetch_services

router = APIRouter(tags=["system"])


@router.get("/health", status_code=status.HTTP_200_OK)
async def check_health():
    return {"message": "server is up"}


@router.get("/services", status_code=status.HTTP_200_OK)
async def get_services(request: Request):
    return await fetch_services(request.app.state.http_client)


@router.get("/test-groq")
async def test_groq(request: Request):
    client: AsyncOpenAI = request.app.state.groq_client
    try:
        response = await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Responda apenas: Groq conectado com sucesso!",
                }
            ],
        )
    except APIError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Erro ao chamar Groq: {exc.message}",
        )
    return {"reply": response.choices[0].message.content}
