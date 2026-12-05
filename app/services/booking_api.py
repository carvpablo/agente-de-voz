from datetime import UTC, datetime

import httpx
from config import settings
from fastapi import HTTPException, status


class SlotUnavailableError(Exception):
    """Lançada quando o horário escolhido já foi ocupado (HTTP 409)."""


async def _get(client: httpx.AsyncClient, path: str, params: dict | None = None):
    url = f"{settings.NODE_API_URL}{path}"
    try:
        resposta = await client.get(url, params=params)
        resposta.raise_for_status()
        return resposta.json()
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Upstream timed out on {path}",
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream returned {exc.response.status_code}",
        )
    except httpx.RequestError, ValueError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error fetching {path}",
        )


async def fetch_services(client: httpx.AsyncClient):
    return await _get(client, "/services")


async def fetch_professionals(client: httpx.AsyncClient):
    return await _get(client, "/professionals")


async def fetch_available_slots(
    client: httpx.AsyncClient, professional_id: str, service_id: str
):
    slots = await _get(
        client,
        f"/professionals/{professional_id}/available-slots",
        params={"serviceId": service_id},
    )
    if not isinstance(slots, list):
        return slots

    now = datetime.now(UTC)
    future_slots = []
    for slot in slots:
        start_at = slot.get("startAt") if isinstance(slot, dict) else None
        if not isinstance(start_at, str):
            continue
        try:
            dt = datetime.fromisoformat(start_at)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        if dt > now:
            future_slots.append(slot)

    return future_slots


async def _post(
    client: httpx.AsyncClient,
    path: str,
    payload: dict,
    auth_header: str | None = None,
):
    url = f"{settings.NODE_API_URL}{path}"
    headers = {"Authorization": auth_header} if auth_header else None
    try:
        resposta = await client.post(url, json=payload, headers=headers)
        resposta.raise_for_status()
        return resposta.json()
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Upstream timed out on {path}",
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == status.HTTP_409_CONFLICT:
            raise SlotUnavailableError(
                "Horário indisponível: conflito com outro agendamento."
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream returned {exc.response.status_code}: {exc.response.text}",
        )
    except httpx.RequestError, ValueError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error posting to {path}",
        )


async def create_appointment(
    client: httpx.AsyncClient,
    client_id: str,
    professional_id: str,
    service_id: str,
    start_at: str,
    auth_header: str | None = None,
):
    payload = {
        "clientId": client_id,
        "professionalId": professional_id,
        "serviceId": service_id,
        "startAt": start_at,
    }
    return await _post(client, "/appointments", payload=payload, auth_header=auth_header)


async def save_livekit_session(
    client: httpx.AsyncClient,
    payload: dict,
    auth_header: str | None = None,
):
    return await _post(
        client, "/livekit/sessions", payload=payload, auth_header=auth_header
    )
