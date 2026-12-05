from datetime import UTC, datetime, timedelta, timezone

import httpx
from config import settings
from fastapi import HTTPException
from services.booking_api import (
    SlotUnavailableError,
    create_appointment,
    fetch_available_slots,
    fetch_services,
)

from agent.state import BookingState, SessionData

BR_TZ = timezone(timedelta(hours=-3))


def _to_local(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(BR_TZ)


def _normalize_period(value: str) -> str:
    text = value.strip().lower().replace("ã", "a")
    mapping = {
        "manha": "manha",
        "morning": "manha",
        "tarde": "tarde",
        "afternoon": "tarde",
        "noite": "noite",
        "evening": "noite",
        "night": "noite",
    }
    return mapping.get(text, "")


def _classify_period(dt: datetime) -> str:
    local_hour = _to_local(dt).hour
    if local_hour < 13:
        return "manha"
    if local_hour < 18:
        return "tarde"
    return "noite"


def _compact_service(item: object) -> object:
    if not isinstance(item, dict):
        return item

    professionals = []
    for ps in item.get("professionalServices") or []:
        if not isinstance(ps, dict):
            continue
        prof = ps.get("professional") or {}
        prof_id = prof.get("id") or ps.get("professionalId")
        prof_name = (prof.get("name") or "").strip()
        if prof_id or prof_name:
            professionals.append({"id": prof_id, "name": prof_name})

    compact: dict = {
        "id": item.get("id"),
        "name": (item.get("name") or "").strip(),
        "price": item.get("price"),
        "durationMinutes": item.get("durationMinutes"),
    }
    if professionals:
        compact["professionals"] = professionals
    return compact


def _summarize_slots_by_period(slots: list[dict]) -> list[dict]:
    by_day: dict[str, dict[str, int]] = {}
    for slot in slots:
        start_at = slot.get("startAt") if isinstance(slot, dict) else None
        if not isinstance(start_at, str):
            continue
        try:
            local_dt = _to_local(datetime.fromisoformat(start_at))
        except ValueError:
            continue
        day = local_dt.date().isoformat()
        period = _classify_period(local_dt)
        by_day.setdefault(day, {})
        by_day[day][period] = by_day[day].get(period, 0) + 1

    return [
        {"date": day, "periods": periods}
        for day, periods in sorted(by_day.items())
    ]

SEARCH_SERVICES_TOOL = {
    "type": "function",
    "function": {
        "name": "search_services",
        "description": (
            "Lista ou busca serviços disponíveis no sistema de agendamento, "
            "podendo filtrar pelo nome do serviço e/ou pelo nome do profissional."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "service_name": {
                    "type": "string",
                    "description": (
                        "Palavra-chave do serviço desejado (ex: 'corte', 'barba'). "
                        "Omita ou deixe vazio para não filtrar por serviço."
                    ),
                },
                "professional_name": {
                    "type": "string",
                    "description": (
                        "Nome do profissional desejado (ex: 'João', 'Maria'). "
                        "Omita ou deixe vazio para não filtrar por profissional."
                    ),
                },
            },
            "required": [],
        },
    },
}

GET_AVAILABLE_SLOTS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_available_slots",
        "description": (
            "Consulta os dias e horários livres de um profissional para um serviço. "
            "Sem 'period', retorna um resumo dos dias e turnos (manhã, tarde, noite) disponíveis. "
            "Com 'period', retorna os horários exatos daquele turno."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "professional_id": {
                    "type": "string",
                    "description": "UUID do profissional retornado por search_services.",
                },
                "service_id": {
                    "type": "string",
                    "description": "UUID do serviço retornado por search_services.",
                },
                "period": {
                    "type": "string",
                    "enum": ["manha", "tarde", "noite"],
                    "description": (
                        "Turno desejado pelo cliente ('manha', 'tarde' ou 'noite'). "
                        "Omita na primeira consulta para descobrir quais turnos existem."
                    ),
                },
                "date": {
                    "type": "string",
                    "description": "Data específica no formato YYYY-MM-DD (opcional).",
                },
            },
            "required": ["professional_id", "service_id"],
        },
    },
}

PREPARE_APPOINTMENT_TOOL = {
    "type": "function",
    "function": {
        "name": "prepare_appointment",
        "description": (
            "Seleciona e salva o serviço, profissional e horário escolhidos pelo usuário "
            "para aguardar confirmação. NÃO cria o agendamento ainda. "
            "Use sempre que o usuário escolher um dia e horário."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "professional_id": {
                    "type": "string",
                    "description": "UUID do profissional retornado por search_services.",
                },
                "service_id": {
                    "type": "string",
                    "description": "UUID do serviço retornado por search_services.",
                },
                "start_at": {
                    "type": "string",
                    "description": (
                        "Data e hora exata de início no formato ISO 8601 "
                        "(campo startAt retornado por get_available_slots, ex: '2026-12-01T13:00:00.000Z')."
                    ),
                },
                "client_id": {
                    "type": "string",
                    "description": "UUID do cliente (opcional se já configurado no backend).",
                },
            },
            "required": ["professional_id", "service_id", "start_at"],
        },
    },
}

CONFIRM_APPOINTMENT_TOOL = {
    "type": "function",
    "function": {
        "name": "confirm_appointment",
        "description": (
            "Efetiva a criação do agendamento previamente salvo com prepare_appointment. "
            "Só pode ser chamada em um turno seguinte, APÓS o usuário confirmar explicitamente o resumo."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
}

TOOLS = [
    SEARCH_SERVICES_TOOL,
    GET_AVAILABLE_SLOTS_TOOL,
    PREPARE_APPOINTMENT_TOOL,
    CONFIRM_APPOINTMENT_TOOL,
]


async def execute_tool_call(
    name: str,
    args: dict,
    http: httpx.AsyncClient,
    session: SessionData,
    current_turn: int,
    auth_header: str | None = None,
) -> list | dict:
    booking = session.booking

    if name == "search_services":
        service_name = (args.get("service_name") or "").strip()
        professional_name = (args.get("professional_name") or "").strip()
        print(
            "[TOOL] search_services chamado com "
            f"service_name={service_name!r}, professional_name={professional_name!r}"
        )

        data = await fetch_services(http)
        if isinstance(data, list):
            compact_list = [_compact_service(item) for item in data]
            if service_name or professional_name:
                return [
                    item
                    for item in compact_list
                    if (not service_name or service_name.lower() in str(item).lower())
                    and (
                        not professional_name
                        or professional_name.lower() in str(item).lower()
                    )
                ]
            return compact_list
        return data

    if name == "get_available_slots":
        professional_id = (args.get("professional_id") or "").strip()
        service_id = (args.get("service_id") or "").strip()
        period = _normalize_period(args.get("period") or "")
        date_filter = (args.get("date") or "").strip()
        print(
            "[TOOL] get_available_slots chamado com "
            f"professional_id={professional_id!r}, service_id={service_id!r}, "
            f"period={period!r}, date={date_filter!r}"
        )

        if not professional_id or not service_id:
            return {"error": "professional_id e service_id são obrigatórios."}

        booking.professional_id = professional_id
        booking.service_id = service_id
        try:
            slots = await fetch_available_slots(
                http,
                professional_id=professional_id,
                service_id=service_id,
            )
        except HTTPException as exc:
            return {"error": exc.detail}

        if not isinstance(slots, list) or not slots:
            return slots

        filtered = []
        for slot in slots:
            start_at = slot.get("startAt") if isinstance(slot, dict) else None
            if not isinstance(start_at, str):
                continue
            try:
                local_dt = _to_local(datetime.fromisoformat(start_at))
            except ValueError:
                continue
            if date_filter and local_dt.date().isoformat() != date_filter:
                continue
            if period and _classify_period(local_dt) != period:
                continue
            filtered.append(
                {
                    **slot,
                    "localDate": local_dt.date().isoformat(),
                    "localTime": local_dt.strftime("%H:%M"),
                }
            )

        # Sem turno escolhido e com muitos horários: devolve resumo por dia/turno
        if not period and len(filtered) > 3:
            return {
                "summary_by_day": _summarize_slots_by_period(filtered),
                "message": (
                    "Há muitos horários livres. Informe de forma breve os dias e turnos "
                    "disponíveis (manhã, tarde ou noite) e pergunte qual turno o cliente prefere."
                ),
            }

        return filtered

    if name == "prepare_appointment":
        client_id = (
            booking.client_id
            or settings.DEFAULT_CLIENT_ID
            or (args.get("client_id") or "").strip()
        )
        professional_id = (
            args.get("professional_id") or booking.professional_id or ""
        ).strip()
        service_id = (args.get("service_id") or booking.service_id or "").strip()
        start_at = (args.get("start_at") or "").strip()
        print(
            "[TOOL] prepare_appointment chamado com "
            f"professional_id={professional_id!r}, service_id={service_id!r}, "
            f"start_at={start_at!r}"
        )

        if not all([professional_id, service_id, start_at]):
            return {"error": "professional_id, service_id e start_at são obrigatórios."}

        booking.client_id = client_id or booking.client_id
        booking.professional_id = professional_id
        booking.service_id = service_id
        booking.start_at = start_at
        booking.awaiting_confirmation = True
        booking.prepared_at_turn = current_turn
        return {
            "status": "awaiting_confirmation",
            "message": (
                "Seleção salva. Apresente o resumo ao usuário e aguarde "
                "a confirmação explícita antes de chamar confirm_appointment."
            ),
            "booking": {
                "professional_id": professional_id,
                "service_id": service_id,
                "start_at": start_at,
            },
        }

    if name == "confirm_appointment":
        print(
            "[TOOL] confirm_appointment chamado "
            f"(turn={current_turn}, prepared_at_turn={booking.prepared_at_turn})"
        )
        if not booking.awaiting_confirmation or not all(
            [booking.professional_id, booking.service_id, booking.start_at]
        ):
            return {
                "error": (
                    "Nenhum agendamento pendente de confirmação. "
                    "Use prepare_appointment primeiro e peça confirmação ao usuário."
                )
            }

        if (
            booking.prepared_at_turn is None
            or current_turn <= booking.prepared_at_turn
        ):
            return {
                "error": (
                    "Confirmação explícita necessária: aguarde o usuário confirmar "
                    "em uma nova mensagem antes de chamar confirm_appointment."
                )
            }

        client_id = booking.client_id or settings.DEFAULT_CLIENT_ID
        if not client_id:
            return {
                "error": (
                    "client_id não informado. Peça o identificador do cliente "
                    "ou configure DEFAULT_CLIENT_ID."
                )
            }

        try:
            created = await create_appointment(
                http,
                client_id=client_id,
                professional_id=booking.professional_id,
                service_id=booking.service_id,
                start_at=booking.start_at,
                auth_header=auth_header,
            )
            if isinstance(created, dict) and isinstance(created.get("id"), str):
                session.last_appointment_id = created["id"]
            session.booking = BookingState(client_id=booking.client_id)
            return created
        except SlotUnavailableError:
            booking.start_at = None
            booking.awaiting_confirmation = False
            booking.prepared_at_turn = None
            try:
                updated_slots = await fetch_available_slots(
                    http,
                    professional_id=booking.professional_id,
                    service_id=booking.service_id,
                )
            except HTTPException:
                updated_slots = []
            return {
                "error": "slot_unavailable",
                "message": (
                    "Esse horário acabou de ficar indisponível. "
                    "Avise o usuário e ofereça os novos horários disponíveis."
                ),
                "available_slots": updated_slots,
            }
        except HTTPException as exc:
            return {"error": exc.detail}

    return {"error": f"Ferramenta desconhecida: {name}"}
