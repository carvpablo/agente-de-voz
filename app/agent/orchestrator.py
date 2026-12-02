import json
from datetime import datetime, timedelta, timezone

import httpx
from config import settings
from fastapi import HTTPException, status
from openai import APIError, AsyncOpenAI

from agent.state import SessionData
from agent.tools import TOOLS, execute_tool_call

BR_TZ = timezone(timedelta(hours=-3))
WEEKDAYS_PT = [
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
]

SYSTEM_PROMPT = (
    "Você é um assistente de agendamentos. "
    "1) Sempre que o usuário perguntar ou quiser marcar um serviço, ou perguntar sobre profissionais, "
    "use search_services primeiro. "
    "2) Quando encontrar um serviço compatível, chame get_available_slots sem o parâmetro period "
    "para ver os dias e turnos disponíveis (manhã, tarde ou noite). "
    "Se houver vários horários, informe apenas os dias e turnos disponíveis e pergunte qual turno "
    "o cliente prefere antes de listar horários específicos. "
    "3) Quando o cliente informar o turno (manhã, tarde ou noite), chame get_available_slots "
    "com period ('manha', 'tarde' ou 'noite') e apresente os horários de forma curta e natural, "
    "citando apenas o horário de início (ex: 'às 12h, 12h45 e 14h15'). "
    "4) Quando o usuário escolher um dia e horário, chame prepare_appointment para salvar a seleção, "
    "apresente um resumo claro (serviço, profissional, data e horário) e peça confirmação explícita. "
    "5) Só chame confirm_appointment depois que o usuário confirmar explicitamente na mensagem seguinte. "
    "6) Se um horário ficar indisponível na confirmação, informe o usuário e ofereça os novos horários livres."
)


def build_system_prompt() -> str:
    now = datetime.now(BR_TZ)
    weekday = WEEKDAYS_PT[now.weekday()]
    formatted = now.strftime("%d/%m/%Y %H:%M")
    return (
        f"Data e hora atual: {weekday}, {formatted} (horário de Brasília). "
        "Use esta data como referência exata para dizer 'hoje', 'amanhã' e dias da semana. "
        f"{SYSTEM_PROMPT}"
    )


def get_or_create_session(
    sessions: dict[str, SessionData], session_id: str
) -> SessionData:
    if session_id not in sessions:
        sessions[session_id] = SessionData(
            messages=[{"role": "system", "content": build_system_prompt()}]
        )
    return sessions[session_id]


async def run_agent_turn(
    groq: AsyncOpenAI,
    http: httpx.AsyncClient,
    session: SessionData,
    message: str,
    client_id: str | None = None,
    auth_header: str | None = None,
    max_tool_rounds: int = 4,
) -> str:
    session.turn += 1
    current_turn = session.turn
    messages = session.messages

    if client_id:
        session.booking.client_id = client_id

    messages.append({"role": "user", "content": message})

    try:
        for _ in range(max_tool_rounds):
            response = await groq.chat.completions.create(
                model=settings.GROQ_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                reply = msg.content or ""
                messages.append({"role": "assistant", "content": reply})
                return reply

            messages.append(msg.model_dump(exclude_none=True))

            for call in msg.tool_calls:
                args = json.loads(call.function.arguments or "{}")
                result = await execute_tool_call(
                    name=call.function.name,
                    args=args,
                    http=http,
                    session=session,
                    current_turn=current_turn,
                    auth_header=auth_header,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        # Limite de rodadas atingido: força resposta final em texto sem novas tools
        response = await groq.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
        )
        msg = response.choices[0].message
    except APIError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Erro ao chamar Groq: {exc.message}",
        )

    reply = msg.content or ""
    messages.append({"role": "assistant", "content": reply})
    return reply
