from datetime import UTC, datetime

import httpx
from config import settings
from fastapi import HTTPException
from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    RunContext,
    function_tool,
    inference,
    metrics,
)
from livekit.agents.beta.tools import EndCallTool
from livekit.plugins import groq
from services.booking_api import save_livekit_session

from agent.orchestrator import build_system_prompt
from agent.state import SessionData
from agent.tools import execute_tool_call

# Preços de referência em USD para estimativa de custo por chamada
LLM_INPUT_USD_PER_1M = 0.40  # openai/gpt-4.1-mini
LLM_OUTPUT_USD_PER_1M = 1.60  # openai/gpt-4.1-mini
TTS_USD_PER_1K_CHARS = 0.05  # cartesia/sonic-3
STT_USD_PER_HOUR = 0.04  # whisper-large-v3-turbo (Groq)


def _extract_transcript(history_dict: dict) -> list[dict[str, str]]:
    transcript: list[dict[str, str]] = []
    for item in history_dict.get("items", []):
        if item.get("type") != "message":
            continue
        role = item.get("role")
        if role not in ("user", "assistant"):
            continue
        raw_content = item.get("content")
        if isinstance(raw_content, list):
            text = " ".join(
                part.strip()
                for part in raw_content
                if isinstance(part, str) and part.strip()
            )
        elif isinstance(raw_content, str):
            text = raw_content.strip()
        else:
            text = ""
        if text:
            transcript.append({"role": role, "content": text})
    return transcript


def _aggregate_usage(usages: list[metrics.ModelUsage]) -> dict[str, int | float]:
    llm_input_tokens = 0
    llm_output_tokens = 0
    tts_characters = 0
    stt_audio_seconds = 0.0

    for item in usages:
        if isinstance(item, metrics.LLMModelUsage):
            llm_input_tokens += item.input_tokens
            llm_output_tokens += item.output_tokens
        elif isinstance(item, metrics.TTSModelUsage):
            tts_characters += item.characters_count
        elif isinstance(item, metrics.STTModelUsage):
            stt_audio_seconds += item.audio_duration

    return {
        "llmInputTokens": llm_input_tokens,
        "llmOutputTokens": llm_output_tokens,
        "ttsCharacters": tts_characters,
        "sttAudioSeconds": round(stt_audio_seconds, 2),
    }


def _estimate_cost_usd(usage: dict[str, int | float]) -> float:
    llm_cost = (
        (usage["llmInputTokens"] / 1_000_000) * LLM_INPUT_USD_PER_1M
        + (usage["llmOutputTokens"] / 1_000_000) * LLM_OUTPUT_USD_PER_1M
    )
    tts_cost = (usage["ttsCharacters"] / 1_000) * TTS_USD_PER_1K_CHARS
    stt_cost = (usage["sttAudioSeconds"] / 3_600) * STT_USD_PER_HOUR
    return round(llm_cost + tts_cost + stt_cost, 6)


class BookingVoiceAgent(Agent):
    def __init__(self, http_client: httpx.AsyncClient) -> None:
        super().__init__(
            instructions=(
                f"{build_system_prompt()} "
                "Como você está falando por voz, responda em frases curtas e naturais, "
                "sem markdown, sem listas com hífen e sem repetir a mesma pergunta. "
                "Após confirmar um agendamento com sucesso, pergunte se o cliente precisa "
                "de mais alguma coisa. Só chame end_call quando o cliente disser que não "
                "precisa de mais nada ou se despedir."
            ),
            tools=[
                EndCallTool(
                    delete_room=True,
                    ignore_on_enter=True,
                    extra_description=(
                        "Chame apenas depois que o cliente responder que não precisa "
                        "de mais nada ou se despedir."
                    ),
                    end_instructions="Despeça-se educadamente em português de forma breve.",
                )
            ],
        )
        self.http_client = http_client
        self.booking_session = SessionData(messages=[])
        self.auth_header = (
            f"Bearer {settings.NODE_API_TOKEN}" if settings.NODE_API_TOKEN else None
        )

    @function_tool()
    async def search_services(
        self,
        context: RunContext,
        service_name: str = "",
        professional_name: str = "",
    ):
        """Lista ou busca serviços disponíveis, filtrando por serviço e/ou profissional."""
        return await execute_tool_call(
            name="search_services",
            args={
                "service_name": service_name,
                "professional_name": professional_name,
            },
            http=self.http_client,
            session=self.booking_session,
            current_turn=self.booking_session.turn,
            auth_header=self.auth_header,
        )

    @function_tool()
    async def get_available_slots(
        self,
        context: RunContext,
        professional_id: str,
        service_id: str,
        period: str = "",
        date: str = "",
    ):
        """Consulta dias e horários futuros livres. Sem period, retorna resumo por dia e turno (manha, tarde, noite). Com period ('manha', 'tarde' ou 'noite'), retorna os horários daquele turno."""
        return await execute_tool_call(
            name="get_available_slots",
            args={
                "professional_id": professional_id,
                "service_id": service_id,
                "period": period,
                "date": date,
            },
            http=self.http_client,
            session=self.booking_session,
            current_turn=self.booking_session.turn,
            auth_header=self.auth_header,
        )

    @function_tool()
    async def prepare_appointment(
        self,
        context: RunContext,
        professional_id: str,
        service_id: str,
        start_at: str,
        client_id: str = "",
    ):
        """Salva serviço, profissional e horário (ISO 8601 startAt) escolhidos para aguardar confirmação do usuário. Não cria o agendamento ainda."""
        return await execute_tool_call(
            name="prepare_appointment",
            args={
                "professional_id": professional_id,
                "service_id": service_id,
                "start_at": start_at,
                "client_id": client_id,
            },
            http=self.http_client,
            session=self.booking_session,
            current_turn=self.booking_session.turn,
            auth_header=self.auth_header,
        )

    @function_tool()
    async def confirm_appointment(self, context: RunContext):
        """Efetiva o agendamento salvo em prepare_appointment após o usuário confirmar explicitamente."""
        return await execute_tool_call(
            name="confirm_appointment",
            args={},
            http=self.http_client,
            session=self.booking_session,
            current_turn=self.booking_session.turn,
            auth_header=self.auth_header,
        )


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    http_client = httpx.AsyncClient(timeout=settings.http_timeout)
    started_at = datetime.now(UTC)
    usage_collector = metrics.ModelUsageCollector()

    agent = BookingVoiceAgent(http_client=http_client)

    session = AgentSession(
        llm=inference.LLM(model="openai/gpt-4.1-mini"),
        stt=groq.STT(
            model="whisper-large-v3-turbo",
            language="pt",
            api_key=settings.GROQ_API_KEY,
        ),
        tts=inference.TTS(
            model="cartesia/sonic-3",
            voice=settings.CARTESIA_VOICE_ID,
            language="pt",
        ),
    )

    @session.on("user_input_transcribed")
    def _on_user_input(ev):
        if getattr(ev, "is_final", True):
            agent.booking_session.turn += 1

    @session.on("metrics_collected")
    def _on_metrics(ev):
        usage_collector.collect(ev.metrics)

    async def save_conversation_and_close():
        ended_at = datetime.now(UTC)
        usage = _aggregate_usage(usage_collector.flatten())
        payload = {
            "roomName": ctx.room.name,
            "clientId": agent.booking_session.booking.client_id
            or settings.DEFAULT_CLIENT_ID,
            "appointmentId": agent.booking_session.last_appointment_id,
            "startedAt": started_at.isoformat(),
            "endedAt": ended_at.isoformat(),
            "durationSeconds": round((ended_at - started_at).total_seconds(), 2),
            "transcript": _extract_transcript(session.history.to_dict()),
            "usage": usage,
            "estimatedCostUsd": _estimate_cost_usd(usage),
        }
        try:
            await save_livekit_session(
                http_client,
                payload=payload,
                auth_header=agent.auth_header,
            )
            print(f"[SESSION] Conversa salva em /livekit/sessions (room={ctx.room.name})")
        except (HTTPException, httpx.HTTPError, ValueError) as exc:
            print(f"[WARN] Falha ao salvar conversa em /livekit/sessions: {exc}")
        finally:
            await http_client.aclose()

    ctx.add_shutdown_callback(save_conversation_and_close)

    await session.start(room=ctx.room, agent=agent)
    await session.generate_reply(
        instructions="Cumprimente o usuário em português de forma breve e pergunte como pode ajudar no agendamento."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
