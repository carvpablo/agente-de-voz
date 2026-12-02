import httpx
from config import settings
from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    RunContext,
    function_tool,
    inference,
)
from livekit.agents.beta.tools import EndCallTool
from livekit.plugins import groq

from agent.orchestrator import build_system_prompt
from agent.state import SessionData
from agent.tools import execute_tool_call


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
    ctx.add_shutdown_callback(http_client.aclose)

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

    await session.start(room=ctx.room, agent=agent)
    await session.generate_reply(
        instructions="Cumprimente o usuário em português de forma breve e pergunte como pode ajudar no agendamento."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
