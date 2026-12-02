# Agente de Voz — Assistente de Agendamentos

Assistente conversacional de **voz e texto** para consulta de serviços, verificação de disponibilidade e criação de agendamentos integrado a uma API externa de agendamentos (Node.js).

Construído com **FastAPI**, **LiveKit Agents**, **Groq** e **Cartesia**.

---

## Funcionalidades

- **Busca de serviços e profissionais (`search_services`):** consulta a API externa filtrando por serviço e/ou profissional, com retorno compacto otimizado para LLMs.
- **Horários futuros agrupados por turno (`get_available_slots`):** filtra apenas horários no futuro convertidos para o horário de Brasília (`UTC-3`) e agrupa em turnos:
  - **Manhã:** antes das `13:00`
  - **Tarde:** `13:00` às `17:59`
  - **Noite:** `18:00` às `23:59`
- **Estado da conversa e do agendamento:** mantém histórico e estado estruturado (`BookingState`) por sessão.
- **Confirmação explícita travada em código (`prepare_appointment` + `confirm_appointment`):** o agendamento só é efetivado após resumo e confirmação do cliente em um turno seguinte.
- **Recuperação de conflito (`409`):** se o horário escolhido for ocupado antes da confirmação, o agente reconsulta automaticamente os slots livres e oferece novas opções.
- **Agente de voz em tempo real (LiveKit):** STT com Groq (`whisper-large-v3-turbo`), LLM via LiveKit Inference (`openai/gpt-4.1-mini`), TTS em português brasileiro com Cartesia (`cartesia/sonic-3`) e encerramento educado da chamada via `EndCallTool`.

---

## Estrutura do Projeto

```text
agente-de-voz/
├── app/
│   ├── main.py                  # Entrada FastAPI (lifespan e registro de routers)
│   ├── config.py                # Configurações e validação do .env (pydantic-settings)
│   ├── api/
│   │   ├── chat.py              # Rota POST /chat
│   │   └── system.py            # Rotas /health, /services e /test-groq
│   ├── agent/
│   │   ├── state.py             # BookingState e SessionData
│   │   ├── tools.py             # Schemas e executor compartilhado das tools
│   │   ├── orchestrator.py      # Prompt do sistema (com data/hora de Brasília) e loop do /chat
│   │   └── voice_agent.py       # Worker LiveKit Agents com voz + tools + EndCallTool
│   └── services/
│       └── booking_api.py       # Cliente HTTP assíncrono (httpx) para a API de agendamentos
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## Pré-requisitos

- **Docker Desktop** (recomendado para rodar o agente de voz, especialmente no Windows)
- **Python 3.14+** e **[uv](https://docs.astral.sh/uv/)** (para desenvolvimento local)
- Conta gratuita no **[LiveKit Cloud](https://cloud.livekit.io)** e na **[Groq](https://console.groq.com)**

---

## Configuração

1. Copie o arquivo de exemplo e preencha suas credenciais:

```powershell
cp .env.example .env
```

2. Principais variáveis no `.env`:

| Variável | Obrigatória | Descrição |
| --- | :---: | --- |
| `NODE_API_URL` | Sim | URL base da API de agendamentos (ex: `http://localhost:3000` ou produção) |
| `NODE_API_TOKEN` | Não* | Token JWT para rotas protegidas (`POST /appointments`), se não enviado via header |
| `DEFAULT_CLIENT_ID` | Não* | UUID padrão do cliente para testes |
| `GROQ_API_KEY` | Sim | Chave da API Groq (usada no `/chat` e no STT do agente de voz) |
| `GROQ_MODEL` | Não | Modelo usado no `/chat` (padrão: `openai/gpt-oss-120b`) |
| `LIVEKIT_URL` | Sim (voz) | WebSocket URL do projeto no LiveKit Cloud |
| `LIVEKIT_API_KEY` | Sim (voz) | API Key do LiveKit Cloud |
| `LIVEKIT_API_SECRET` | Sim (voz) | API Secret do LiveKit Cloud |
| `CARTESIA_VOICE_ID` | Não | UUID da voz Cartesia em pt-BR (padrão já configurado) |

*\*Necessárias para concluir `POST /appointments` caso não sejam informadas na requisição.*

---

## Como Executar

### Com Docker (recomendado)

Subir apenas o **agente de voz**:
```powershell
docker compose up --build voice-agent
```

Subir o **agente de voz** e a **API FastAPI** juntos:
```powershell
docker compose up --build
```

Depois de subir o `voice-agent`, acesse o **LiveKit Agents Playground** no painel do LiveKit Cloud (ou em https://agents-playground.livekit.io/), conecte no seu projeto e converse pelo microfone do navegador.

### Localmente com `uv` (API REST)

```powershell
uv sync
uv run python -m fastapi dev app/main.py
```

A documentação interativa (Swagger) ficará disponível em `http://localhost:8000/docs`.

---

## Endpoints da API REST

| Método | Rota | Descrição |
| --- | --- | --- |
| `GET` | `/health` | Verifica se o servidor está no ar |
| `GET` | `/services` | Lista os serviços direto da API externa |
| `GET` | `/test-groq` | Testa a conexão com o modelo da Groq |
| `POST` | `/chat` | Conversa por texto com o agente (com histórico por `session_id`) |

Exemplo de requisição para `POST /chat`:

```json
{
  "message": "Quero agendar um corte de cabelo",
  "session_id": "sessao-1",
  "client_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6"
}
```

*(Opcionalmente, envie o header `Authorization: Bearer <seu-jwt>` para autenticação no `POST /appointments`.)*
