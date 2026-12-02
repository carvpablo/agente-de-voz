from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        extra="ignore",  # Ignora variáveis do .env que não estejam listadas aqui
    )

    # Sem valor padrão = obrigatória (dá erro ao iniciar se faltar no .env)
    NODE_API_URL: str
    GROQ_API_KEY: str
    # Com valor padrão = opcional (usa o padrão se não estiver no .env)
    GROQ_MODEL: str = "qwen/qwen3.8-27b"
    NODE_API_TOKEN: str | None = None
    DEFAULT_CLIENT_ID: str | None = None
    ELEVEN_API_KEY: str | None = None
    ELEVEN_VOICE_ID: str | None = None
    CARTESIA_VOICE_ID: str = "6a16c1f4-462b-44de-998d-ccdaa4125a0a"
    http_timeout: float = 10.0


settings = Settings()
