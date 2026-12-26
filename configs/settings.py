from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # provider configurations
    cloudflare_account_id: str | None = None
    cloudflare_api_key: str | None = None
    cloudflare_model: str | None = None
    cloudflare_max_token_output: int | None = None
    cloudflare_temperature: float | None = None
    
    # pre-defined prompt paths
    general_agent_prompt_path: Path = BASE_DIR / "prompts" / "general-agent.md"

    # MCP server variable configurations
    zapier_url: str | None = None
    zapier_token: str | None = None
  
settings = Settings()
