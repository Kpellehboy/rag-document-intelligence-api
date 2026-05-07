from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration settings loaded from environment variables.
    """

    ANTHROPIC_API_KEY: str

    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    TOP_K_CHUNKS: int = 3
    MAX_FILE_SIZE_MB: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    Return cached application settings instance.
    """
    return Settings()