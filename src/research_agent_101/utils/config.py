"""Configuration management for the research agent system."""

import os
from typing import Optional

import httpx
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def https_endpoint(value: str | None) -> str | None:
    """Allow only explicit HTTPS base URLs, with an optional path prefix."""
    if not value or not value.strip():
        return None
    try:
        url = httpx.URL(value.strip())
    except httpx.InvalidURL:
        raise ValueError("Invalid HTTPS endpoint") from None
    if url.scheme != "https" or not url.host or url.userinfo or "?" in value or "#" in value:
        raise ValueError("Expected an HTTPS base URL without credentials, query or fragment")
    return str(url).rstrip("/")


def anthropic_endpoint() -> str:
    """Validate the SDK's environment override before passing it to either client."""
    return https_endpoint(os.getenv("ANTHROPIC_BASE_URL")) or "https://api.anthropic.com"


class Config(BaseSettings):
    """Application configuration loaded from environment variables.

    This class loads configuration from environment variables. It will
    automatically load from .env file if present, but can also be
    instantiated directly with values for testing.
    """

    anthropic_api_key: str = Field(..., alias="ANTHROPIC_API_KEY")
    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")
    searxng_url: str | None = Field(default=None, alias="SEARXNG_URL")
    default_model: str = Field(
        default="claude-3-5-sonnet-20241022", alias="DEFAULT_MODEL"
    )
    max_tokens: int = Field(default=4096, alias="MAX_TOKENS")
    temperature: float = Field(default=0.7, alias="TEMPERATURE")
    max_iterations: int = Field(default=10, alias="MAX_ITERATIONS")
    timeout_seconds: int = Field(default=300, alias="TIMEOUT_SECONDS")
    verify_ssl: bool = Field(default=True, alias="VERIFY_SSL")

    _validate_endpoint = field_validator("searxng_url")(https_endpoint)

    @field_validator("verify_ssl")
    @classmethod
    def require_tls(cls, value: bool) -> bool:
        if not value:
            raise ValueError("TLS verification cannot be disabled")
        return value

    @field_validator("anthropic_api_key")
    @classmethod
    def validate_anthropic_api_key_not_empty(cls, v: str) -> str:
        """Validate that anthropic_api_key is not empty."""
        if not v or not v.strip():
            raise ValueError("anthropic_api_key cannot be empty")
        return v

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        populate_by_name=True,  # Allow both field names and aliases
        extra="ignore",  # Ignore extra fields during validation
    )
