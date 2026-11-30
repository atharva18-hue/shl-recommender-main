from pydantic import BaseModel, Field, field_validator
from typing import Literal

# Payload guards: a single giant message (or a giant history) would be
# passed straight to the LLM — expensive, slow, and an easy abuse vector.
# The 8-user-turn conversation policy in app/main.py is untouched; these
# caps only reject absurd payloads with a clean 422.
MAX_MESSAGE_CHARS = 4_000
MAX_MESSAGES = 25


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=MAX_MESSAGE_CHARS)

    @field_validator("content")
    @classmethod
    def _content_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=MAX_MESSAGES)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False


class HealthResponse(BaseModel):
    status: str
