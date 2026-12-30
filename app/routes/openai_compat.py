"""Backward-compatible re-export of the standalone OpenAI-compatible server in ``micro_llm.openai_server``."""

from micro_llm.openai_server import (
    MODEL_ALIASES,
    ChatCompletionRequest,
    ChatMessage,
    CompletionRequest,
    create_openai_app,
    main,
    router,
)

__all__ = [
    "MODEL_ALIASES",
    "ChatMessage",
    "ChatCompletionRequest",
    "CompletionRequest",
    "create_openai_app",
    "main",
    "router",
]

if __name__ == "__main__":
    raise SystemExit(main())
