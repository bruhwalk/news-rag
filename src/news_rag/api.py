"""HTTP interface for the local news RAG."""

import logging
from contextlib import ExitStack, asynccontextmanager

from fastapi import FastAPI, HTTPException, Response

from .llm import ChatClient
from .rag import LOGGER, RAG, Ask, AskRequest, RAGError


def create_app(rag: RAG | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Uvicorn configures its own loggers, leaving application INFO logs silent.
        if rag is None and not LOGGER.hasHandlers():
            LOGGER.addHandler(logging.StreamHandler())
            LOGGER.setLevel(logging.INFO)
        app.state.rag = rag if rag is not None else RAG.from_env()
        with ExitStack() as stack:
            if isinstance(app.state.rag, RAG):
                stack.enter_context(app.state.rag.serving_index())
            app.state.rag.warmup()
            generator = getattr(app.state.rag, "generator", None)
            if isinstance(generator, ChatClient):
                stack.enter_context(generator.openrouter_pool())
            yield

    app = FastAPI(title="News RAG", lifespan=lifespan)

    @app.get("/health")
    def health(response: Response):
        result = app.state.rag.health()
        if not result["ready"]:
            response.status_code = 503
        return result

    @app.post("/ask")
    def ask(request: AskRequest, response: Response):
        metrics = {}

        def headers():
            return {
                "X-Request-ID": metrics["request_id"],
                "X-Generation-Attempted": "1" if metrics["generation_attempted"] else "0",
            }

        try:
            result = app.state.rag.ask(
                Ask(question=request.question, as_of=request.as_of, period=request.period),
                metrics=metrics,
            )
        except RAGError as error:
            raise HTTPException(
                status_code=error.status_code, detail=str(error), headers=headers()
            ) from error
        response.headers.update(headers())
        return result

    return app


app = create_app()
