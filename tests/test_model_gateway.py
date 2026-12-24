from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest
import respx
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.sdk.trace import TracerProvider

from inagecas_shared.config import get_settings
from inagecas_shared.model_gateway import ModelGateway

_CHAT_REPLY = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 0,
    "model": "chat",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def tracing() -> Iterator[TracerProvider]:
    """Instrument httpx the way ``telemetry.instrument_app`` does, for one test."""
    provider = TracerProvider()
    instrumentor = HTTPXClientInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        yield provider
    finally:
        instrumentor.uninstrument()


@respx.mock
async def test_model_calls_carry_the_request_trace_to_the_gateway(tracing: TracerProvider):
    settings = get_settings().model_copy(update={"model_gateway_url": "http://gateway.test"})
    route = respx.post("http://gateway.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_REPLY)
    )
    gateway = ModelGateway(settings)
    try:
        with tracing.get_tracer("test").start_as_current_span("request") as span:
            reply = await gateway.chat(
                [{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=8
            )
    finally:
        await gateway.aclose()

    assert reply == "ok"
    trace_id = format(span.get_span_context().trace_id, "032x")
    assert trace_id in route.calls.last.request.headers["traceparent"]
