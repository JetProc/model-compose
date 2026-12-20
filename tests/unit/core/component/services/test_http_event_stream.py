from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mindor.core.component.context import ComponentActionContext
from mindor.core.component.services.http_client import HttpClientAction
from mindor.core.foundation.streaming.http import HttpEventStreamResource
from mindor.dsl.schema.action.impl.http_client import HttpClientActionConfig
from tests.async_helpers import make_mock_action_owner


@pytest.fixture
def anyio_backend():
    return "asyncio"


class ChunkReader:
    def __init__(self, chunks):
        self.chunks = deque(chunks)

    def get_read_buffer_limits(self):
        return 0, 65536

    def at_eof(self):
        return not self.chunks

    async def read(self, size):
        return self.chunks.popleft()


def _events(chunks):
    return HttpEventStreamResource(SimpleNamespace(headers={}, content=ChunkReader(chunks), close=Mock()))


@pytest.mark.anyio
@pytest.mark.parametrize("ending", [b"\r\n", b"\n", b"\r"])
async def test_event_boundaries(ending):
    token = "안녕🙂".encode()
    wire = ending.join([
        b": comment", b"", b"", b"event: delta", b"data:" + token, b": ignored",
        b"data:  next", b"data", b"", b"data:", b"", b"data", b"", b"data: incomplete", b"",
    ])
    expected = [token + b"\n next\n", b"", b""]

    for i in range(1, len(wire)):
        assert [item async for item in _events([wire[:i], wire[i:]])] == expected, i
    assert [item async for item in _events(bytes([b]) for b in wire)] == expected


@pytest.mark.anyio
async def test_long_fragmented_line():
    fragment = b"x" * 257
    chunks = [b"data: "] + [fragment] * 4096 + [b"\r", b"\ndata: tail\r\n\r"]
    events = _events(chunks)
    assert [item async for item in events] == [fragment * 4096 + b"\ntail"]


@pytest.mark.anyio
async def test_mixed_endings_dispatch_before_next_read():
    events = _events([b"data: first\r\n\r", b"\ndata: second\n\r\rdata: lost"])
    iterator = aiter(events)
    assert await anext(iterator) == b"first"
    assert len(events.source.stream.chunks) == 1
    assert [item async for item in iterator] == [b"second"]


@pytest.mark.anyio
@pytest.mark.parametrize("output, payload", [
    ("${response[].choices[0].delta.content}", b'{"choices":[{"delta":{"content":"%s"}}]}'),
    ("${response[].delta.text}", b'{"type":"content_block_delta","delta":{"type":"text_delta","text":"%s"}}'),
], ids=["openai", "anthropic"])
async def test_json_action_preserves_split_deltas(output, payload):
    chunks = [b"data: " + payload % b"A" + b"\r\n\r", b"\ndata: " + payload % b"B" + b"\r\n\r\n"]
    client = SimpleNamespace(request=AsyncMock(return_value=_events(chunks)))
    config = HttpClientActionConfig(path="/events", method="POST", stream_format="json", output=output)
    action = HttpClientAction(make_mock_action_owner(), config, client)

    stream = await action.run(ComponentActionContext("test", {}))
    assert [item async for item in stream] == ["A", "B"]
