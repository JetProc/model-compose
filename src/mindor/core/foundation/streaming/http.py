from __future__ import annotations
from typing import TYPE_CHECKING

from typing import Optional
from collections.abc import AsyncIterator
from .resources import StreamResource

if TYPE_CHECKING:
    import aiohttp

class HttpStreamResource(StreamResource):
    def __init__(
        self,
        response: aiohttp.ClientResponse,
        content_type: Optional[str] = None,
        filename: Optional[str] = None
    ):
        super().__init__(content_type, filename, size=self._parse_content_length(response))

        self.response: aiohttp.ClientResponse = response
        self.stream: aiohttp.StreamReader = response.content

    async def close(self) -> None:
        if self.response is not None:
            self.response.close()
        self.response = None
        self.stream = None

    async def _iterate_stream(self) -> AsyncIterator[bytes]:
        _, buffer_size = self.stream.get_read_buffer_limits()
        chunk_size = buffer_size or 65536

        while not self.stream.at_eof():
            chunk = await self.stream.read(chunk_size)
            if not chunk:
                break
            yield chunk

    @staticmethod
    def _parse_content_length(response: aiohttp.ClientResponse) -> Optional[int]:
        # Only trust Content-Length when the body is delivered as-is; chunked
        # or compressed responses report the encoded length, which won't match
        # what we write to disk.
        if response.headers.get("Transfer-Encoding", "").lower() == "chunked":
            return None
        if response.headers.get("Content-Encoding"):
            return None
        try:
            return int(response.headers["Content-Length"])
        except (KeyError, ValueError):
            return None

class HttpEventStreamResource(StreamResource):
    def __init__(self, response: aiohttp.ClientResponse):
        super().__init__(None, None)

        self.source: HttpStreamResource = HttpStreamResource(response)

    async def close(self) -> None:
        await self.source.close()

    async def _iterate_stream(self) -> AsyncIterator[bytes]:
        pending = bytearray()
        parts = []
        after_cr = False

        async for chunk in self.source:
            # A trailing CR already ended its line. Only its optional LF is pending.
            if after_cr:
                chunk = chunk.removeprefix(b"\n")
            after_cr = chunk.endswith(b"\r")

            for line in chunk.splitlines(keepends=True):
                if not line.endswith((b"\r", b"\n")):
                    pending.extend(line)
                    continue

                line = line.rstrip(b"\r\n")
                if pending:
                    pending.extend(line)
                    line, pending = pending, bytearray()

                if not line:
                    if parts:
                        yield b"\n".join(parts)
                        parts.clear()
                elif line.startswith(b"data:"):
                    parts.append(line[6:] if line[5:6] == b" " else line[5:])
                elif line == b"data":
                    parts.append(b"")
