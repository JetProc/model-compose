from __future__ import annotations
from typing import TYPE_CHECKING

from typing import Union, Optional, Dict, List, Tuple, Callable, Any
from collections.abc import AsyncIterator
from mindor.dsl.schema.listener import HttpCallbackListenerConfig, HttpCallbackConfig
from mindor.core.utils.transport.http_request import parse_request_body, parse_options_header
from mindor.core.utils.uvicorn import create_uvicorn_server
from mindor.core.foundation.variable.renderer import VariableRenderer
from mindor.core.foundation.variable.scalar import ScalarValueRenderer, ScalarT, ScalarCaster
from mindor.core.foundation.variable.time import parse_time
from ..base import ListenerService, ListenerType, register_listener
from threading import Lock
import asyncio, math, re

if TYPE_CHECKING:
    from mindor.core.component.context import ComponentActionContext
    from fastapi import FastAPI, APIRouter, Request
    from fastapi.responses import Response
    import uvicorn

class HttpCallbackContext:
    def __init__(
        self,
        body: Optional[Any],
        query: Optional[Dict[str, str]],
        bulk: bool,
        item: Optional[str]
    ):
        self.body: Optional[Any] = body
        self.query: Optional[Dict[str, str]] = query
        self.bulk: bool = bulk
        self.item: Optional[str] = item
        self.renderer: VariableRenderer = VariableRenderer(self._resolve_source)

    async def items(self) -> AsyncIterator["HttpCallbackContext"]:
        for item in await self._items():
            yield HttpCallbackContext(item, self.query, False, None)

    async def render_variable(self, value: str) -> Any:
        return await self.renderer.render(value)

    async def render_scalar(
        self,
        value: Any,
        caster: ScalarCaster,
        default: Optional[ScalarT] = None,
    ) -> Optional[ScalarT]:
        return await ScalarValueRenderer().render(await self.render_variable(value), caster, default)

    async def _items(self) -> List[Any]:
        item = await self.renderer.render(self.item) if self.item else self.body

        if self.bulk:
            if not isinstance(item, list):
               raise TypeError("Expected a list because 'bulk' is true, but got a non-list")
            return item

        return [ item ]

    async def _resolve_source(self, key: str, index: Optional[int], scope: Optional[str]) -> Any:
        if key == "body" or key == "item":
            return self.body

        if key == "query":
            return self.query

        raise KeyError(f"Unknown source: {key}")

@register_listener(ListenerType.HTTP_CALLBACK)
class HttpCallbackListener(ListenerService):
    _pending_futures: Dict[str, asyncio.Future] = {}
    _pending_futures_lock: Lock = Lock()

    def __init__(self, id: str, config: HttpCallbackListenerConfig, daemon: bool):
        super().__init__(id, config, daemon)

        self.server: Optional[uvicorn.Server] = None
        self.app: Optional[FastAPI] = None
        self.router: Optional[APIRouter] = None

    def _get_setup_requirements(self) -> Optional[List[Union[str, Tuple[str, List[str]]]]]:
        return [
            *(super()._get_setup_requirements() or []),
            "fastapi",
            "uvicorn"
        ]

    async def _setup(self) -> None:
        from fastapi import FastAPI, APIRouter, Request

        # FastAPI resolves postponed handler annotations in the module globals.
        globals()["Request"] = Request

        self.app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
        self.router = APIRouter()

        self._configure_routes()
        self.app.include_router(self.router, prefix=self.config.base_path or "")

    def _configure_routes(self) -> None:
        for callback in self.config.callbacks:
            self.router.add_api_route(
                path=callback.path,
                endpoint=self._make_callback_handler(callback),
                methods=[callback.method],
                name=f"callback_{callback.path.strip('/').replace('/', '_')}",
            )

    def _make_callback_handler(self, callback: HttpCallbackConfig) -> Callable:
        from fastapi.responses import Response

        async def _handler(request: Request) -> Response:
            content_type, _ = parse_options_header(request.headers, "Content-Type")
            body, query = await parse_request_body(request, content_type), dict(request.query_params)
            context = HttpCallbackContext(body, query, callback.bulk, callback.item)
            succeeded = await self._is_callback_succeeded(callback, context)

            if succeeded is None:
                return Response(status_code=200)

            async for item in context.items():
                callback_id = await item.render_variable(callback.identify_by) if callback.identify_by else "__callback__"
                future: asyncio.Future = self._get_pending_future(callback_id)

                if future is None or future.done():
                    continue

                result = item.body
                if succeeded and callback.result:
                    result = await item.render_variable(callback.result)

                # Rendering may have yielded to another delivery or waiter cleanup.
                if not self._remove_pending_future(callback_id, future) or future.done():
                    continue

                if succeeded:
                    future.set_result(result)
                else:
                    future.set_exception(RuntimeError(f"Task failed for '{callback_id}'"))

            return Response(status_code=200)

        return _handler

    async def _is_callback_succeeded(self, callback: HttpCallbackConfig, context: HttpCallbackContext) -> bool:
        status       = await context.render_variable(callback.status)
        success_when = await context.render_scalar(callback.success_when, str)
        fail_when    = await context.render_scalar(callback.fail_when, str)

        if isinstance(success_when, str):
            success_when = [ success_when ]

        if isinstance(fail_when, str):
            fail_when = [ fail_when ]

        if status:
            if status in (success_when or []):
                return True

            if status in (fail_when or []):
                return False

            return None

        return True

    async def _serve(self) -> None:
        self.server = create_uvicorn_server(
            self.app,
            host=self.config.host,
            port=self.config.port,
            log_level="info"
        )
        try:
            await self.server.serve()
        finally:
            self.server = None
 
    async def _shutdown(self) -> None:
        if self.server:
            self.server.should_exit = True

    def _get_pending_future(self, id: str) -> Optional[asyncio.Future]:
        with self._pending_futures_lock:
            return self._pending_futures.get(id)

    @classmethod
    def _remove_pending_future(cls, id: str, future: asyncio.Future) -> bool:
        with cls._pending_futures_lock:
            if cls._pending_futures.get(id) is not future:
                return False
            del cls._pending_futures[id]
            return True

    @classmethod
    def register_pending_future(cls, id: str, future: asyncio.Future) -> None:
        with cls._pending_futures_lock:
            current = cls._pending_futures.get(id)
            if current is not None and not current.done():
                raise RuntimeError(f"Already waiting for callback '{id}'")
            cls._pending_futures[id] = future

    @staticmethod
    async def _resolve_timeout(
        context: ComponentActionContext, timeout: Union[str, int, float]
    ) -> float:
        if isinstance(timeout, str):
            for source in re.findall(r"\$\{\s*([^\s.\[|}]+)", timeout):
                if source not in ("input", "context"):
                    raise ValueError("Callback completion.timeout only supports input and context expressions")

        def duration(value: Any) -> float:
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError
            if not isinstance(value, str):
                return float(value)

            seconds = parse_time(value)
            # timedelta rounds sub-microsecond durations to zero, which would disable expiry.
            if seconds == 0 and re.search(r"[1-9]", value.lower().split("e", 1)[0]):
                raise ValueError
            return seconds

        try:
            seconds = await context.render_scalar(timeout, duration)
        except (TypeError, ValueError, OverflowError, KeyError) as error:
            raise ValueError(f"Invalid callback completion.timeout: {timeout!r}") from error
        if not isinstance(seconds, float) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Callback completion.timeout must be a finite non-negative duration")
        return seconds

    @classmethod
    async def _wait_for_callback(cls, id: str, seconds: float) -> Any:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        timer = None

        def expire() -> None:
            if not future.done():
                future.set_exception(TimeoutError(f"Callback '{id}' timed out after {seconds}s"))

        cls.register_pending_future(id, future)
        try:
            if seconds:
                timer = loop.call_later(seconds, expire)
            return await future
        finally:
            if timer is not None:
                timer.cancel()
            cls._remove_pending_future(id, future)
            if not future.done():
                future.cancel()
