import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mindor.core.component.context import ComponentActionContext
from mindor.core.component.services.http_client import HttpClientAction, HttpClientActionConfig
from mindor.core.component.services.http_server import HttpServerAction, HttpServerActionConfig
from mindor.core.listener.services.http_callback import HttpCallbackContext, HttpCallbackListener
from mindor.core.workflow.job.base import Job
from mindor.dsl.schema.job.impl.common import JobRetryConfig, JobOnErrorConfig
from mindor.dsl.schema.listener import HttpCallbackListenerConfig

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def pending(monkeypatch):
    monkeypatch.setattr(HttpCallbackListener, "_pending_futures", {})
    return HttpCallbackListener._pending_futures


@pytest.fixture(params=[(HttpClientAction, HttpClientActionConfig), (HttpServerAction, HttpServerActionConfig)])
def action(request):
    service, schema = request.param

    def make(**options):
        config = schema(path="/submit", completion=dict(type="callback", **options))
        return service(None, config, AsyncMock(request=AsyncMock(return_value={})))

    return make


def context(limit="1ms"):
    return ComponentActionContext("run", {"limit": limit})


@pytest.mark.parametrize("timeout", [None, 0, "0s", "0e-5s", "5m", "${input.missing | 5m}"])
async def test_default_id(action, pending, timeout):
    instance = action(**({} if timeout is None else {"timeout": timeout}))
    assert instance.config.completion.timeout == (0 if timeout is None else timeout)
    task = asyncio.create_task(instance.run(context()))
    await asyncio.sleep(0)
    pending["__callback__"].set_result("done")
    assert await task == "done"
    assert not pending


@pytest.mark.parametrize("timeout", [1e-8, 0.001, "${input.limit}"])
async def test_timeout(action, pending, timeout):
    with pytest.raises(TimeoutError, match="missing"):
        await asyncio.wait_for(action(wait_for="missing", timeout=timeout).run(context()), 1)
    assert not pending


async def test_late_post_after_expiry(action, pending):
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    config = HttpCallbackListenerConfig(type="http-callback", path="/callback")
    listener = HttpCallbackListener("callback", config, False)
    await listener._setup()
    with pytest.raises(TimeoutError, match="__callback__"):
        await asyncio.wait_for(action(timeout="1ms").run(context()), 1)
    transport = httpx.ASGITransport(app=listener.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.post("/callback", json={})).status_code == 200
    assert not pending


@pytest.mark.parametrize("timeout", [
    -1e-8, -1, "-2s", "bad", float("inf"), float("nan"), "0.0000001s", "-0.0000001s",
    "${response.limit | 30s}", "${input.missing}", "${input.limit | ${result.limit}}",
])
async def test_invalid_timeout(action, pending, timeout):
    instance = action(timeout=timeout)
    with pytest.raises(ValueError, match="timeout"):
        await asyncio.wait_for(instance.run(context()), 0.5)
    instance.client.request.assert_not_awaited()
    assert not pending


@pytest.mark.parametrize("value", [True, False, None, [], "bad", "-1ms", float("inf"), float("nan")])
async def test_invalid_input(action, pending, value):
    instance = action(timeout="${input.limit}")
    with pytest.raises(ValueError, match="timeout"):
        await asyncio.wait_for(instance.run(context(value)), 0.5)
    instance.client.request.assert_not_awaited()
    assert not pending


@pytest.mark.parametrize("value", [False, True, None])
async def test_invalid_schema(action, value):
    with pytest.raises(ValueError, match="timeout"):
        action(timeout=value)


async def test_preflight_is_per_invocation(action, pending):
    instance = action(wait_for="${response.task_id}", timeout="${input.limit}")
    started, resume = asyncio.Event(), asyncio.Event()

    async def submit(*args, **kwargs):
        if not started.is_set():
            started.set()
            await resume.wait()
            return {"task_id": "first"}
        return {"task_id": "second"}

    instance.client.request.side_effect = submit
    ctx = context("1ms")
    first = asyncio.create_task(instance.run(ctx))
    await asyncio.wait_for(started.wait(), 1)
    ctx.input["limit"] = "bad"
    second = asyncio.create_task(instance.run(context(0)))
    await asyncio.sleep(0)
    assert set(pending) == {"second"}
    resume.set()
    with pytest.raises(TimeoutError, match="first"):
        await asyncio.wait_for(first, 1)
    pending["second"].set_result("done")
    assert await second == "done"
    assert not pending


async def test_context_timeout(action, pending):
    instance = action(timeout="${context.run_id}")
    with pytest.raises(TimeoutError, match="__callback__"):
        await asyncio.wait_for(instance.run(ComponentActionContext("1ms", {})), 1)
    instance.client.request.assert_awaited_once()
    assert not pending


async def test_no_completion(action, pending):
    original = action()
    schema = type(original.config)
    config = schema(path="/submit", timeout="30s") if schema is HttpClientActionConfig else schema(path="/submit")
    instance = type(original)(None, config, original.client)
    assert await instance.run(context()) == {}
    original.client.request.assert_awaited_once()
    if schema is HttpClientActionConfig:
        assert original.client.request.await_args.kwargs["timeout"] == 30
    assert not pending


async def test_polling_response_timeout(action, pending):
    original = action()
    schema = type(original.config)
    config = schema(path="/submit", completion=dict(
        type="polling", path="/status", timeout="${response.limit}", interval=0, success_when=["200"],
    ))
    original.client.request.side_effect = [{"limit": "5m"}, ("ready", 200)]
    instance = type(original)(None, config, original.client)
    assert await asyncio.wait_for(instance.run(context()), 1) == "ready"
    assert original.client.request.await_count == 2
    assert not pending


async def test_concurrent_waits(action, pending):
    first, second = [asyncio.create_task(action(wait_for=key, timeout=30).run(context()))
                     for key in ("one", "two")]
    await asyncio.sleep(0)
    original = pending["one"]
    with pytest.raises(RuntimeError, match="one"):
        await asyncio.wait_for(action(wait_for="one").run(context()), 1)
    assert pending["one"] is original
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert original.cancelled()
    pending["two"].set_exception(RuntimeError("failed"))
    with pytest.raises(RuntimeError, match="failed"):
        await second
    assert not pending


async def test_old_cleanup_preserves_replacement(action, pending):
    task = asyncio.create_task(action(wait_for="id").run(context()))
    await asyncio.sleep(0)
    pending["id"].set_result("old")
    replacement = asyncio.get_running_loop().create_future()
    HttpCallbackListener.register_pending_future("id", replacement)
    assert await task == "old"
    assert pending["id"] is replacement


async def test_retry_then_fallback(action, pending):
    attempts = []

    class CallbackJob(Job):
        async def _run(self, job_context, run_id, default_input, is_terminal):
            assert not pending
            attempts.append(run_id)
            return await action(wait_for=str(len(attempts)), timeout="1ms").run(context())

    config = SimpleNamespace(
        retry=JobRetryConfig(max_attempt_count=2, delay=0),
        on_error=JobOnErrorConfig(output="fallback"),
    )
    job = CallbackJob("callback", config, None)
    ctx = Mock(workflow=SimpleNamespace(task_id="task"))
    ctx.render_variable = AsyncMock(side_effect=lambda scope, value, **kwargs: value)
    assert await asyncio.wait_for(job.run(ctx), 1) == "fallback"
    assert "timed out" in ctx.register_source.call_args.args[2]["message"]
    assert len(attempts) == 2
    assert not pending


@pytest.mark.parametrize("cancel", [True, False])
async def test_delivery_during_render(action, pending, monkeypatch, cancel):
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    config = HttpCallbackListenerConfig(type="http-callback", path="/callback", result="${body.value}")
    listener = HttpCallbackListener("callback", config, False)
    await listener._setup()
    started, resume = asyncio.Event(), asyncio.Event()
    render = HttpCallbackContext.render_variable

    async def pause(self, value):
        if value == "${body.value}" and self.body["value"] == "slow":
            started.set()
            await resume.wait()
        return await render(self, value)

    monkeypatch.setattr(HttpCallbackContext, "render_variable", pause)
    transport = httpx.ASGITransport(app=listener.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        task = asyncio.create_task(action().run(context()))
        await asyncio.sleep(0)
        slow = asyncio.create_task(client.post("/callback", json={"value": "slow"}))
        await asyncio.wait_for(started.wait(), 1)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await client.post("/callback", json={"value": "fast"})).status_code == 200
            assert await task == "fast"
        assert not pending
        replacement = asyncio.create_task(action().run(context()))
        await asyncio.sleep(0)
        resume.set()
        assert (await slow).status_code == 200
        assert not pending["__callback__"].done()
        assert (await client.post("/callback", json={"value": "new"})).status_code == 200
        assert await replacement == "new"
        assert (await client.post("/callback", json={"value": "late"})).status_code == 200
        assert not pending
