"""Tests for running the root agent on its own model (``STRIX_ROOT_LLM``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest
from agents import OpenAIChatCompletionsModel, OpenAIResponsesModel, RunConfig
from agents.models import _openai_shared
from agents.usage import Usage
from openai import AsyncOpenAI

from strix.config.models import (
    RootModel,
    resolve_api_type,
    resolve_root_model,
)
from strix.config.settings import LlmSettings, Settings
from strix.core import execution
from strix.core.agents import AgentCoordinator
from strix.core.execution import spawn_child_agent
from strix.core.hooks import LLM_MODEL_KEY, SUBAGENT_CONTEXT_KEY, ReportUsageHooks
from strix.llm import compaction
from strix.report import usage as usage_module
from strix.report.usage import LLMUsageLedger


if TYPE_CHECKING:
    from pathlib import Path


MAIN = "openai/gpt-5-mini"
ROOT = "openai/gpt-5"


def _settings(root_model: str | None) -> Settings:
    return Settings(llm=LlmSettings(STRIX_LLM=MAIN, STRIX_ROOT_LLM=root_model))


def _root(settings: Settings, name: str = ROOT) -> RootModel:
    root = resolve_root_model(settings.llm.model or "", settings, name)
    assert root is not None
    return root


@pytest.mark.parametrize("configured", [None, "", "  ", MAIN, f" {MAIN} "])
def test_no_second_model_means_no_separate_root_model(configured: str | None) -> None:
    assert resolve_root_model(MAIN, _settings(configured)) is None


def test_a_root_model_is_resolved_and_an_override_wins() -> None:
    assert _root(_settings(f" {ROOT} "), "").name == ROOT
    assert _root(_settings(ROOT), "openai/other").name == "openai/other"


@pytest.mark.parametrize(
    ("main", "root", "key", "base", "own"),
    [
        (MAIN, ROOT, None, None, False),
        (MAIN, ROOT, " root-key ", None, True),
        (MAIN, ROOT, None, "https://root.example/v1", True),
        ("chatgpt/gpt-5", ROOT, None, None, True),
        (MAIN, "chatgpt/gpt-5", None, None, True),
        ("chatgpt/gpt-5", "chatgpt/gpt-5-mini", None, None, False),
    ],
)
def test_root_has_its_own_connection_with_credentials_or_another_auth_kind(
    main: str, root: str, key: str | None, base: str | None, own: bool
) -> None:
    """Its own connection carries the root headers and body, never the main model's."""
    settings = Settings(
        llm=LlmSettings(
            STRIX_LLM=main,
            LLM_EXTRA_HEADERS={"X-Main": "1"},
            LLM_EXTRA_BODY={"main": 1},
            ROOT_LLM_API_KEY=key,
            ROOT_LLM_API_BASE=base,
            ROOT_LLM_EXTRA_HEADERS={"X-Root": "1"},
        )
    )

    resolved = _root(settings, root)

    expected = ({"X-Root": "1"}, None) if own else ({"X-Main": "1"}, {"main": 1})
    assert (resolved.extra_headers, resolved.extra_body) == expected
    assert resolved.provider().request_extras == expected
    if not root.startswith("chatgpt/"):
        assert resolved.api_key == (key.strip() if key else None)
        assert resolved.base_url == base


@pytest.mark.parametrize(
    ("api_type", "root_api_type", "expected"),
    [
        (None, None, OpenAIResponsesModel),
        ("chat_completions", None, OpenAIChatCompletionsModel),
        (None, "chat_completions", OpenAIChatCompletionsModel),
        ("chat_completions", "responses", OpenAIResponsesModel),
    ],
)
def test_root_client_and_root_tools_use_the_same_api_route(
    api_type: Any, root_api_type: Any, expected: type
) -> None:
    """A root base URL alone changes nothing, as with ``LLM_API_BASE``."""
    settings = Settings(
        llm=LlmSettings(
            STRIX_LLM=MAIN,
            STRIX_API_TYPE=api_type,
            STRIX_ROOT_API_TYPE=root_api_type,
            ROOT_LLM_API_KEY="root-key",
            ROOT_LLM_API_BASE="https://root.example/v1",
        )
    )

    root = _root(settings)
    model: Any = root.provider().get_model(ROOT)
    while hasattr(model, "_inner"):
        model = model._inner

    assert isinstance(model, expected)
    assert root.chat_completions_tools is (expected is OpenAIChatCompletionsModel)
    # The scan model's route is untouched by the root's.
    assert resolve_api_type(MAIN, settings) == (api_type or "responses")


@pytest.mark.asyncio
async def test_child_gets_the_scan_model_values_in_place_of_the_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[dict[str, Any]] = []

    async def _run_agent_loop(**kwargs: Any) -> None:
        started.append(kwargs)

    monkeypatch.setattr(execution, "run_agent_loop", _run_agent_loop)
    coordinator = AgentCoordinator()
    await coordinator.register("root", "strix", parent_id=None)
    sessions: list[Any] = []

    result = await spawn_child_agent(
        coordinator=coordinator,
        factory=lambda **_kwargs: "child-agent",
        agents_db_path=tmp_path / "agents.db",
        sessions_to_close=sessions,
        run_config=RunConfig(model=MAIN),
        max_turns=5,
        interactive=False,
        parent_ctx={
            "agent_id": "root",
            LLM_MODEL_KEY: ROOT,
            "supports_images": True,
            SUBAGENT_CONTEXT_KEY: {LLM_MODEL_KEY: MAIN, "supports_images": False},
        },
        name="child",
        task="do it",
        skills=[],
        parent_history=[],
    )
    task = coordinator.runtimes[result["agent_id"]].task
    assert task is not None
    await task
    for session in sessions:
        session.close()

    (call,) = started
    assert call["context"][LLM_MODEL_KEY] == MAIN
    assert call["context"]["supports_images"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context", "expected"),
    [({"agent_id": "a"}, MAIN), ({"agent_id": "a", LLM_MODEL_KEY: ROOT}, ROOT)],
)
async def test_usage_is_recorded_against_the_model_the_agent_ran_on(
    context: dict[str, Any], expected: str
) -> None:
    state = MagicMock()
    state.get_total_llm_cost.return_value = 0.0
    ctx = MagicMock(context=context)

    with patch("strix.core.hooks.get_global_report_state", return_value=state):
        await ReportUsageHooks(model=MAIN).on_llm_end(ctx, MagicMock(), MagicMock(usage=Usage()))

    assert state.record_sdk_usage.call_args.kwargs["model"] == expected


def test_root_key_is_used_even_when_the_main_headers_registered_a_default_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_client = AsyncOpenAI(api_key="main-key", base_url="https://main.example/v1")
    monkeypatch.setattr(_openai_shared, "_default_openai_client", main_client)
    settings = Settings(llm=LlmSettings(STRIX_LLM=MAIN, ROOT_LLM_API_KEY="root-key"))

    model: Any = _root(settings).provider().get_model(ROOT)
    while hasattr(model, "_inner"):
        model = model._inner

    assert model._client.api_key == "root-key"


@pytest.mark.asyncio
async def test_compaction_sends_the_providers_headers_and_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, Any] = {}

    def _make_model_settings(*_args: Any, **kwargs: Any) -> Any:
        sent.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(compaction, "load_settings", lambda: _settings(ROOT))
    monkeypatch.setattr(compaction, "make_model_settings", _make_model_settings)
    provider = MagicMock(request_extras=({"X-Root": "1"}, {"root": 1}))

    with pytest.raises(RuntimeError, match="stop"):
        await compaction._summarize(ROOT, "prompt", 10, provider)

    assert (sent["extra_headers"], sent["extra_body"]) == ({"X-Root": "1"}, {"root": 1})


def test_a_metered_model_is_costed_next_to_a_subscription_model() -> None:
    ledger = LLMUsageLedger()
    usage = Usage(requests=1, input_tokens=1000, output_tokens=1000, total_tokens=2000)

    ledger.record(agent_id="child", usage=usage, model="chatgpt/gpt-5")
    assert ledger.total_cost == 0

    ledger.record(agent_id="root", usage=usage, model=ROOT)
    assert ledger.total_cost > 0


def test_unpriced_root_gets_its_token_share_of_the_observed_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(usage_module, "_configured_prices", lambda: {MAIN: (1.0, 1.0, None)})
    ledger = LLMUsageLedger()
    usage = Usage(requests=1, input_tokens=1000, output_tokens=1000, total_tokens=2000)
    ledger.record(agent_id="child", usage=usage, model=MAIN)
    ledger.record(agent_id="root", usage=usage, model="gateway/unpriced-model")
    main_only = ledger.total_cost

    ledger.record_observed_cost(4.0)

    assert ledger.total_cost == pytest.approx(main_only + 2.0)


@pytest.mark.asyncio
async def test_compaction_summarizes_through_the_agents_own_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def _maybe_compact(_session: Any, **kwargs: Any) -> bool:
        seen.update(kwargs)
        return False

    monkeypatch.setattr(execution, "maybe_compact", _maybe_compact)
    run_config = RunConfig(model=ROOT, model_provider=MagicMock())

    await execution._compact_session(MagicMock(), MagicMock(), run_config, force=False)

    assert seen["provider"] is run_config.model_provider


def test_a_resumed_scan_keeps_charging_an_unpriced_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(usage_module, "_configured_prices", lambda: {MAIN: (1.0, 1.0, None)})
    usage = Usage(requests=1, input_tokens=1000, output_tokens=1000, total_tokens=2000)
    ledger = LLMUsageLedger()
    ledger.record(agent_id="child", usage=usage, model=MAIN)
    ledger.record(agent_id="root", usage=usage, model="gateway/unpriced-model")
    ledger.record_observed_cost(2.0)
    resumed = LLMUsageLedger()
    resumed.hydrate(ledger.to_record())
    assert resumed.total_cost == ledger.total_cost

    ledger.record_observed_cost(4.0)
    resumed.record_observed_cost(4.0)

    assert resumed.total_cost == ledger.total_cost == pytest.approx(3.002)


@pytest.mark.parametrize("base", [None, "https://main.example/v1"])
def test_metered_root_inherits_the_key_and_base_of_a_subscription_main_model(
    base: str | None,
) -> None:
    settings = Settings(
        llm=LlmSettings(
            STRIX_LLM="chatgpt/gpt-5",
            LLM_API_KEY="main-key",
            LLM_API_BASE=base,
            LLM_EXTRA_HEADERS={"X-Main": "1"},
        )
    )

    root = _root(settings)
    model: Any = root.provider().get_model(ROOT)
    while hasattr(model, "_inner"):
        model = model._inner

    assert (root.api_key, root.base_url) == ("main-key", base)
    assert model._client.api_key == "main-key"
    assert root.extra_headers is None


def test_root_key_without_a_root_base_is_refused_when_it_would_go_to_the_main_base() -> None:
    llm = {"STRIX_LLM": MAIN, "ROOT_LLM_API_KEY": "root-key"}
    main_base = "https://main.example/v1"

    with pytest.raises(ValueError, match="ROOT_LLM_API_BASE"):
        _root(Settings(llm=LlmSettings(**llm, LLM_API_BASE=main_base)))

    assert _root(Settings(llm=LlmSettings(**llm))).base_url is None
    same_base = Settings(
        llm=LlmSettings(**llm, LLM_API_BASE=main_base, ROOT_LLM_API_BASE=main_base)
    )
    assert _root(same_base).base_url == main_base


def test_root_prices_set_by_hand_cost_the_root_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        llm=LlmSettings(
            STRIX_LLM=MAIN,
            STRIX_LLM_INPUT_COST_PER_MTOK=1,
            STRIX_LLM_OUTPUT_COST_PER_MTOK=1,
            STRIX_ROOT_LLM="gateway/unpriced-model",
            STRIX_ROOT_LLM_INPUT_COST_PER_MTOK=10,
            STRIX_ROOT_LLM_OUTPUT_COST_PER_MTOK=20,
        )
    )
    monkeypatch.setattr(usage_module, "load_settings", lambda: settings)
    ledger = LLMUsageLedger()
    usage = Usage(requests=1, input_tokens=1000, output_tokens=1000, total_tokens=2000)

    ledger.record(agent_id="child", usage=usage, model=MAIN)
    ledger.record(agent_id="root", usage=usage, model="gateway/unpriced-model")

    costs = {agent["agent_id"]: agent["cost"] for agent in ledger.to_record()["agents"]}
    assert costs == {"child": pytest.approx(0.002), "root": pytest.approx(0.03)}
    assert ledger.total_cost == pytest.approx(0.032)


@pytest.mark.parametrize(
    ("saved", "override", "headers"),
    [
        (MAIN, "chatgpt/gpt-5", {"X-Root": "1"}),
        ("chatgpt/gpt-5", MAIN, {"X-Main": "1"}),
    ],
)
def test_root_connection_follows_the_main_model_the_scan_runs_on(
    saved: str, override: str, headers: dict[str, str]
) -> None:
    """``run_strix_scan(model=...)`` can run a main model unlike the saved ``STRIX_LLM``."""
    settings = Settings(
        llm=LlmSettings(
            STRIX_LLM=saved,
            LLM_API_KEY="main-key",
            LLM_API_BASE="https://main.example/v1",
            LLM_EXTRA_HEADERS={"X-Main": "1"},
            ROOT_LLM_EXTRA_HEADERS={"X-Root": "1"},
        )
    )

    root = resolve_root_model(override, settings, ROOT)

    assert root is not None
    assert root.extra_headers == headers
    assert (root.api_key, root.base_url) == ("main-key", "https://main.example/v1")
