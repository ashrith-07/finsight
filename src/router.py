"""Dispatch ``ClassifierResult`` through ``FinsightOrchestrator`` or taxonomy stubs."""

from __future__ import annotations

import os

from src.agents.stub import StubAgent
from src.llm.base import LLMClient
from src.logging_config import get_logger
from src.models import AgentResponse, ClassifierResult
from src.orchestrator import FinsightAgnoTeam, FinsightOrchestrator

logger = get_logger("router")

ORCHESTRATED = frozenset(
    {
        "portfolio_health",
        "market_research",
        "risk_assessment",
        "financial_news",
        "report_generator",
    }
)



def _use_agno_multiagent_team() -> bool:
    """The deterministic orchestrator is the default for every provider.

    Set ``FINSIGHT_USE_AGNO_TEAM=1`` to route data intents through the Agno
    coordinate-mode team instead (needs a provider with generous TPM limits).
    """
    raw = os.environ.get("FINSIGHT_USE_AGNO_TEAM", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


class AgentRouter:
    """Primary path: ``FinsightOrchestrator`` (deterministic, parallel). Optional Agno team via env flag."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm
        self._orchestrator = FinsightOrchestrator(llm)
        self._team_obj: FinsightAgnoTeam | None = None
        self._stub = StubAgent()

    @property
    def _team(self) -> FinsightAgnoTeam:
        if self._team_obj is None:
            self._team_obj = FinsightAgnoTeam(self._llm)
        return self._team_obj

    async def route(
        self,
        classifier_result: ClassifierResult,
        user: dict,
        query: str = "",
    ) -> AgentResponse:
        agent = classifier_result.agent
        intent = classifier_result.intent
        entities = classifier_result.entities

        use_team = _use_agno_multiagent_team()

        async def _dispatch_team(cr: ClassifierResult) -> AgentResponse:
            return await self._team.run(cr, user, query=query)

        async def _dispatch_orchestrator(cr: ClassifierResult) -> AgentResponse:
            return await self._orchestrator.run(cr, user, query=query)

        try:
            if agent in ORCHESTRATED:
                if use_team:
                    return await _dispatch_team(classifier_result)
                logger.info(
                    "router_orchestrator_path",
                    extra={"agent": agent, "reason": "groq_only_default"},
                )
                return await _dispatch_orchestrator(classifier_result)

            # Advisor intents (education, planning, calculators, strategy, support)
            # and soft remaps (predictive → market/news) live in the orchestrator.
            return await _dispatch_orchestrator(classifier_result)
        except Exception:
            logger.exception("AgentRouter.route unexpected failure for agent=%s", agent)
            return AgentResponse(
                agent=agent or "general_query",
                implemented=False,
                intent=intent,
                entities=entities,
                result=None,
                message="Something went wrong routing your request. Please try again.",
            )

    async def route_and_wrap(
        self,
        classifier_result: ClassifierResult,
        user: dict,
        query: str = "",
    ) -> AgentResponse:
        response = await self.route(classifier_result, user, query=query)
        if response.result is None and response.agent == "portfolio_health":
            if not (response.message or "").strip():
                response = response.model_copy(
                    update={
                        "message": (
                            "Portfolio analysis encountered an error. Please try again."
                        )
                    }
                )
        return response
