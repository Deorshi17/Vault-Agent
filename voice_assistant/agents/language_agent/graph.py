"""Language routing agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.config import AssistantSettings
from voice_assistant.providers import LLMClient
from .nodes.apply_fallback import apply_fallback, summarize as summarize_fallback
from .nodes.build_fallback_profile import build_fallback_profile, summarize as summarize_fallback_profile
from .nodes.llm_profile import llm_profile, summarize as summarize_llm_profile
from .nodes.normalize_profile import normalize_profile, summarize as summarize_normalized_profile


class LanguageAgent(LangGraphAgent):
    """Routes user language and response style through its own subgraph."""

    agent_name = "language_agent"

    def __init__(self, settings: AssistantSettings, llm: LLMClient):
        self.settings = settings
        self.llm = llm
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["build_fallback_profile", "llm_profile", "apply_fallback", "normalize_profile"],
            edges=[
                ["START", "build_fallback_profile"],
                ["build_fallback_profile", "llm_profile"],
                ["build_fallback_profile", "apply_fallback"],
                ["llm_profile", "normalize_profile"],
                ["normalize_profile", "END"],
                ["apply_fallback", "END"],
            ],
            conditional_edges=[
                {
                    "from": "build_fallback_profile",
                    "routes": {"llm": "llm_profile", "fallback": "apply_fallback"},
                }
            ],
        )
        workflow.add_node(
            "build_fallback_profile",
            self._node(
                "build_fallback_profile",
                lambda state: build_fallback_profile(state, self.settings),
                summarize_fallback_profile,
            ),
        )
        workflow.add_node(
            "llm_profile",
            self._node(
                "llm_profile",
                lambda state: llm_profile(state, self.settings, self.llm),
                summarize_llm_profile,
            ),
        )
        workflow.add_node("apply_fallback", self._node("apply_fallback", apply_fallback, summarize_fallback))
        workflow.add_node(
            "normalize_profile",
            self._node(
                "normalize_profile",
                lambda state: normalize_profile(state, self.settings),
                summarize_normalized_profile,
            ),
        )
        workflow.add_edge(START, "build_fallback_profile")
        workflow.add_conditional_edges(
            "build_fallback_profile",
            _route_language,
            {
                "llm": "llm_profile",
                "fallback": "apply_fallback",
            },
        )
        workflow.add_edge("llm_profile", "normalize_profile")
        workflow.add_edge("normalize_profile", END)
        workflow.add_edge("apply_fallback", END)
        return workflow


def _route_language(state) -> str:
    if state.get("language_route") == "llm":
        return "llm"
    return "fallback"
