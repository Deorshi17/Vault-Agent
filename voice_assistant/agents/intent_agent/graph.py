"""Intent routing agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.config import AssistantSettings
from voice_assistant.providers import LLMClient
from .nodes.apply_fallback import apply_fallback, summarize as summarize_fallback
from .nodes.build_fallback_intent import build_fallback_intent, summarize as summarize_fallback_intent
from .nodes.llm_intent import llm_intent, summarize as summarize_llm_intent
from .nodes.normalize_intent import normalize_intent, summarize as summarize_normalized_intent


class IntentAgent(LangGraphAgent):
    """Routes the turn into answer or clarification paths."""

    agent_name = "intent_agent"

    def __init__(self, settings: AssistantSettings, llm: LLMClient):
        self.settings = settings
        self.llm = llm
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["build_fallback_intent", "llm_intent", "apply_fallback", "normalize_intent"],
            edges=[
                ["START", "build_fallback_intent"],
                ["build_fallback_intent", "llm_intent"],
                ["build_fallback_intent", "apply_fallback"],
                ["llm_intent", "normalize_intent"],
                ["normalize_intent", "END"],
                ["apply_fallback", "END"],
            ],
            conditional_edges=[
                {
                    "from": "build_fallback_intent",
                    "routes": {"llm": "llm_intent", "fallback": "apply_fallback"},
                }
            ],
        )
        workflow.add_node(
            "build_fallback_intent",
            self._node(
                "build_fallback_intent",
                lambda state: build_fallback_intent(state, self.settings),
                summarize_fallback_intent,
            ),
        )
        workflow.add_node(
            "llm_intent",
            self._node(
                "llm_intent",
                lambda state: llm_intent(state, self.settings, self.llm),
                summarize_llm_intent,
            ),
        )
        workflow.add_node("apply_fallback", self._node("apply_fallback", apply_fallback, summarize_fallback))
        workflow.add_node(
            "normalize_intent",
            self._node(
                "normalize_intent",
                lambda state: normalize_intent(state, self.settings),
                summarize_normalized_intent,
            ),
        )
        workflow.add_edge(START, "build_fallback_intent")
        workflow.add_conditional_edges(
            "build_fallback_intent",
            _route_intent,
            {
                "llm": "llm_intent",
                "fallback": "apply_fallback",
            },
        )
        workflow.add_edge("llm_intent", "normalize_intent")
        workflow.add_edge("normalize_intent", END)
        workflow.add_edge("apply_fallback", END)
        return workflow


def _route_intent(state) -> str:
    if state.get("intent_route") == "llm":
        return "llm"
    return "fallback"
