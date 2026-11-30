"""Response review agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.config import AssistantSettings
from voice_assistant.providers import LLMClient
from .nodes.limit_text import limit_text, summarize as summarize_limited
from .nodes.llm_review import llm_review, summarize as summarize_llm_review
from .nodes.prepare_review import prepare_review, summarize as summarize_prepare
from .nodes.use_draft import use_draft, summarize as summarize_draft


class ReviewAgent(LangGraphAgent):
    """Reviews and tightens generated answers in a separate subgraph."""

    agent_name = "review_agent"

    def __init__(self, settings: AssistantSettings, llm: LLMClient):
        self.settings = settings
        self.llm = llm
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["prepare_review", "llm_review", "use_draft", "limit_text"],
            edges=[
                ["START", "prepare_review"],
                ["prepare_review", "llm_review"],
                ["prepare_review", "use_draft"],
                ["llm_review", "limit_text"],
                ["use_draft", "limit_text"],
                ["limit_text", "END"],
            ],
            conditional_edges=[
                {
                    "from": "prepare_review",
                    "routes": {"review": "llm_review", "draft": "use_draft"},
                }
            ],
        )
        workflow.add_node(
            "prepare_review",
            self._node(
                "prepare_review",
                lambda state: prepare_review(state, self.settings),
                summarize_prepare,
            ),
        )
        workflow.add_node(
            "llm_review",
            self._node(
                "llm_review",
                lambda state: llm_review(state, self.llm),
                summarize_llm_review,
            ),
        )
        workflow.add_node("use_draft", self._node("use_draft", use_draft, summarize_draft))
        workflow.add_node(
            "limit_text",
            self._node(
                "limit_text",
                lambda state: limit_text(state, self.settings),
                summarize_limited,
            ),
        )
        workflow.add_edge(START, "prepare_review")
        workflow.add_conditional_edges(
            "prepare_review",
            _route_review,
            {
                "review": "llm_review",
                "draft": "use_draft",
            },
        )
        workflow.add_edge("llm_review", "limit_text")
        workflow.add_edge("use_draft", "limit_text")
        workflow.add_edge("limit_text", END)
        return workflow


def _route_review(state) -> str:
    if state.get("review_route") == "review":
        return "review"
    return "draft"
