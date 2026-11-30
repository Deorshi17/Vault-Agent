"""Clarification agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.config import AssistantSettings
from .nodes.choose_question import choose_question, summarize as summarize_question
from .nodes.set_response import set_response, summarize as summarize_response


class ClarificationAgent(LangGraphAgent):
    """Returns the intent agent's clarification question as the assistant response."""

    agent_name = "clarification_agent"

    def __init__(self, settings: AssistantSettings):
        self.settings = settings
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["choose_question", "set_response"],
            edges=[
                ["START", "choose_question"],
                ["choose_question", "set_response"],
                ["set_response", "END"],
            ],
        )
        workflow.add_node(
            "choose_question",
            self._node("choose_question", lambda state: choose_question(state, self.settings), summarize_question),
        )
        workflow.add_node("set_response", self._node("set_response", set_response, summarize_response))
        workflow.add_edge(START, "choose_question")
        workflow.add_edge("choose_question", "set_response")
        workflow.add_edge("set_response", END)
        return workflow
