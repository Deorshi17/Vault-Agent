"""Answer generation agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.config import AssistantSettings
from voice_assistant.providers import LLMClient
from .nodes.build_messages import build_messages, summarize as summarize_messages
from .nodes.call_llm import call_llm, summarize as summarize_llm
from .nodes.clean_response import clean_response, summarize as summarize_response


class AnswerAgent(LangGraphAgent):
    """Generates a spoken-friendly answer with the configured LLM."""

    agent_name = "answer_agent"

    def __init__(self, settings: AssistantSettings, llm: LLMClient):
        self.settings = settings
        self.llm = llm
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["build_messages", "call_llm", "clean_response"],
            edges=[
                ["START", "build_messages"],
                ["build_messages", "call_llm"],
                ["call_llm", "clean_response"],
                ["clean_response", "END"],
            ],
        )
        workflow.add_node(
            "build_messages",
            self._node(
                "build_messages",
                lambda state: build_messages(state, self.settings),
                summarize_messages,
            ),
        )
        workflow.add_node(
            "call_llm",
            self._node(
                "call_llm",
                lambda state: call_llm(state, self.settings, self.llm),
                summarize_llm,
            ),
        )
        workflow.add_node(
            "clean_response",
            self._node(
                "clean_response",
                lambda state: clean_response(state, self.settings),
                summarize_response,
            ),
        )
        workflow.add_edge(START, "build_messages")
        workflow.add_edge("build_messages", "call_llm")
        workflow.add_edge("call_llm", "clean_response")
        workflow.add_edge("clean_response", END)
        return workflow
