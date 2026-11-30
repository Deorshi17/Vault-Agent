"""Context agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.memory import ConversationStore
from .nodes.load_history import load_history, summarize as summarize_history
from .nodes.resolve_session import resolve_session, summarize as summarize_session


class ContextAgent(LangGraphAgent):
    """Loads short-term session history for multi-turn answers."""

    agent_name = "context_agent"

    def __init__(self, memory: ConversationStore):
        self.memory = memory
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["resolve_session", "load_history"],
            edges=[
                ["START", "resolve_session"],
                ["resolve_session", "load_history"],
                ["load_history", "END"],
            ],
        )
        workflow.add_node(
            "resolve_session",
            self._node("resolve_session", lambda state: resolve_session(state, self.memory), summarize_session),
        )
        workflow.add_node(
            "load_history",
            self._node("load_history", lambda state: load_history(state, self.memory), summarize_history),
        )
        workflow.add_edge(START, "resolve_session")
        workflow.add_edge("resolve_session", "load_history")
        workflow.add_edge("load_history", END)
        return workflow
