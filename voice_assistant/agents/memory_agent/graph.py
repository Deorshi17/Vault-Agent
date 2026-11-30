"""Memory agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.memory import ConversationStore
from .nodes.commit_turn import commit_turn, summarize as summarize_commit
from .nodes.resolve_session import resolve_session, summarize as summarize_session
from .nodes.validate_turn import validate_turn, summarize as summarize_ready


class MemoryAgent(LangGraphAgent):
    """Commits the user/assistant turn after successful generation."""

    agent_name = "memory_agent"

    def __init__(self, memory: ConversationStore):
        self.memory = memory
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["resolve_session", "validate_turn", "commit_turn"],
            edges=[
                ["START", "resolve_session"],
                ["resolve_session", "validate_turn"],
                ["validate_turn", "commit_turn"],
                ["commit_turn", "END"],
            ],
        )
        workflow.add_node(
            "resolve_session",
            self._node("resolve_session", lambda state: resolve_session(state, self.memory), summarize_session),
        )
        workflow.add_node("validate_turn", self._node("validate_turn", validate_turn, summarize_ready))
        workflow.add_node(
            "commit_turn",
            self._node("commit_turn", lambda state: commit_turn(state, self.memory), summarize_commit),
        )
        workflow.add_edge(START, "resolve_session")
        workflow.add_edge("resolve_session", "validate_turn")
        workflow.add_edge("validate_turn", "commit_turn")
        workflow.add_edge("commit_turn", END)
        return workflow
