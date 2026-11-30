"""Reusable LangGraph subgraph support for specialist agents."""

from __future__ import annotations

import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

from langgraph.graph import StateGraph

from voice_assistant.state import VoiceAssistantState


NodeFn = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]
SummaryFn = Callable[[Dict[str, Any]], str]


class LangGraphAgent:
    """Base class for specialist agents that are themselves LangGraph graphs."""

    agent_name: str = "agent"

    def __init__(self) -> None:
        self._blueprint: Dict[str, Any] = {}
        self._compiled = self._build_graph().compile()

    async def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        subgraph_input = dict(state)
        subgraph_input["trace"] = []
        subgraph_input["timings_ms"] = {}
        return await self._compiled.ainvoke(subgraph_input)

    def blueprint(self) -> Dict[str, Any]:
        return dict(self._blueprint)

    def _build_graph(self) -> StateGraph:
        raise NotImplementedError

    def _node(self, node_name: str, fn: NodeFn, summary: Optional[SummaryFn] = None) -> NodeFn:
        async def _run(state: Dict[str, Any]) -> Dict[str, Any]:
            started = time.perf_counter()
            update = await fn(state)
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            full_name = f"{self.agent_name}.{node_name}"
            update["trace"] = [
                {
                    "agent": full_name,
                    "status": "ok",
                    "duration_ms": duration_ms,
                    "summary": summary(update) if summary else "done",
                }
            ]
            update["timings_ms"] = {full_name: duration_ms}
            return update

        return _run

    def _workflow(
        self,
        nodes: List[str],
        edges: List[List[str]],
        conditional_edges: Optional[List[Dict[str, Any]]] = None,
    ) -> StateGraph:
        self._blueprint = {
            "nodes": nodes,
            "edges": edges,
            "conditional_edges": conditional_edges or [],
        }
        return StateGraph(VoiceAssistantState)
