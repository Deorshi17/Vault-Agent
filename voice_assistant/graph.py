"""LangGraph-first workflow for the multilingual voice assistant."""

from __future__ import annotations

import time
from typing import Any, Awaitable, Callable, Dict, List

from langgraph.graph import END, START, StateGraph

from voice_assistant.agents import (
    AnswerAgent,
    ClarificationAgent,
    ContextAgent,
    FinalizerAgent,
    InputAgent,
    IntentAgent,
    LanguageAgent,
    MemoryAgent,
    ReviewAgent,
    SpeechAgent,
)
from voice_assistant.state import VoiceAssistantState


NodeFn = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]


class VoiceAssistantGraph:
    """Compiled LangGraph multi-agent workflow with conditional routing."""

    def __init__(
        self,
        input_agent: InputAgent,
        language_agent: LanguageAgent,
        context_agent: ContextAgent,
        intent_agent: IntentAgent,
        answer_agent: AnswerAgent,
        clarification_agent: ClarificationAgent,
        review_agent: ReviewAgent,
        finalizer_agent: FinalizerAgent,
        speech_agent: SpeechAgent,
        memory_agent: MemoryAgent,
    ):
        self.input_agent = input_agent
        self.language_agent = language_agent
        self.context_agent = context_agent
        self.intent_agent = intent_agent
        self.answer_agent = answer_agent
        self.clarification_agent = clarification_agent
        self.review_agent = review_agent
        self.finalizer_agent = finalizer_agent
        self.speech_agent = speech_agent
        self.memory_agent = memory_agent
        self._blueprint = _blueprint()
        self._compiled = self._build().compile()

    async def ainvoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return await self._compiled.ainvoke(state)

    def blueprint(self) -> Dict[str, Any]:
        blueprint = dict(self._blueprint)
        blueprint["agent_graphs"] = {
            "input_agent": self.input_agent.blueprint(),
            "language_agent": self.language_agent.blueprint(),
            "context_agent": self.context_agent.blueprint(),
            "intent_agent": self.intent_agent.blueprint(),
            "answer_agent": self.answer_agent.blueprint(),
            "clarification_agent": self.clarification_agent.blueprint(),
            "review_agent": self.review_agent.blueprint(),
            "finalizer_agent": self.finalizer_agent.blueprint(),
            "speech_agent": self.speech_agent.blueprint(),
            "memory_agent": self.memory_agent.blueprint(),
        }
        return blueprint

    def _build(self) -> StateGraph:
        workflow = StateGraph(VoiceAssistantState)
        workflow.add_node("input_agent", self._traced("input_agent", self.input_agent.run))
        workflow.add_node("language_agent", self._traced("language_agent", self.language_agent.run))
        workflow.add_node("context_agent", self._traced("context_agent", self.context_agent.run))
        workflow.add_node("intent_agent", self._traced("intent_agent", self.intent_agent.run))
        workflow.add_node("answer_agent", self._traced("answer_agent", self.answer_agent.run))
        workflow.add_node(
            "clarification_agent",
            self._traced("clarification_agent", self.clarification_agent.run),
        )
        workflow.add_node("review_agent", self._traced("review_agent", self.review_agent.run))
        workflow.add_node("finalizer_agent", self._traced("finalizer_agent", self.finalizer_agent.run))
        workflow.add_node("speech_agent", self._traced("speech_agent", self.speech_agent.run))
        workflow.add_node("memory_agent", self._traced("memory_agent", self.memory_agent.run))

        workflow.add_edge(START, "input_agent")
        workflow.add_edge("input_agent", "language_agent")
        workflow.add_edge("language_agent", "context_agent")
        workflow.add_edge("context_agent", "intent_agent")
        workflow.add_conditional_edges(
            "intent_agent",
            _route_after_intent,
            {
                "answer": "answer_agent",
                "clarify": "clarification_agent",
            },
        )
        workflow.add_conditional_edges(
            "answer_agent",
            _route_after_answer,
            {
                "review": "review_agent",
                "finalize": "finalizer_agent",
            },
        )
        workflow.add_edge("review_agent", "finalizer_agent")
        workflow.add_edge("clarification_agent", "finalizer_agent")
        workflow.add_conditional_edges(
            "finalizer_agent",
            _route_after_finalizer,
            {
                "speak": "speech_agent",
                "remember": "memory_agent",
            },
        )
        workflow.add_edge("speech_agent", "memory_agent")
        workflow.add_edge("memory_agent", END)
        return workflow

    def _traced(self, name: str, fn: NodeFn) -> NodeFn:
        async def _run(state: Dict[str, Any]) -> Dict[str, Any]:
            started = time.perf_counter()
            update = await fn(state)
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            trace = list(update.get("trace") or [])
            trace.append(
                {
                    "agent": name,
                    "status": "ok",
                    "duration_ms": duration_ms,
                    "summary": _summary(name, update),
                }
            )
            timings = dict(update.get("timings_ms") or {})
            timings[name] = duration_ms
            update["trace"] = trace
            update["timings_ms"] = timings
            return update

        return _run


def _route_after_intent(state: VoiceAssistantState) -> str:
    if state.get("needs_clarification"):
        return "clarify"
    return "answer"


def _route_after_answer(state: VoiceAssistantState) -> str:
    if state.get("review_requested"):
        return "review"
    return "finalize"


def _route_after_finalizer(state: VoiceAssistantState) -> str:
    if state.get("voice_output_requested") and state.get("final_text"):
        return "speak"
    return "remember"


def _summary(name: str, update: Dict[str, Any]) -> str:
    summaries = {
        "input_agent": _summary_input,
        "language_agent": _summary_language,
        "context_agent": _summary_context,
        "intent_agent": _summary_intent,
        "answer_agent": _summary_answer,
        "clarification_agent": _summary_clarification,
        "review_agent": _summary_review,
        "finalizer_agent": _summary_finalizer,
        "speech_agent": _summary_speech,
        "memory_agent": _summary_memory,
    }
    for key, summarizer in summaries.items():
        if key == name:
            return summarizer(update)
    return "done"


def _summary_input(update: Dict[str, Any]) -> str:
    return "voice" if update.get("voice_output_requested") else "text"


def _summary_language(update: Dict[str, Any]) -> str:
    return f"{update.get('language_style', '')} -> {update.get('tts_language_code', '')}".strip()


def _summary_context(update: Dict[str, Any]) -> str:
    return f"{update.get('context_turns', 0)} context messages"


def _summary_intent(update: Dict[str, Any]) -> str:
    suffix = "clarify" if update.get("needs_clarification") else "answer"
    return f"{update.get('intent', '')} -> {suffix}".strip()


def _summary_answer(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('response_text') or ''))} chars"


def _summary_clarification(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('response_text') or ''))} chars clarification"


def _summary_review(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('final_text') or ''))} chars reviewed"


def _summary_finalizer(update: Dict[str, Any]) -> str:
    return f"{len(str(update.get('final_text') or ''))} chars final"


def _summary_speech(update: Dict[str, Any]) -> str:
    if update.get("audio"):
        return "audio ready"
    if update.get("tts_error"):
        return "tts skipped after provider error"
    return "audio skipped"


def _summary_memory(update: Dict[str, Any]) -> str:
    return "committed" if update.get("memory_committed") else "not committed"


def _blueprint() -> Dict[str, List[Any]]:
    return {
        "nodes": [
            "input_agent",
            "language_agent",
            "context_agent",
            "intent_agent",
            "answer_agent",
            "clarification_agent",
            "review_agent",
            "finalizer_agent",
            "speech_agent",
            "memory_agent",
        ],
        "edges": [
            ["START", "input_agent"],
            ["input_agent", "language_agent"],
            ["language_agent", "context_agent"],
            ["context_agent", "intent_agent"],
            ["review_agent", "finalizer_agent"],
            ["clarification_agent", "finalizer_agent"],
            ["speech_agent", "memory_agent"],
            ["memory_agent", "END"],
        ],
        "conditional_edges": [
            {
                "from": "intent_agent",
                "routes": {"answer": "answer_agent", "clarify": "clarification_agent"},
            },
            {
                "from": "answer_agent",
                "routes": {"review": "review_agent", "finalize": "finalizer_agent"},
            },
            {
                "from": "finalizer_agent",
                "routes": {"speak": "speech_agent", "remember": "memory_agent"},
            },
        ],
    }
