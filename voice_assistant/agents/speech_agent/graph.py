"""Text-to-speech agent LangGraph."""

from __future__ import annotations

from langgraph.graph import END, START

from voice_assistant.agents.base import LangGraphAgent
from voice_assistant.config import AssistantSettings
from voice_assistant.providers import SarvamSpeechClient
from .nodes.decide_speech import decide_speech, summarize as summarize_decision
from .nodes.normalize_audio import normalize_audio, summarize as summarize_normalized
from .nodes.skip_audio import skip_audio, summarize as summarize_skip
from .nodes.synthesize_audio import synthesize_audio, summarize as summarize_synthesis


class SpeechAgent(LangGraphAgent):
    """Runs text-to-speech as an explicit conditional subgraph."""

    agent_name = "speech_agent"

    def __init__(self, settings: AssistantSettings, speech: SarvamSpeechClient):
        self.settings = settings
        self.speech = speech
        super().__init__()

    def _build_graph(self):
        workflow = self._workflow(
            nodes=["decide_speech", "synthesize_audio", "skip_audio", "normalize_audio"],
            edges=[
                ["START", "decide_speech"],
                ["decide_speech", "synthesize_audio"],
                ["decide_speech", "skip_audio"],
                ["synthesize_audio", "normalize_audio"],
                ["skip_audio", "normalize_audio"],
                ["normalize_audio", "END"],
            ],
            conditional_edges=[
                {
                    "from": "decide_speech",
                    "routes": {"synthesize": "synthesize_audio", "skip": "skip_audio"},
                }
            ],
        )
        workflow.add_node(
            "decide_speech",
            self._node(
                "decide_speech",
                lambda state: decide_speech(state, self.settings),
                summarize_decision,
            ),
        )
        workflow.add_node(
            "synthesize_audio",
            self._node(
                "synthesize_audio",
                lambda state: synthesize_audio(state, self.speech),
                summarize_synthesis,
            ),
        )
        workflow.add_node("skip_audio", self._node("skip_audio", skip_audio, summarize_skip))
        workflow.add_node(
            "normalize_audio",
            self._node("normalize_audio", normalize_audio, summarize_normalized),
        )
        workflow.add_edge(START, "decide_speech")
        workflow.add_conditional_edges(
            "decide_speech",
            _route_speech,
            {
                "synthesize": "synthesize_audio",
                "skip": "skip_audio",
            },
        )
        workflow.add_edge("synthesize_audio", "normalize_audio")
        workflow.add_edge("skip_audio", "normalize_audio")
        workflow.add_edge("normalize_audio", END)
        return workflow


def _route_speech(state) -> str:
    if state.get("speech_route") == "synthesize":
        return "synthesize"
    return "skip"
