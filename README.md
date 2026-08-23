# Executive Technical Specification & Workflow Documentation
## Indian Multilingual Voice & Chat Assistant

**Prepared for:** Executive Leadership & Founder  
**Project:** Indian Multilingual Voice & Chat Assistant  
**Stack:** Python 3.10+, Starlette, Uvicorn, LangGraph, Sarvam AI (STT/TTS), Groq / Gemini / OpenAI-compatible LLMs, Redis, Vanilla JS/HTML5 Audio Engine  
**Version:** 1.0.0-Production  

---

## 1. Executive Summary & Value Proposition

The **Indian Multilingual Voice Assistant** is an enterprise-grade, low-latency, multi-agent conversational AI system engineered specifically for Indian accents, multi-dialect linguistic nuances, and code-mixed speech (English, Hindi, and Hinglish). 

### Core Capabilities & Strategic Highlights:
1. **True Multilingual & Code-Mixed Support (Hinglish):** Designed to handle natural Indian conversations where users switch seamlessly between English and Hindi (`codemix` mode powered by Sarvam AI STT).
2. **LangGraph Multi-Agent Architecture:** Powered by a 10-specialist agent network running on a compiled StateGraph, replacing rigid sequential logic with dynamic conditional routing, intent classification, quality review, and contextual fallback handling.
3. **Hands-Free Duplex Voice Experience:** Browser-based hands-free voice mode featuring Web Audio API microphone capture, automatic speech pause detection, instant user interruption (audio cutoff), and natural voice control commands.
4. **Provider-Agnostic LLM Engine:** Native support for high-speed providers (Groq Llama 3), Google Gemini, and custom local/cloud OpenAI-compatible gateways (vLLM, Ollama, LM Studio).
5. **Decoupled Prompt & Configuration Management:** Prompts and agent behaviors are externalized into editable `.txt` files under `prompts/` and JSON resources under `voice_assistant/resources/`, enabling zero-code prompt tuning.
6. **Enterprise Session State & Redis Persistence:** Hybrid state architecture supporting zero-dependency in-memory session tracking or Redis distributed persistence with configurable TTLs.

---

## 2. End-to-End System Workflow & Architecture

The system supports two parallel input modes: **Typed Text (Text-to-Text)** and **Hands-Free Voice (Speech-to-Speech)**.

```mermaid
flowchart TD
    subgraph Client["Client Interface (Browser)"]
        Mic["Microphone Input (Web Audio API)"]
        TextIn["Typed Text Message"]
        AudioOut["Audio Playback (HTML5 Audio)"]
        TextOut["Text Render / Trace Debugger"]
    end

    subgraph AudioEngine["Speech Processing Layer"]
        STT["Sarvam STT (Saaras:v3 / Codemix)"]
        TTS["Sarvam TTS (Bulbul:v3 / Shubh)"]
        VCmd{"Voice Command Interceptor?"}
    end

    subgraph GraphEngine["LangGraph Multi-Agent Orchestrator"]
        InputAgent["1. InputAgent"]
        LangAgent["2. LanguageAgent"]
        CtxAgent["3. ContextAgent"]
        IntentAgent["4. IntentAgent"]
        
        AnswerAgent["5a. AnswerAgent"]
        ClarifyAgent["5b. ClarificationAgent"]
        
        ReviewAgent["6. ReviewAgent (Conditional)"]
        FinalizerAgent["7. FinalizerAgent"]
        SpeechAgent["8. SpeechAgent"]
        MemoryAgent["9. MemoryAgent"]
    end

    subgraph DataStore["Memory & Persistence Layer"]
        Memory["In-Memory / Redis Session Store"]
    end

    %% Voice Flow
    Mic --> STT
    STT --> VCmd
    VCmd -- "Voice Stop Cmd" --> TextOut
    VCmd -- "User Query Transcript" --> InputAgent

    %% Text Flow
    TextIn --> InputAgent

    %% Graph Pipeline Flow
    InputAgent --> LangAgent --> CtxAgent --> IntentAgent
    IntentAgent -- "Standard Intent" --> AnswerAgent
    IntentAgent -- "Ambiguous Intent" --> ClarifyAgent
    
    AnswerAgent -- "Review Enabled" --> ReviewAgent --> FinalizerAgent
    AnswerAgent -- "Review Disabled" --> FinalizerAgent
    ClarifyAgent --> FinalizerAgent

    FinalizerAgent -- "Voice Mode Enabled" --> SpeechAgent --> MemoryAgent
    FinalizerAgent -- "Text Mode Only" --> MemoryAgent

    %% Speech & Response Delivery
    SpeechAgent --> TTS --> AudioOut
    FinalizerAgent --> TextOut
    MemoryAgent <--> Memory
```

---

## 3. LangGraph Multi-Agent Engine Architecture

Instead of executing a monolithic LLM call, the workflow relies on **LangGraph** to route queries through 10 modular specialist agents. Each agent functions as an independent node within a top-level `StateGraph`.

### The 10 Specialist Agents Breakdown:

| Agent Name | Subgraph / Workflow Nodes | Functional Responsibility |
| :--- | :--- | :--- |
| **`InputAgent`** | `normalize_text` &rarr; `derive_output_flags` | Cleans incoming raw text, validates parameters, and sets flags for voice vs. text output. |
| **`LanguageAgent`** | `build_fallback_profile` &rarr; `llm_profile/apply_fallback` &rarr; `normalize_profile` | Identifies input language (English, Hindi, Hinglish), maps STT/TTS language codes, and determines response style. |
| **`ContextAgent`** | `resolve_session` &rarr; `load_history` | Fetches active conversation session memory up to `VOICE_MEMORY_MAX_TURNS`. |
| **`IntentAgent`** | `build_fallback_intent` &rarr; `llm_intent/apply_fallback` &rarr; `normalize_intent` | Classifies user intent (e.g., QA, Greeting, Smalltalk, Clarification) and evaluates query ambiguity. |
| **`AnswerAgent`** | `build_messages` &rarr; `call_llm` &rarr; `clean_response` | Constructs prompt with historical context & language instructions, invoking the LLM for core response generation. |
| **`ClarificationAgent`** | `choose_question` &rarr; `set_response` | Synthesizes targeted follow-up queries when `IntentAgent` flags ambiguous intent. |
| **`ReviewAgent`** | `prepare_review` &rarr; `llm_review/use_draft` &rarr; `limit_text` | (Optional Quality Gate) Audits response text for tone, character length limits, and safety. |
| **`FinalizerAgent`** | `select_text` &rarr; `normalize_text` &rarr; `mark_ready` | Consolidates final response string, applies script normalization, and prepares state for output generation. |
| **`SpeechAgent`** | `decide_speech` &rarr; `synthesize_audio/skip_audio` &rarr; `normalize_audio` | Calls Sarvam AI TTS API when voice output is requested, returning base64/binary audio payload. |
| **`MemoryAgent`** | `resolve_session` &rarr; `validate_turn` &rarr; `commit_turn` | Appends user prompt & assistant response turn into memory store (In-memory / Redis). |

---

### Graph Conditional Routing Logic

```python
# 1. Post-Intent Routing
if state.get("needs_clarification"):
    route_to("clarification_agent")
else:
    route_to("answer_agent")

# 2. Post-Answer Routing
if state.get("review_requested"): # Configured via VOICE_ENABLE_REVIEW_LLM
    route_to("review_agent")
else:
    route_to("finalizer_agent")

# 3. Post-Finalizer Routing
if state.get("voice_output_requested") and state.get("final_text"):
    route_to("speech_agent")
else:
    route_to("memory_agent")
```

---

## 4. Comprehensive Folder & Codebase Structure

```text
c:\Users\itsyo\Downloads\Final Voice\indian-voice-assistant 2\indian-voice-assistant\
├── .env                              # Environment configuration (LLM keys, Sarvam keys, Redis URLs)
├── .gitignore                        # Git exclusion rules
├── README.md                         # Quickstart documentation & system overview
├── main.py                           # Application entry point (Uvicorn ASGI launcher & Starlette app)
├── requirements.txt                  # Python dependencies (langgraph, uvicorn, starlette, redis, httpx)
│
├── prompts/                          # Externalized plain-text system & user prompts
│   ├── answer_system.txt             # Primary answer generation system prompt
│   ├── clarification_fallback.txt    # Fallback clarification prompt text
│   ├── empty_answer_response.txt     # Safety fallback for empty LLM outputs
│   ├── fallback_style_instruction.txt # Default style instructions
│   ├── intent_router_system.txt      # System prompt for LLM-based intent routing
│   ├── intent_router_user.txt        # User prompt structure for intent routing
│   ├── language_router_system.txt    # System prompt for LLM-based language detection
│   ├── language_router_user.txt      # User prompt structure for language detection
│   ├── llm_error_response.txt        # Friendly error message for LLM outages
│   ├── llm_unconfigured_response.txt # Message when LLM API keys are missing
│   ├── review_system.txt             # Quality review agent system prompt
│   ├── review_user.txt               # Quality review user prompt template
│   ├── style_english.txt             # Style guidelines for pure English replies
│   ├── style_hindi.txt               # Style guidelines for Devanagari Hindi replies
│   └── style_hinglish.txt            # Style guidelines for natural Hinglish (Roman Hindi) replies
│
├── scripts/                          # Automated testing & verification suite
│   └── verify_flows.py               # No-network verification script for LangGraph, HTTP & Agents
│
└── voice_assistant/                  # Core Python Package
    ├── __init__.py                   # Package initialization
    ├── app.py                        # Starlette HTTP endpoints & request handlers
    ├── config.py                     # Dataclasses & environment variable loader
    ├── graph.py                      # LangGraph multi-agent compilation & execution engine
    ├── memory.py                     # Conversation store abstractions (In-Memory & Redis)
    ├── prompting.py                  # Prompt loader & text formatter
    ├── resource_loader.py            # JSON configuration & prompt cache manager
    ├── service.py                    # High-level orchestration facade (STT + Graph + TTS)
    ├── state.py                      # TypedDict state definition (VoiceAssistantState)
    │
    ├── agents/                       # 10 Micro-Agent implementations
    │   ├── __init__.py
    │   ├── base.py                   # Base agent class with common execution utilities
    │   ├── answer_agent/             # Answer generation subgraph & logic
    │   ├── clarification_agent/      # Clarification subgraph & logic
    │   ├── context_agent/            # Context loading subgraph & logic
    │   ├── finalizer_agent/          # Text finalizer subgraph & logic
    │   ├── input_agent/              # Input normalization subgraph & logic
    │   ├── intent_agent/             # Intent classification subgraph & logic
    │   ├── language_agent/           # Language detection subgraph & logic
    │   ├── memory_agent/             # Turn persistence subgraph & logic
    │   ├── review_agent/             # Response review subgraph & logic
    │   └── speech_agent/             # Speech synthesis subgraph & logic
    │
    ├── providers/                    # External API Client abstractions
    │   ├── __init__.py
    │   ├── llm.py                    # Unified HTTP client for Groq, Gemini & OpenAI-compatible endpoints
    │   └── sarvam.py                 # Client for Sarvam STT (Saaras:v3) and TTS (Bulbul:v3) APIs
    │
    ├── resources/                    # System resources & defaults
    │   ├── assistant_config.json     # Default models, ports, speakers, and fallback logic
    │   └── prompts.json              # Fallback JSON prompt dictionary
    │
    └── static/                       # Frontend UI Assets
        ├── app.js                    # Vanilla JS client logic (Web Audio recording, playback, VAD, visualizer)
        ├── index.html                # Responsive glassmorphic web page
        └── styles.css                # Custom CSS styling (dark mode, glassmorphic panels, animations)
```

---

## 5. Key System Components & Detailed Specifications

### A. Speech-to-Text (STT) Infrastructure
* **Provider:** Sarvam AI (`saaras:v3`)
* **Features:** Supports `codemix` mode specifically optimized for Indian Hinglish, enabling accurate transcription when users combine Hindi words with English structures in Devanagari or Latin scripts.
* **Voice Control Interceptor:** Pre-LLM interceptor detects voice commands such as `"stop voice assistant"`, `"बंद करो"`, or `"stop listening"`. If detected, it immediately halts voice playback and stops hands-free listening without incurring LLM or TTS costs.

### B. Text-to-Speech (TTS) Infrastructure
* **Provider:** Sarvam AI (`bulbul:v3`)
* **Speaker Voice:** `shubh` (Male/Neutral Indian accent)
* **Audio Format:** Base64-encoded WAV audio (22,050 Hz sample rate, pace: 1.0).
* **Audio Trimming & Limits:** Voice reply length is capped at `MAX_VOICE_REPLY_CHARS` (default: 350 chars) to maintain snappy response times and prevent long audio speech delays.

### C. Language Detection & Style Modulation
The system supports three user-selectable language styles:
1. **English (`en-IN`):** Professional Indian English.
2. **Hindi (`hi-IN`):** Natural spoken Hindi written in Devanagari script.
3. **Hinglish (`hi-IN-hinglish`):** Colloquial Hindi written in Roman script (e.g., *"Haan ji, main aapki kya madad kar sakta hoon?"*).
4. **Auto-Detect (`auto`):** Dynamically inspects user transcript (via script detection & LLM classifier) and responds in the exact style used by the speaker.

---

## 6. State Management & Memory Layer

The application utilizes a unified state definition `VoiceAssistantState` passed across all graph nodes:

```python
class VoiceAssistantState(TypedDict, total=False):
    session_id: str
    user_text: str
    requested_language: str
    stt_language_code: str
    speak: bool
    detected_language: str
    language_style: str
    reply_language: str
    tts_language_code: str
    language_confidence: float
    history: List[Dict[str, str]]
    context_turns: int
    intent: str
    intent_confidence: float
    needs_clarification: bool
    response_text: str
    final_text: str
    audio: Optional[Dict[str, Any]]
    trace: List[Dict[str, Any]]
    timings_ms: Dict[str, float]
```

### Memory Backends:
1. **In-Memory Store (Default):** Sliding window store holding the last `N` turns (default: 12 turns) per session ID. Ideal for single-instance fast local setups.
2. **Redis Persistence (`VOICE_MEMORY_BACKEND=redis`):** Persists session state across server restarts or multi-worker deployments with configurable TTL (`VOICE_REDIS_TTL_SECONDS`).

---

## 7. LLM Provider Strategy & Prompt Engineering

The system abstracts LLM operations via `LLMClient` in `voice_assistant/providers/llm.py`, allowing seamless switching between providers via `.env`:

| Provider Selector | Supported Models | Base URL Configuration |
| :--- | :--- | :--- |
| **`groq`** (Default) | `llama-3.3-70b-versatile`, `llama3-8b-8192` | `https://api.groq.com/openai/v1` |
| **`gemini`** | `gemini-2.0-flash`, `gemini-1.5-flash` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| **`openai-compatible`** | Local vLLM, Ollama, LM Studio, Azure OpenAI | Custom `VOICE_LLM_BASE_URL` |

---

## 8. Frontend UI / UX Architecture

The frontend is a single-page web app built with modern glassmorphic aesthetics:
* **Duplex Hands-Free Mode:** Pressing "Voice Mode" initiates hands-free listening. The app monitors microphone audio levels using Web Audio API analyzer nodes, automatically sends audio when silence is detected after speech, plays the assistant's voice response, and automatically re-arms the microphone.
* **Barge-in / User Interruption Handling:** If the assistant is currently speaking and the user begins talking, the browser instantly stops the current audio playback element, maintaining session context for the new query.
* **LangGraph Trace Visualizer:** Expandable real-time visual execution panel displaying execution timings (in milliseconds) and status pills for every active agent node in the graph (`input_agent`, `intent_agent`, `answer_agent`, `speech_agent`, etc.).

---

## 9. Verification & Quality Assurance

The codebase includes an offline verification script (`scripts/verify_flows.py`) that tests all critical system paths without requiring active API keys:

```bash
python scripts/verify_flows.py
```

### Verified Subsystems:
* LangGraph structure and edge compilation
* No-key fallback graceful handling
* Mocked LLM answer & review logic
* Clarification routing branch verification
* Mocked Sarvam STT and TTS pipeline
* Starlette REST API endpoints (`/voice/api/config`, `/voice/api/chat`, `/voice/api/voice`)

---

## 10. Operational Deployment & Environment Setup

### Environment Variables (`.env`) Reference:

```bash
# Server Port
PORT=8081

# LLM Provider Configuration
VOICE_LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
VOICE_LLM_MODEL=llama-3.3-70b-versatile

# Sarvam Speech API Configuration
SARVAM_API_KEY=your_sarvam_api_key_here
SARVAM_STT_MODEL=saaras:v3
SARVAM_STT_MODE=codemix
SARVAM_TTS_MODEL=bulbul:v3
SARVAM_TTS_SPEAKER=shubh

# Optional Redis Configuration
VOICE_MEMORY_BACKEND=memory  # Set to 'redis' for persistent session storage
REDIS_URL=redis://localhost:6379/0
VOICE_REDIS_TTL_SECONDS=86400
```

### Quick Run Instructions:

```bash
# 1. Set up Python virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch application
python main.py
```
Open browser at `http://localhost:8081/voice`.

---

## 11. Founder Strategic Roadmap & Scalability Horizon

1. **Streaming Audio Integration (Target: <500ms Latency):** Upgrade from HTTP multipart audio uploads to WebSockets / WebRTC LiveKit streaming to stream TTS audio chunks back to the browser while the LLM generates tokens.
2. **On-Device WebAssembly Silence Detection:** Integrate client-side Silero VAD via WebAssembly to reduce unnecessary silence network packets.
3. **Enterprise Knowledge RAG Engine:** Connect `answer_agent` to an internal vector database (e.g., Qdrant / Pgvector) for domain-specific business knowledge base lookup.
4. **Multimodal Capabilities:** Expand graph state to accept visual inputs (documents/images) alongside voice queries.

---
*Document prepared for immediate executive review and project submission.*
