const state = {
  sessionId: localStorage.getItem("voiceAssistantSessionId") || "",
  mediaRecorder: null,
  audioStream: null,
  audioContext: null,
  audioSource: null,
  analyser: null,
  voiceFrame: null,
  chunks: [],
  voiceMode: false,
  recording: false,
  speechDetected: false,
  silenceStartedAt: 0,
  recordingStartedAt: 0,
  stopRequested: false,
  submitRecording: true,
  autoRestartTimer: null,
  activeAssistantAudio: null,
  assistantSpeaking: false,
  stopRecognizer: null,
  stopRecognizerActive: false,
  stopCommandHandled: false,
  noiseFloor: 0.004,
  busy: false,
  languageOptions: [],
  defaultLanguage: "",
};

const voiceActivity = {
  speechThreshold: 0.014,
  noiseMultiplier: 3,
  silenceMs: 650,
  minRecordingMs: 450,
  calibrationMs: 350,
  restartDelayMs: 450,
  maxAudioWaitMs: 15000,
};

const el = {
  chatLog: document.getElementById("chatLog"),
  chatForm: document.getElementById("chatForm"),
  textInput: document.getElementById("textInput"),
  sendBtn: document.getElementById("sendBtn"),
  recordBtn: document.getElementById("recordBtn"),
  resetBtn: document.getElementById("resetBtn"),
  languageSelect: document.getElementById("languageSelect"),
  runtimeStatus: document.getElementById("runtimeStatus"),
  traceList: document.getElementById("traceList"),
  recordingStatus: document.getElementById("recordingStatus"),
  meter: document.querySelector(".meter"),
};

document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) {
    window.lucide.createIcons();
  }
  updateVoiceButton();
  renderEmpty();
  loadConfig();
});

el.chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  await submitTypedMessage();
});

async function submitTypedMessage() {
  const text = el.textInput.value.trim();
  if (!text || state.busy) return;
  stopAssistantSpeech();
  clearAutoRestart();
  el.textInput.value = "";
  autoSizeInput();
  appendBubble("user", text);
  if (isVoiceStopCommand(text)) {
    stopVoiceMode({ discardCurrent: true, stopSpeech: true });
    appendBubble("assistant", "Voice assistant stopped.");
    return;
  }
  await sendText(text);
}

el.textInput.addEventListener("input", autoSizeInput);

el.textInput.addEventListener("keydown", (event) => {
  if (!isSendKey(event)) return;
  event.preventDefault();
  submitTypedMessage();
});

el.textInput.addEventListener("beforeinput", (event) => {
  if (event.inputType !== "insertLineBreak" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  submitTypedMessage();
});

el.recordBtn.addEventListener("click", async () => {
  if (state.assistantSpeaking) {
    state.voiceMode = true;
    stopAssistantSpeech();
    clearAutoRestart();
    updateVoiceButton();
    if (!state.recording && !state.busy) await startRecording();
    return;
  }
  if (state.voiceMode) {
    stopVoiceMode({ stopSpeech: true });
    return;
  }
  if (state.busy) return;
  await startVoiceMode();
});

el.resetBtn.addEventListener("click", async () => {
  stopVoiceMode({ discardCurrent: true });
  if (state.sessionId) {
    await fetch("/voice/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId }),
    });
  }
  state.sessionId = "";
  localStorage.removeItem("voiceAssistantSessionId");
  el.chatLog.innerHTML = "";
  el.traceList.innerHTML = "";
  renderEmpty();
  updateVoiceButton();
});

async function loadConfig() {
  try {
    const response = await fetch("/voice/api/config");
    const data = await response.json();
    configureLanguageSelector(data);
    renderRuntime(data);
  } catch (error) {
    renderRuntime({ status: "unavailable" });
  }
}

async function sendText(text) {
  setBusy(true, "Thinking");
  try {
    const response = await fetch("/voice/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        text,
        language: el.languageSelect.value,
        speak: false,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || "Request failed");
    handleAssistantResponse(data);
  } catch (error) {
    appendBubble("error", error.message);
  } finally {
    setBusy(false, "Ready");
  }
}

async function startVoiceMode() {
  stopAssistantSpeech();
  state.voiceMode = true;
  clearAutoRestart();
  updateVoiceButton();
  el.recordingStatus.textContent = "Listening for speech";
  await startRecording();
}

function stopVoiceMode(options = {}) {
  state.voiceMode = false;
  clearAutoRestart();
  if (state.recording) {
    stopRecording({ submit: Boolean(state.speechDetected) && !options.discardCurrent });
  }
  cleanupVoiceActivity();
  if (options.stopSpeech) stopAssistantSpeech();
  updateVoiceButton();
  if (!state.busy) el.recordingStatus.textContent = "Ready";
}

async function startRecording() {
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    appendBubble("error", "Microphone recording is not supported in this browser.");
    state.voiceMode = false;
    updateVoiceButton();
    return;
  }

  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mimeType = preferredMimeType();
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    state.mediaRecorder = recorder;
    state.audioStream = stream;
    state.chunks = [];
    state.speechDetected = false;
    state.silenceStartedAt = 0;
    state.recordingStartedAt = performance.now();
    state.stopRequested = false;
    state.submitRecording = true;
    state.noiseFloor = 0.004;

    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) state.chunks.push(event.data);
    });

    recorder.addEventListener("stop", async () => {
      stopStream(stream);
      const shouldSubmit = state.submitRecording;
      const blob = new Blob(state.chunks, { type: recorder.mimeType || "audio/webm" });
      state.chunks = [];
      state.mediaRecorder = null;
      state.audioStream = null;
      if (shouldSubmit && blob.size > 0) {
        await sendAudio(blob, { fromVoiceMode: state.voiceMode });
      } else if (state.voiceMode) {
        scheduleNextListening();
      }
    });

    recorder.start(250);
    state.recording = true;
    updateVoiceButton();
    el.recordingStatus.textContent = "Listening for speech";
    el.meter.classList.add("active");
    const monitoring = startVoiceActivityMonitor(stream);
    if (!monitoring) {
      appendBubble("error", "Automatic voice capture is not available in this browser.");
      stopVoiceMode({ discardCurrent: true });
    }
  } catch (error) {
    cleanupVoiceActivity();
    if (stream) stopStream(stream);
    state.mediaRecorder = null;
    state.audioStream = null;
    state.recording = false;
    state.stopRequested = false;
    state.voiceMode = false;
    updateVoiceButton();
    el.recordingStatus.textContent = "Ready";
    el.meter.classList.remove("active");
    appendBubble("error", error.message || "Could not access microphone.");
  }
}

function stopRecording(options = {}) {
  if (state.stopRequested) return;
  state.stopRequested = true;
  state.submitRecording = options.submit !== false;
  cleanupVoiceActivity();
  if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
    state.mediaRecorder.stop();
  }
  state.recording = false;
  updateVoiceButton();
  el.recordingStatus.textContent = state.submitRecording ? "Processing speech" : "Ready";
  el.meter.classList.remove("active");
}

function startVoiceActivityMonitor(stream) {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) return false;

  try {
    const audioContext = new AudioContext();
    const analyser = audioContext.createAnalyser();
    const source = audioContext.createMediaStreamSource(stream);
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.12;
    source.connect(analyser);

    state.audioContext = audioContext;
    state.audioSource = source;
    state.analyser = analyser;
    audioContext.resume().catch(() => {});

    const samples = new Uint8Array(analyser.fftSize);
    const monitor = () => {
      if (!state.recording || !state.analyser) return;

      state.analyser.getByteTimeDomainData(samples);
      const volume = rmsVolume(samples);
      const now = performance.now();
      const elapsed = now - state.recordingStartedAt;
      if (!state.speechDetected && elapsed <= voiceActivity.calibrationMs) {
        state.noiseFloor = state.noiseFloor * 0.85 + volume * 0.15;
      }
      const threshold = Math.max(
        voiceActivity.speechThreshold,
        state.noiseFloor * voiceActivity.noiseMultiplier,
      );

      if (volume >= threshold) {
        state.speechDetected = true;
        state.silenceStartedAt = 0;
        el.recordingStatus.textContent = "Listening";
      } else if (state.speechDetected && elapsed >= voiceActivity.minRecordingMs) {
        if (!state.silenceStartedAt) state.silenceStartedAt = now;
        el.recordingStatus.textContent = "Sending when you pause";
        if (now - state.silenceStartedAt >= voiceActivity.silenceMs) {
          stopRecording();
          return;
        }
      } else {
        el.recordingStatus.textContent = "Listening for speech";
      }

      state.voiceFrame = requestAnimationFrame(monitor);
    };

    state.voiceFrame = requestAnimationFrame(monitor);
    return true;
  } catch (error) {
    console.warn("Voice activity detection unavailable", error);
    return false;
  }
}

function rmsVolume(samples) {
  let sum = 0;
  for (const sample of samples) {
    const centered = (sample - 128) / 128;
    sum += centered * centered;
  }
  return Math.sqrt(sum / samples.length);
}

function cleanupVoiceActivity() {
  if (state.voiceFrame) {
    cancelAnimationFrame(state.voiceFrame);
    state.voiceFrame = null;
  }
  if (state.audioSource) {
    state.audioSource.disconnect();
    state.audioSource = null;
  }
  if (state.audioContext && state.audioContext.state !== "closed") {
    state.audioContext.close().catch(() => {});
  }
  state.audioContext = null;
  state.analyser = null;
}

function stopStream(stream) {
  stream.getTracks().forEach((track) => track.stop());
}

function scheduleNextListening(audioElement = null) {
  clearAutoRestart();
  if (!state.voiceMode || state.recording || state.busy) return;

  const restart = () => {
    clearAutoRestart();
    if (!state.voiceMode || state.recording || state.busy) return;
    el.recordingStatus.textContent = "Listening again";
    startRecording();
  };

  if (!audioElement) {
    el.recordingStatus.textContent = "Listening again";
    state.autoRestartTimer = window.setTimeout(restart, voiceActivity.restartDelayMs);
    return;
  }

  el.recordingStatus.textContent = "Assistant speaking";
  const restartAfterAudio = () => {
    if (state.activeAssistantAudio === audioElement) {
      state.activeAssistantAudio = null;
      state.assistantSpeaking = false;
      state.stopCommandHandled = false;
      stopStopCommandListener();
      updateVoiceButton();
    }
    clearAutoRestart();
    state.autoRestartTimer = window.setTimeout(restart, voiceActivity.restartDelayMs);
  };
  audioElement.addEventListener("ended", restartAfterAudio, { once: true });
  audioElement.addEventListener("error", restartAfterAudio, { once: true });
  audioElement.addEventListener("abort", restartAfterAudio, { once: true });
  state.autoRestartTimer = window.setTimeout(restart, voiceActivity.maxAudioWaitMs);
}

function clearAutoRestart() {
  if (!state.autoRestartTimer) return;
  window.clearTimeout(state.autoRestartTimer);
  state.autoRestartTimer = null;
}

function updateVoiceButton() {
  el.recordBtn.classList.toggle("recording", state.voiceMode);
  el.recordBtn.disabled = state.busy && !state.voiceMode && !state.recording;
  el.recordBtn.title = state.assistantSpeaking
    ? "Interrupt assistant and listen"
    : state.voiceMode
      ? "Stop hands-free voice mode"
      : "Start hands-free voice mode";
  el.recordBtn.querySelector("span").textContent = state.assistantSpeaking
    ? "Interrupt"
    : state.voiceMode
    ? state.recording
      ? "Stop voice"
      : "Voice on"
    : "Voice mode";
}

async function sendAudio(blob, options = {}) {
  stopAssistantSpeech();
  setBusy(true, "Transcribing");
  const form = new FormData();
  form.append("audio", blob, audioFilename(blob.type));
  form.append("session_id", state.sessionId);
  form.append("language", el.languageSelect.value);
  form.append("mode", selectedSttMode());
  form.append("speak", "true");

  let assistantAudio = null;
  try {
    const response = await fetch("/voice/api/voice", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || "Voice request failed");
    const transcript = data.transcript && data.transcript.transcript;
    if (transcript) appendBubble("user", transcript, { label: "Transcript" });
    assistantAudio = handleAssistantResponse(data);
  } catch (error) {
    appendBubble("error", error.message);
    if (options.fromVoiceMode && !String(error.message || "").includes("transcribed")) {
      state.voiceMode = false;
      updateVoiceButton();
    }
  } finally {
    setBusy(false, "Ready");
    if (options.fromVoiceMode && state.voiceMode) {
      scheduleNextListening(assistantAudio);
    }
  }
}

function handleAssistantResponse(data) {
  if (data.session_id) {
    state.sessionId = data.session_id;
    localStorage.setItem("voiceAssistantSessionId", state.sessionId);
  }
  const text = data.message && data.message.content ? data.message.content : "";
  const assistantAudio = appendBubble("assistant", text, { audio: data.audio, language: data.language, totalMs: data.total_ms });
  renderTrace(data.trace || []);
  handleControlAction(data.control);
  return assistantAudio;
}

function appendBubble(role, text, meta = {}) {
  removeEmpty();
  const bubble = document.createElement("article");
  bubble.className = `bubble ${role}`;

  const metaRow = document.createElement("div");
  metaRow.className = "bubble-meta";
  const left = document.createElement("span");
  left.textContent = meta.label || (role === "user" ? "You" : role === "assistant" ? "Assistant" : "Error");
  const right = document.createElement("span");
  right.textContent = meta.totalMs ? `${Math.round(meta.totalMs)} ms` : "";
  metaRow.append(left, right);

  const content = document.createElement("div");
  content.textContent = text || "";
  bubble.append(metaRow, content);

  if (meta.audio && meta.audio.audio_base64) {
    if (role === "assistant") stopAssistantSpeech();
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.src = `data:${meta.audio.mime_type || "audio/wav"};base64,${meta.audio.audio_base64}`;
    bubble.appendChild(audio);
    if (role === "assistant") {
      state.activeAssistantAudio = audio;
      state.assistantSpeaking = true;
      state.stopCommandHandled = false;
      updateVoiceButton();
      startStopCommandListener();
      audio.addEventListener("ended", clearAssistantAudio, { once: true });
      audio.addEventListener("pause", clearAssistantAudio, { once: true });
      audio.addEventListener("error", clearAssistantAudio, { once: true });
    }
    audio.play().catch(() => audio.dispatchEvent(new Event("error")));
    bubble.audioElement = audio;
  }

  el.chatLog.appendChild(bubble);
  el.chatLog.scrollTop = el.chatLog.scrollHeight;
  return bubble.audioElement || null;
}

function stopAssistantSpeech() {
  clearAutoRestart();
  const audios = el.chatLog.querySelectorAll(".bubble.assistant audio");
  audios.forEach((audio) => {
    if (!audio.paused) audio.pause();
    audio.currentTime = 0;
  });
  state.activeAssistantAudio = null;
  state.assistantSpeaking = false;
  state.stopCommandHandled = false;
  stopStopCommandListener();
  updateVoiceButton();
}

function clearAssistantAudio(event) {
  if (state.activeAssistantAudio !== event.currentTarget) return;
  state.activeAssistantAudio = null;
  state.assistantSpeaking = false;
  state.stopCommandHandled = false;
  stopStopCommandListener();
  updateVoiceButton();
}

function handleControlAction(control) {
  if (!control || control.action !== "stop_voice_mode") return;
  stopVoiceMode({ discardCurrent: true, stopSpeech: true });
  el.recordingStatus.textContent = "Voice assistant stopped";
}

function startStopCommandListener() {
  if (!state.voiceMode || state.stopRecognizerActive) return;
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Recognition) return;

  const recognizer = new Recognition();
  recognizer.lang = el.languageSelect.value && el.languageSelect.value !== "auto" ? el.languageSelect.value : "en-IN";
  recognizer.continuous = true;
  recognizer.interimResults = true;

  recognizer.addEventListener("result", (event) => {
    if (state.stopCommandHandled) return;
    let transcript = "";
    for (let index = event.resultIndex; index < event.results.length; index += 1) {
      transcript += event.results[index][0].transcript;
    }
    if (!isVoiceStopCommand(transcript)) return;
    state.stopCommandHandled = true;
    appendBubble("user", "stop voice assistant", { label: "Voice command" });
    stopVoiceMode({ discardCurrent: true, stopSpeech: true });
    appendBubble("assistant", "Voice assistant stopped.");
    el.recordingStatus.textContent = "Voice assistant stopped";
  });

  recognizer.addEventListener("end", () => {
    state.stopRecognizerActive = false;
    state.stopRecognizer = null;
    if (state.voiceMode && state.assistantSpeaking && !state.stopCommandHandled) {
      window.setTimeout(startStopCommandListener, 150);
    }
  });

  try {
    recognizer.start();
    state.stopRecognizer = recognizer;
    state.stopRecognizerActive = true;
  } catch (error) {
    state.stopRecognizer = null;
    state.stopRecognizerActive = false;
  }
}

function stopStopCommandListener() {
  if (!state.stopRecognizer) return;
  try {
    state.stopRecognizer.stop();
  } catch (error) {
    state.stopRecognizer.abort();
  }
  state.stopRecognizer = null;
  state.stopRecognizerActive = false;
}

function renderTrace(trace) {
  el.traceList.innerHTML = "";
  trace.forEach((item) => {
    const row = document.createElement("li");
    const title = document.createElement("div");
    title.className = "trace-name";

    const name = document.createElement("span");
    name.textContent = String(item.agent || "").replaceAll("_", " ");
    const pill = document.createElement("span");
    pill.className = `pill ${item.status === "ok" ? "ok" : ""}`;
    pill.textContent = item.duration_ms == null ? item.status || "ok" : `${Math.round(item.duration_ms)} ms`;

    const summary = document.createElement("div");
    summary.className = "trace-summary";
    summary.textContent = item.summary || "";

    title.append(name, pill);
    row.append(title, summary);
    el.traceList.appendChild(row);
  });
}

function renderRuntime(data) {
  const memoryBackend = data.memory_backend && data.memory_backend !== "memory" ? ` / ${data.memory_backend}` : "";
  const rows = [
    ["LLM", data.llm_configured ? `${data.llm_provider} / ${data.llm_model}` : "Key missing"],
    ["LangGraph", graphSummary(data.langgraph)],
    ["STT", data.sarvam_configured ? data.stt_model : "Sarvam key missing"],
    ["TTS", data.tts_enabled ? `${data.tts_model} / ${data.tts_speaker}` : "Off"],
    ["Memory", `${data.memory_max_turns || 0} turns${memoryBackend}`],
  ];
  el.runtimeStatus.innerHTML = "";
  rows.forEach(([label, value]) => {
    const row = document.createElement("div");
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = value;
    row.append(dt, dd);
    el.runtimeStatus.appendChild(row);
  });
}

function graphSummary(langgraph) {
  if (!langgraph || !Array.isArray(langgraph.nodes)) return "Unavailable";
  const conditionalCount = Array.isArray(langgraph.conditional_edges) ? langgraph.conditional_edges.length : 0;
  const agentGraphs = langgraph.agent_graphs || {};
  const nestedNodes = Object.values(agentGraphs).reduce((total, graph) => {
    return total + (Array.isArray(graph.nodes) ? graph.nodes.length : 0);
  }, 0);
  return `${langgraph.nodes.length} top / ${nestedNodes} inner / ${conditionalCount} routes`;
}

function isSendKey(event) {
  if (event.shiftKey || event.isComposing) return false;
  return event.key === "Enter" || event.code === "Enter" || event.code === "NumpadEnter";
}

function isVoiceStopCommand(text) {
  const normalized = text.toLowerCase().replace(/[^a-z0-9\u0900-\u097f]+/g, " ").trim();
  const compact = ` ${normalized} `;
  const stopPhrases = [
    "stop voice assistant",
    "stop the voice assistant",
    "stop assistant",
    "stop voice",
    "voice assistant stop",
    "turn off voice assistant",
    "turn off voice mode",
    "disable voice assistant",
    "voice mode off",
    "stop listening",
    "band karo",
    "voice assistant band karo",
    "assistant band karo",
    "बस करो",
    "बंद करो",
    "वॉइस असिस्टेंट बंद करो",
    "आवाज बंद करो",
  ];
  return stopPhrases.some((phrase) => compact.includes(` ${phrase} `));
}

function configureLanguageSelector(data) {
  const options = Array.isArray(data.language_options) ? data.language_options : [];
  state.languageOptions = options;
  state.defaultLanguage = data.default_language_selector || (options[0] && options[0].value) || "";
  el.languageSelect.innerHTML = "";
  options.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.value;
    option.textContent = item.label;
    option.dataset.sttMode = item.stt_mode || "";
    if (item.value === state.defaultLanguage) option.selected = true;
    el.languageSelect.appendChild(option);
  });
}

function selectedSttMode() {
  const selected = el.languageSelect.options[el.languageSelect.selectedIndex];
  if (selected && selected.dataset.sttMode) return selected.dataset.sttMode;
  const match = state.languageOptions.find((item) => item.value === el.languageSelect.value);
  return match && match.stt_mode ? match.stt_mode : "";
}

function setBusy(busy, label) {
  state.busy = busy;
  el.sendBtn.disabled = busy;
  updateVoiceButton();
  el.recordingStatus.textContent = label;
}

function autoSizeInput() {
  el.textInput.style.height = "auto";
  el.textInput.style.height = `${Math.min(el.textInput.scrollHeight, 150)}px`;
}

function preferredMimeType() {
  const options = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  return options.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function audioFilename(type) {
  if (type.includes("mp4")) return "speech.m4a";
  if (type.includes("ogg")) return "speech.ogg";
  return "speech.webm";
}

function renderEmpty() {
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.textContent = "No messages yet";
  el.chatLog.appendChild(empty);
}

function removeEmpty() {
  const empty = el.chatLog.querySelector(".empty-state");
  if (empty) empty.remove();
}
