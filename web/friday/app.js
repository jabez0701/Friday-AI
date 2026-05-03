const body = document.body;
const shell = document.querySelector(".shell");
const brainGate = document.getElementById("brainGate");
const chooseLocal = document.getElementById("chooseLocal");
const chooseApi = document.getElementById("chooseApi");
const localPanel = document.getElementById("localPanel");
const apiPanel = document.getElementById("apiPanel");
const continueLocal = document.getElementById("continueLocal");
const continueApi = document.getElementById("continueApi");
const providerSelect = document.getElementById("providerSelect");
const apiKeyInput = document.getElementById("apiKeyInput");
const modelInput = document.getElementById("modelInput");
const brainError = document.getElementById("brainError");
const chat = document.getElementById("chat");
const text = document.getElementById("text");
const sendBtn = document.getElementById("sendBtn");
const micBtn = document.getElementById("micBtn");
const modeToggle = document.getElementById("modeToggle");
const voiceStage = document.querySelector(".voice-stage");
const pillModel  = document.getElementById("pill-model");
const settingsBtn    = document.getElementById("settingsBtn");
const settingsDrawer = document.getElementById("settingsDrawer");
const settingsClose  = document.getElementById("settingsClose");
const swLocal        = document.getElementById("swLocal");
const swApi          = document.getElementById("swApi");
const swLocalPanel   = document.getElementById("swLocalPanel");
const swApiPanel     = document.getElementById("swApiPanel");
const swProviderSelect = document.getElementById("swProviderSelect");
const swModelInput   = document.getElementById("swModelInput");
const swApiKey       = document.getElementById("swApiKey");
const swError        = document.getElementById("swError");
const swApply        = document.getElementById("swApply");
const lmHealthDot    = document.getElementById("lmHealthDot");
const lmHealthLabel  = document.getElementById("lmHealthLabel");
const lmRecheck      = document.getElementById("lmRecheck");
const vaultPathLabel = document.getElementById("vaultPathLabel");
const vaultPickBtn   = document.getElementById("vaultPickBtn");
const vaultNote      = document.getElementById("vaultNote");
const hint = document.getElementById("hint");
const subhint = document.getElementById("subhint");
const stateBadge = document.getElementById("stateBadge");
const transcriptText = document.getElementById("transcriptText");
const latestReplyCard = document.getElementById("latestReplyCard");
const latestReply = latestReplyCard.querySelector(".meta-text");
const pillNet = document.getElementById("pill-net");
const pillLlm = document.getElementById("pill-llm");
const providerLabel = document.getElementById("providerLabel");
const tts = document.getElementById("tts");

const viz = document.getElementById("viz");
const vctx = viz.getContext("2d");
const particlesCanvas = document.getElementById("particles");
const pctx = particlesCanvas.getContext("2d");

// ── Session management ──────────────────────────────────────────────────────
// Always start a fresh session on page load — no carryover from previous tabs.
// Chat history is stored separately in localStorage by the history system below.
let sessionId = crypto.randomUUID();
let brainChoice = "local";
let currentConfig = {
  mode: "local",
  provider: "",
  api_key: "",
  model: "",
};

let appMode = "voice";
let uiState = "idle";
let isRecording = false;
let isBusy = false;

let audioCtx = null;
let analyser = null;
let micSourceNode = null;
let ttsSourceNode = null;
let stream = null;
let mediaRecorder = null;
let recordedChunks = [];
let visualSource = null;
let blurTimer = null;
let smoothedEnergy = 0.16;
let smoothedPlaybackEnergy = 0.16;
let particleSeed = 0;

const particles = Array.from({ length: 22 }, (_, index) => ({
  angle: (Math.PI * 2 * index) / 22,
  radius: 54 + ((index % 7) * 14),
  speed: 0.0007 + ((index % 5) * 0.00022),
  size: 1.4 + ((index % 4) * 0.8),
  alpha: 0.22 + ((index % 6) * 0.05),
  offset: index * 28,
}));

const DEFAULT_PROVIDER_MODELS = {
  openai: "gpt-4o-mini",
  groq: "llama-3.1-8b-instant",
  hf: "openai/gpt-oss-120b",
};

const stateCopy = {
  idle: {
    voice: {
      label: "Idle",
      hint: "Tap the mic to let Friday listen.",
      subhint: "Voice mode is active.",
    },
    text: {
      label: "Text",
      hint: "Text mode is active.",
      subhint: "Friday fades into the background while the chat dock comes forward.",
    },
  },
  listening: {
    voice: {
      label: "Listening",
      hint: "Friday is actively listening.",
      subhint: "Speak naturally, then tap the mic again to stop recording.",
    },
    text: {
      label: "Listening",
      hint: "Voice capture is active.",
      subhint: "The text dock can stay visible while Friday listens in the background.",
    },
  },
  thinking: {
    voice: {
      label: "Thinking",
      hint: "Friday is processing your request.",
      subhint: "Context retrieval and response generation are in progress.",
    },
    text: {
      label: "Thinking",
      hint: "Friday is preparing a reply.",
      subhint: "The floating chat dock stays active while the response is generated.",
    },
  },
  speaking: {
    voice: {
      label: "Speaking",
      hint: "Friday is replying out loud.",
      subhint: "The voice visualization is being driven by live playback.",
    },
    text: {
      label: "Speaking",
      hint: "Friday is speaking while text mode stays open.",
      subhint: "The visualization remains dimmed behind the floating chat dock.",
    },
  },
};

function resizeTextArea() {
  text.style.height = "auto";
  text.style.height = `${Math.min(text.scrollHeight, 116)}px`;
}

function fitCanvas() {
  // Use offsetWidth/offsetHeight instead of getBoundingClientRect so we
  // always get the rendered layout size even on first paint.
  const w     = viz.offsetWidth  || viz.closest(".signal-card").offsetWidth;
  const h     = viz.offsetHeight || viz.closest(".signal-card").offsetHeight;
  const ratio = window.devicePixelRatio || 1;

  viz.width  = Math.max(1, Math.round(w * ratio));
  viz.height = Math.max(1, Math.round(h * ratio));
  vctx.setTransform(1, 0, 0, 1, 0, 0);
  vctx.scale(ratio, ratio);

  particlesCanvas.width  = Math.max(1, Math.round(w * ratio));
  particlesCanvas.height = Math.max(1, Math.round(h * ratio));
  pctx.setTransform(1, 0, 0, 1, 0, 0);
  pctx.scale(ratio, ratio);
}

function addMsg(role, content) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = content;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function getStateCopy() {
  const perState = stateCopy[uiState] || stateCopy.idle;
  return perState[appMode] || perState.voice;
}

function applyCopy(overrides = {}) {
  const copy = getStateCopy();
  stateBadge.textContent = overrides.label || copy.label;
  hint.textContent = overrides.hint || copy.hint;
  subhint.textContent = overrides.subhint || copy.subhint;
}

function setBrainChoice(nextChoice) {
  brainChoice = nextChoice;
  chooseLocal.classList.toggle("is-active", nextChoice === "local");
  chooseApi.classList.toggle("is-active", nextChoice === "api");
  localPanel.classList.toggle("is-hidden", nextChoice !== "local");
  apiPanel.classList.toggle("is-hidden", nextChoice !== "api");
  brainError.textContent = "";
}

function setUiState(nextState, overrides = {}) {
  uiState = nextState;
  body.dataset.state = nextState;
  shell.dataset.state = nextState;
  applyCopy(overrides);
}

function setMode(nextMode, options = {}) {
  const { focusInput = false, preserveFocus = false } = options;
  appMode = nextMode;

  body.dataset.mode = nextMode;
  shell.dataset.mode = nextMode;
  // modeToggle is hidden in unified UI — label update removed

  if (focusInput) {
    requestAnimationFrame(() => text.focus());
  } else if (nextMode === "voice" && !preserveFocus) {
    text.blur();
  }

  applyCopy();
}

async function apiStatus() {
  try {
    const res = await fetch("/api/status", { cache: "no-store" });
    return await res.json();
  } catch {
    return { internet: navigator.onLine, openai_key_set: false, tts: false };
  }
}

async function saveConfig(config) {
  const res = await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, config }),
  });

  // v0.2 fix: surface server-side validation errors (e.g. missing API key)
  if (!res.ok) {
    let detail = `Server error ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch { /* ignore */ }
    throw new Error(detail);
  }

  const data = await res.json();
  sessionId = data.session_id || sessionId;
  return data.config || config;
}

function initAudioCtx() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }

  if (!analyser) {
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.85;
  }
}

function setVisualSource(type) {
  visualSource = type;
}

function updateSignalEnergy(level) {
  const clamped = Math.max(0, Math.min(1, level));
  const scale = 1 + (clamped * 0.18);
  const glow = 0.3 + (clamped * 0.95);
  const ringBreath = 1 + (clamped * 0.08);

  body.style.setProperty("--signal-energy", clamped.toFixed(3));
  body.style.setProperty("--orb-scale", scale.toFixed(3));
  body.style.setProperty("--orb-glow", glow.toFixed(3));
  body.style.setProperty("--ring-breath", ringBreath.toFixed(3));
}

function clearMicInput() {
  if (micSourceNode) {
    try {
      micSourceNode.disconnect();
    } catch {
      // noop
    }
  }
  micSourceNode = null;

  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }
  stream = null;
}

function stopRecording() {
  return new Promise((resolve) => {
    const recorder = mediaRecorder;
    const blobType = recorder && recorder.mimeType ? recorder.mimeType : "audio/webm";

    const finish = () => {
      clearMicInput();
      setVisualSource(null);
      resolve(new Blob(recordedChunks, { type: blobType }));
    };

    if (!recorder || recorder.state === "inactive") {
      mediaRecorder = null;
      finish();
      return;
    }

    recorder.onstop = () => {
      mediaRecorder = null;
      finish();
    };
    recorder.stop();
  });
}

function getSynthWave(now, index, totalBars) {
  const angle = (index / totalBars) * Math.PI * 2;
  if (uiState === "thinking") return 0.18 + 0.22 * (Math.sin(now * 0.003 + angle * 3) + 1);
  if (uiState === "idle")     return 0.06 + 0.06 * (Math.sin(now * 0.0012 + angle * 2) + 1);
  return 0.1 + 0.12 * (Math.sin(now * 0.002 + angle * 2.5) + 1);
}

function readAudioEnergy(buffer) {
  if (!buffer) return 0;
  let sum = 0;
  for (let i = 0; i < buffer.length; i++) sum += buffer[i];
  return sum / buffer.length / 255;
}

// ── Visualizer constants ─────────────────────────────────────────────────────
const ORB_RADIUS = 98;
const BAR_COUNT  = 140;
const BAR_MIN    = 2;
const BAR_MAX    = 36;
const BAR_WIDTH  = 1.4;

// ── Minimal line face system ────────────────────────────────────────────────
// Inspired by the "minimal face" concept: thin strokes, clean aesthetic.
// ─ ─  neutral eyes that blink/glance, expand to curves for expressions.
// States + random idle emotions all drawn with lines only — no fills.

const IDLE_EMOTIONS  = ["neutral","neutral","neutral","neutral","curious","cool","love","confused","shrug"];
let   faceEmotion    = "neutral";
let   emotionTimer   = 6000 + Math.random() * 8000;
let   eyeBlink       = 0;
let   blinkTarget    = 0;
let   blinkTimer     = 2500 + Math.random() * 3000;
let   glanceX        = 0;
let   glanceTarget   = 0;
let   glanceTimer    = 4000 + Math.random() * 5000;
let   tiltAngle      = 0;
let   tiltTarget     = 0;
let   bounceY        = 0;
let   dotPhase       = 0;
let   celebScale     = 1;    // for celebrate / pop-in effects

// ————————————— helpers —————————————
function stroke(ctx, color, width, cap = "round") {
  ctx.strokeStyle = color;
  ctx.lineWidth   = width;
  ctx.lineCap     = cap;
  ctx.stroke();
}

function line(ctx, x1, y1, x2, y2) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
}

// Perfect flat dash eye — exactly like the reference image: ─ ─
function dashEye(ctx, ex, ey, w, openness, color, lw) {
  // Always draw as a flat horizontal line — just scale width with openness for blink
  const hw = w * Math.max(0.05, openness);
  line(ctx, ex - hw, ey, ex + hw, ey);
  stroke(ctx, color, lw);
}

// ————————————— tick —————————————
function tickPetState(now, dt) {
  dotPhase = now * 0.003;

  // blink
  if (uiState === "idle" || uiState === "speaking") {
    blinkTimer -= dt;
    if (blinkTimer <= 0) {
      blinkTarget = blinkTarget === 0 ? 1 : 0;
      blinkTimer  = blinkTarget === 1 ? 90 : (1800 + Math.random() * 3000);
    }
  } else { blinkTarget = 0; }
  eyeBlink += (blinkTarget - eyeBlink) * 0.32;

  // glance
  if (uiState === "idle") {
    glanceTimer -= dt;
    if (glanceTimer <= 0) {
      glanceTarget = (Math.random() - 0.5) * 14;
      glanceTimer  = 3500 + Math.random() * 5000;
    }
  } else { glanceTarget = 0; }
  glanceX += (glanceTarget - glanceX) * 0.04;

  // idle emotion cycle
  if (uiState === "idle") {
    emotionTimer -= dt;
    if (emotionTimer <= 0) {
      faceEmotion  = IDLE_EMOTIONS[Math.floor(Math.random() * IDLE_EMOTIONS.length)];
      emotionTimer = 5000 + Math.random() * 9000;
      tiltTarget   = (faceEmotion === "curious" || faceEmotion === "confused") ? (Math.random() > 0.5 ? 1 : -1) * 0.15 : 0;
      if (faceEmotion === "celebrate" || faceEmotion === "love") celebScale = 1.35;
    }
    tiltAngle  += (tiltTarget  - tiltAngle)  * 0.04;
    celebScale += (1 - celebScale) * 0.07;
  } else {
    tiltAngle  += (0 - tiltAngle)  * 0.1;
    celebScale += (1 - celebScale) * 0.1;
    faceEmotion = "neutral";
  }

  bounceY = uiState === "speaking" ? Math.sin(now * 0.007) * 3.5 : 0;
}

// ————————————— draw —————————————
function drawPetFace(ctx, cx, cy, now) {
  const r   = ORB_RADIUS;
  const sep = r * 0.3;       // eye separation
  const ew  = r * 0.18;      // eye half-width
  const eh  = r * 0.1;       // eye arch height (minimal)
  const ey0 = cy + bounceY - r * 0.06;   // eye Y baseline
  const fg  = "rgba(200,213,197,0.88)";
  const lw  = 2.2;

  ctx.save();
  ctx.translate(cx, cy + bounceY);
  ctx.rotate(tiltAngle);
  ctx.translate(-cx, -(cy + bounceY));

  // ──────────────────────────── THINKING: orbit dots ──────────────────────────────
  if (uiState === "thinking") {
    // small dots orbiting in a circle (processing animation)
    const orbitR = r * 0.28;
    for (let d = 0; d < 6; d++) {
      const a     = (d / 6) * Math.PI * 2 + dotPhase * 1.8;
      const alpha = 0.25 + 0.75 * ((d === 0) ? 1 : Math.max(0, 1 - d * 0.18));
      const size  = 2.8 - d * 0.3;
      ctx.beginPath();
      ctx.arc(cx + Math.cos(a) * orbitR, ey0 + Math.sin(a) * orbitR * 0.55, Math.max(0.5, size), 0, Math.PI * 2);
      ctx.fillStyle = `rgba(200,213,197,${alpha.toFixed(2)})`;
      ctx.fill();
    }
    // flat dash eyes while thinking
    [-1,1].forEach(s => {
      line(ctx, cx + s*sep - ew*0.7, ey0, cx + s*sep + ew*0.7, ey0);
      stroke(ctx, "rgba(200,213,197,0.45)", 1.5);
    });

  // ──────────────────────────── LISTENING: wave brackets ────────────────────────
  } else if (uiState === "listening") {
    // normal eyes, slightly wider open
    [-1,1].forEach(s => dashEye(ctx, cx + s*sep + glanceX*0.4, ey0, ew*1.1, 1 - eyeBlink, fg, lw));
    // animated wave brackets on sides ( ) that pulse
    [-1,1].forEach(s => {
      const pulse = 0.35 + 0.65 * Math.abs(Math.sin(now * 0.005 + s * 1.4));
      const bx    = cx + s * r * 0.7;
      ctx.beginPath();
      ctx.arc(bx, ey0, r * 0.16,
        s === -1 ? Math.PI * 0.5 : -Math.PI * 0.5,
        s === -1 ? Math.PI * 1.5 :  Math.PI * 0.5,
        s === -1
      );
      stroke(ctx, `rgba(132,169,140,${(pulse*0.6).toFixed(2)})`, 1.6);
    });

  // ──────────────────────────── SPEAKING: happy arcs + mouth ───────────────────────
  } else if (uiState === "speaking") {
    [-1,1].forEach(s => {
      const ex = cx + s * sep;
      if (eyeBlink > 0.55) {
        line(ctx, ex - ew, ey0, ex + ew, ey0);
        stroke(ctx, fg, lw);
      } else {
        // happy ^_^ arc
        ctx.beginPath();
        ctx.arc(ex, ey0 + eh * 0.6, ew * 0.9, Math.PI, 0, true);
        stroke(ctx, fg, lw);
      }
    });
    // animated mouth wave
    ctx.beginPath();
    const mw = r * 0.24;
    ctx.moveTo(cx - mw, cy + bounceY + r * 0.3);
    for (let x = -mw; x <= mw; x += 1.5) {
      ctx.lineTo(cx + x, cy + bounceY + r * 0.3 + Math.sin((x / mw) * Math.PI + now * 0.012) * r * 0.05);
    }
    stroke(ctx, "rgba(200,213,197,0.45)", 1.8);

  // ──────────────────────────── IDLE EMOTIONS ─────────────────────────────────────
  } else {

    if (faceEmotion === "cool") {
      // — cool shades: flat rectangles over eyes
      [-1,1].forEach(s => {
        const ex = cx + s * sep + glanceX;
        ctx.beginPath();
        ctx.roundRect(ex - ew * 1.1, ey0 - eh * 1.6, ew * 2.2, eh * 2.4, 3);
        stroke(ctx, fg, lw);
        // lens fill
        ctx.beginPath();
        ctx.roundRect(ex - ew * 1.1, ey0 - eh * 1.6, ew * 2.2, eh * 2.4, 3);
        ctx.fillStyle = "rgba(132,169,140,0.2)";
        ctx.fill();
      });
      // bridge
      line(ctx, cx - sep + ew * 1.1, ey0 - eh * 0.4, cx + sep - ew * 1.1, ey0 - eh * 0.4);
      stroke(ctx, "rgba(200,213,197,0.5)", 1.4);

    } else if (faceEmotion === "love") {
      // heart eyes
      [-1,1].forEach(s => {
        const ex = cx + s * sep + glanceX;
        const hs = ew * 0.9 * celebScale;
        // draw heart with two arcs + lines
        ctx.beginPath();
        ctx.moveTo(ex, ey0 + hs * 0.5);
        ctx.bezierCurveTo(ex - hs, ey0 - hs * 0.2, ex - hs * 1.4, ey0 + hs * 0.6, ex, ey0 + hs * 1.4);
        ctx.bezierCurveTo(ex + hs * 1.4, ey0 + hs * 0.6, ex + hs, ey0 - hs * 0.2, ex, ey0 + hs * 0.5);
        stroke(ctx, fg, lw - 0.4);
      });

    } else if (faceEmotion === "confused") {
      const exL = cx - sep + glanceX;
      const exR = cx + sep + glanceX;
      dashEye(ctx, exL, ey0, ew, 1 - eyeBlink, fg, lw);
      // squiggly right eye
      ctx.beginPath();
      ctx.moveTo(exR - ew, ey0);
      for (let i = 0; i <= 4; i++) {
        const px = exR - ew + (i / 4) * ew * 2;
        const py = ey0 + (i % 2 === 0 ? -eh * 0.7 : eh * 0.7);
        ctx.lineTo(px, py);
      }
      stroke(ctx, fg, lw);
      // ? mark
      ctx.font = `${r * 0.2}px sans-serif`;
      ctx.fillStyle = "rgba(200,213,197,0.5)";
      ctx.textAlign = "center";
      ctx.fillText("?", cx + r * 0.55, cy + bounceY - r * 0.35);

    } else if (faceEmotion === "shrug") {
      [-1,1].forEach(s => dashEye(ctx, cx + s*sep + glanceX, ey0, ew, 1 - eyeBlink, fg, lw));
      // wavy mouth
      ctx.beginPath();
      ctx.moveTo(cx - ew, cy + bounceY + r * 0.28);
      ctx.quadraticCurveTo(cx, cy + bounceY + r * 0.22, cx + ew, cy + bounceY + r * 0.28);
      stroke(ctx, "rgba(200,213,197,0.55)", 1.8);
      // shrug arms (two tilted lines)
      [-1,1].forEach(s => {
        line(ctx, cx + s * r * 0.22, cy + bounceY + r * 0.18,
                  cx + s * r * 0.48, cy + bounceY + r * 0.06);
        stroke(ctx, "rgba(200,213,197,0.4)", 1.5);
      });

    } else if (faceEmotion === "celebrate") {
      // happy arc eyes + sparkles
      [-1,1].forEach(s => {
        const ex = cx + s * sep;
        ctx.beginPath();
        ctx.arc(ex, ey0 + eh * 0.5, ew * 0.9, Math.PI, 0, true);
        stroke(ctx, fg, lw);
      });
      // 4 small sparkle lines
      const t = now * 0.003;
      for (let i = 0; i < 4; i++) {
        const a  = (i / 4) * Math.PI * 2 + t;
        const d  = r * (0.7 + 0.1 * Math.sin(t * 2 + i));
        const sx = cx + Math.cos(a) * d;
        const sy = cy + bounceY + Math.sin(a) * d * 0.7;
        const sl = r * 0.08;
        line(ctx, sx - sl * Math.cos(a + 0.5), sy - sl * Math.sin(a + 0.5),
                  sx + sl * Math.cos(a + 0.5), sy + sl * Math.sin(a + 0.5));
        stroke(ctx, `rgba(200,213,197,${(0.4 + 0.4 * Math.abs(Math.sin(t + i))).toFixed(2)})`, 1.5);
      }

    } else {
      // neutral — two perfect flat dashes
      [-1,1].forEach(s => dashEye(ctx, cx + s*sep + glanceX, ey0, ew, 1 - eyeBlink, fg, lw));
    }
  }

  ctx.restore();
}

function drawThinkingParticles(now, width, height, energy) {
  pctx.clearRect(0, 0, width, height);
  if (uiState !== "thinking") return;
  const cx = width / 2;
  const cy = height / 2;
  const glowRadius = ORB_RADIUS + 44 + energy * 28;
  const glow = pctx.createRadialGradient(cx, cy, ORB_RADIUS, cx, cy, glowRadius);
  glow.addColorStop(0, `rgba(132,169,140,${(0.1 + energy * 0.08).toFixed(3)})`);
  glow.addColorStop(1, "rgba(132,169,140,0)");
  pctx.beginPath();
  pctx.arc(cx, cy, glowRadius, 0, Math.PI * 2);
  pctx.fillStyle = glow;
  pctx.fill();
}

let _lastNow = 0;

function drawViz(now) {
  const dt     = now - _lastNow;
  _lastNow     = now;
  const width  = viz.clientWidth;
  const height = viz.clientHeight;
  vctx.clearRect(0, 0, width, height);

  const cx = width  / 2;
  const cy = height / 2;

  // Tick pet animations
  tickPetState(now, dt);

  // ── Audio energy ──────────────────────────────────────────────────────────
  const buffer = analyser ? new Uint8Array(analyser.frequencyBinCount) : null;
  let liveEnergy = 0;
  if (buffer && visualSource) {
    analyser.getByteFrequencyData(buffer);
    liveEnergy = readAudioEnergy(buffer);
  }
  const syntheticEnergy = uiState === "thinking"
    ? 0.32 + 0.14 * (Math.sin(now * 0.0026) + 1)
    : 0.06 + 0.05 * (Math.sin(now * 0.0014) + 1);
  const targetEnergy = visualSource ? liveEnergy : syntheticEnergy;
  smoothedEnergy += (targetEnergy - smoothedEnergy) * 0.1;
  updateSignalEnergy(uiState === "speaking" ? smoothedEnergy : smoothedEnergy * 0.7);

  // ── Waveform spokes ───────────────────────────────────────────────────────────
  for (let i = 0; i < BAR_COUNT; i++) {
    const angle = (i / BAR_COUNT) * Math.PI * 2 - Math.PI / 2;
    let intensity;
    if (buffer && visualSource) {
      const idx = Math.floor((i / BAR_COUNT) * (buffer.length * 0.6));
      intensity  = buffer[idx] / 255;
    } else {
      intensity = getSynthWave(now, i, BAR_COUNT);
    }
    intensity = Math.max(0.04, intensity);
    const barLen     = BAR_MIN + intensity * (BAR_MAX - BAR_MIN) * Math.max(0.18, smoothedEnergy * 5);
    const clampedLen = Math.min(barLen, BAR_MAX);
    const alpha      = 0.2 + (clampedLen / BAR_MAX) * 0.6;

    const x1 = cx + Math.cos(angle) * (ORB_RADIUS + 5);
    const y1 = cy + Math.sin(angle) * (ORB_RADIUS + 5);
    const x2 = cx + Math.cos(angle) * (ORB_RADIUS + 5 + clampedLen);
    const y2 = cy + Math.sin(angle) * (ORB_RADIUS + 5 + clampedLen);

    vctx.beginPath();
    vctx.strokeStyle = `rgba(132,169,140,${alpha.toFixed(3)})`;
    vctx.lineWidth   = BAR_WIDTH;
    vctx.lineCap     = "round";
    vctx.moveTo(x1, y1);
    vctx.lineTo(x2, y2);
    vctx.stroke();
  }

  // ── Hollow orb shell ───────────────────────────────────────────────────────
  // Subtle inner glow (not a solid fill — frosted glass effect)
  const innerGlow = vctx.createRadialGradient(cx, cy - ORB_RADIUS * 0.15, 0, cx, cy, ORB_RADIUS);
  innerGlow.addColorStop(0,    "rgba(200,220,210, 0.06)");
  innerGlow.addColorStop(0.65, "rgba(82,121,111,  0.04)");
  innerGlow.addColorStop(1,    "rgba(53,79,82,    0.18)");
  vctx.beginPath();
  vctx.arc(cx, cy, ORB_RADIUS, 0, Math.PI * 2);
  vctx.fillStyle = innerGlow;
  vctx.fill();

  // Outer soft energy glow
  const glowR   = ORB_RADIUS * (1 + smoothedEnergy * 0.3);
  const orbGlow = vctx.createRadialGradient(cx, cy, ORB_RADIUS * 0.7, cx, cy, glowR * 1.6);
  orbGlow.addColorStop(0, `rgba(82,121,111,${(0.1 + smoothedEnergy * 0.12).toFixed(3)})`);
  orbGlow.addColorStop(1,  "rgba(82,121,111,0)");
  vctx.beginPath();
  vctx.arc(cx, cy, glowR * 1.6, 0, Math.PI * 2);
  vctx.fillStyle = orbGlow;
  vctx.fill();

  // Rim — double stroke for frosted glass look
  vctx.beginPath();
  vctx.arc(cx, cy, ORB_RADIUS, 0, Math.PI * 2);
  vctx.strokeStyle = `rgba(200,213,197,${(0.12 + smoothedEnergy * 0.14).toFixed(3)})`;
  vctx.lineWidth   = 1.5;
  vctx.stroke();

  vctx.beginPath();
  vctx.arc(cx, cy, ORB_RADIUS - 3, 0, Math.PI * 2);
  vctx.strokeStyle = `rgba(82,121,111,${(0.08 + smoothedEnergy * 0.08).toFixed(3)})`;
  vctx.lineWidth   = 1;
  vctx.stroke();

  // Highlight arc (top-left shimmer)
  vctx.beginPath();
  vctx.arc(cx, cy, ORB_RADIUS, Math.PI * 1.1, Math.PI * 1.6);
  vctx.strokeStyle = "rgba(220,232,220, 0.22)";
  vctx.lineWidth   = 3;
  vctx.lineCap     = "round";
  vctx.stroke();

  // ── Pet face ───────────────────────────────────────────────────────────────────
  // ── Pet face ─────────────────────────────────────────────────────────────────────────────
  drawPetFace(vctx, cx, cy + bounceY, now);

  particleSeed += 1;
  drawThinkingParticles(now, particlesCanvas.clientWidth, particlesCanvas.clientHeight, smoothedEnergy);
  requestAnimationFrame(drawViz);
}

async function startMicVizAndRecord() {
  initAudioCtx();
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }

  stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      sampleRate: 16000,    // Whisper works best at 16 kHz
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    }
  });

  micSourceNode = audioCtx.createMediaStreamSource(stream);
  micSourceNode.connect(analyser);
  setVisualSource("mic");

  recordedChunks = [];

  // Prefer wav-capable formats; fall back to webm
  const preferredTypes = [
    "audio/wav",
    "audio/wave",
    "audio/webm;codecs=pcm",
    "audio/webm;codecs=opus",
    "audio/webm",
  ];
  const mimeType = preferredTypes.find(t => MediaRecorder.isTypeSupported(t))
    || "audio/webm";

  mediaRecorder = new MediaRecorder(stream, { mimeType });
  mediaRecorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) {
      recordedChunks.push(event.data);
    }
  };
  // Request data every 250ms so we accumulate chunks continuously
  mediaRecorder.start(250);
}

async function blobToWav(blob) {
  initAudioCtx();
  const arr = await blob.arrayBuffer();
  const audioBuf = await audioCtx.decodeAudioData(arr.slice(0));
  const pcm = audioBuf.getChannelData(0);
  const sampleRate = audioBuf.sampleRate;

  const wavBuffer = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(wavBuffer);
  const writeStr = (offset, value) => {
    for (let i = 0; i < value.length; i += 1) {
      view.setUint8(offset + i, value.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + pcm.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, pcm.length * 2, true);

  let offset = 44;
  for (let i = 0; i < pcm.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    offset += 2;
  }

  return new Blob([view], { type: "audio/wav" });
}

async function playTts(url, sourceMode) {
  initAudioCtx();
  if (audioCtx.state === "suspended") await audioCtx.resume();

  if (!ttsSourceNode) {
    ttsSourceNode = audioCtx.createMediaElementSource(tts);
    ttsSourceNode.connect(analyser);
    ttsSourceNode.connect(audioCtx.destination);
  }

  setVisualSource("tts");
  setUiState("speaking");
  tts.src = url;

  return new Promise((resolve) => {
    tts.onended = () => {
      setVisualSource(null);
      resolve();
    };
    tts.onerror = () => {
      setVisualSource(null);
      resolve(); // don't block the queue on a bad chunk
    };
    tts.play().catch(() => resolve());
  });
}

async function sendMessage(rawMessage, sourceMode = "text") {
  const message = (rawMessage || "").trim();
  if (!message || isBusy) return;

  exitHistoryView();

  if (sourceMode === "voice") setMode("voice");

  isBusy = true;
  addMsg("user", message);
  updateReplyCard("Friday is preparing a reply.");
  transcriptText.textContent = sourceMode === "voice" ? message : "Text input active.";
  setUiState("thinking");

  const assistantBubble = document.createElement("div");
  assistantBubble.className = "msg assistant streaming";
  chat.appendChild(assistantBubble);
  chat.scrollTop = chat.scrollHeight;

  let fullResponse = "";

  // ── TTS chunk queue ─────────────────────────────────────────────────────
  // As the server generates TTS chunks for each sentence, we receive
  // tts_chunk events.  We play them in order: chunk 0 starts immediately
  // when it arrives, subsequent chunks are queued and play back-to-back.
  const ttsChunks   = {};   // index -> url
  let   nextToPlay  = 0;    // next chunk index to play
  let   ttsPlaying  = false;
  let   totalChunks = null; // set from done event

  function playNextChunk() {
    if (ttsPlaying) return;
    if (ttsChunks[nextToPlay] === undefined) return; // not arrived yet

    const url = ttsChunks[nextToPlay];
    nextToPlay++;
    ttsPlaying = true;

    playTts(url, sourceMode).then(() => {
      ttsPlaying = false;
      // Check if more chunks are ready
      if (ttsChunks[nextToPlay] !== undefined) {
        playNextChunk();
      } else if (totalChunks !== null && nextToPlay >= totalChunks) {
        // All chunks played
        if (!isRecording) setUiState("idle");
      }
      // Otherwise wait — the next tts_chunk event will call playNextChunk()
    });
  }

  function onTtsChunk(url, index) {
    ttsChunks[index] = url;
    // If this is the chunk we're waiting for, start playing
    if (index === nextToPlay) playNextChunk();
  }

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message }),
    });

    if (!res.ok) throw new Error(`Server ${res.status}`);

    const reader  = res.body.getReader();
    const decoder = new TextDecoder();
    let   buf     = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const raw = line.slice(5).trim();
        if (!raw) continue;

        let evt;
        try { evt = JSON.parse(raw); } catch { continue; }

        if (evt.token) {
          fullResponse += evt.token;
          assistantBubble.textContent = fullResponse;
          chat.scrollTop = chat.scrollHeight;
          updateReplyCard(fullResponse);
        }

        if (evt.tts_chunk !== undefined) {
          onTtsChunk(evt.tts_chunk, evt.index);
        }

        if (evt.done) {
          assistantBubble.classList.remove("streaming");
          sessionId    = evt.session_id || sessionId;
          totalChunks  = evt.chunk_count ?? null;

          pushTurnToHistory(message, fullResponse);

          const provider = (evt.provider || "local").toUpperCase();
          pillLlm.textContent       = provider;
          providerLabel.textContent = provider;
          if (evt.config) updateModelPill(evt.config);

          updateReplyCard(fullResponse || "Friday returned an empty response.");
          if (fullResponse) openChatPanel();

          // If no TTS chunks at all, just go idle
          if (totalChunks === 0) {
            setUiState("idle");
          } else {
            // Try to play next chunk in case it arrived before done event
            playNextChunk();
          }
        }

        if (evt.error) {
          assistantBubble.textContent = "Friday encountered an error. Please try again.";
          assistantBubble.classList.remove("streaming");
          setUiState("idle");
        }
      }
    }

  } catch (err) {
    assistantBubble.remove();
    updateReplyCard("Friday could not reach the backend.");
    addMsg("assistant", "I couldn't reach the backend right now. Please try again.");
    setUiState("idle", {
      hint: "Backend request failed.",
      subhint: "Check the local server, then try again.",
    });
  } finally {
    isBusy = false;
    if (!isRecording && tts.paused && !ttsPlaying) setUiState("idle");
  }
}

async function enterLocalMode() {
  brainError.textContent = "";
  continueLocal.disabled = true;
  continueLocal.textContent = "Connecting...";

  currentConfig = {
    mode: "local",
    provider: "",
    api_key: "",
    model: "",
  };

  try {
    await saveConfig(currentConfig);
    pillLlm.textContent = "LOCAL";
    providerLabel.textContent = "LOCAL";
    updateModelPill({ mode: "local", model: "local-model" });
    brainGate.classList.add("is-hidden");
    initActiveChat("local");
    setMode("voice");
    setUiState("idle");
  } catch (err) {
    brainError.textContent = err.message || "Could not save local config. Is LM Studio running?";
  } finally {
    continueLocal.disabled = false;
    continueLocal.textContent = "Enter with Local";
  }
}

async function enterApiMode() {
  brainError.textContent = "";
  const provider = providerSelect.value;
  const apiKey   = apiKeyInput.value.trim();
  const model    = modelInput.value.trim() || DEFAULT_PROVIDER_MODELS[provider] || "";

  if (!apiKey) {
    brainError.textContent = "Enter an API key to continue.";
    apiKeyInput.focus();
    return;
  }

  continueApi.disabled = true;
  continueApi.textContent = "Connecting...";

  currentConfig = {
    mode: "api",
    provider,
    api_key: apiKey,
    model,
  };

  try {
    const saved = await saveConfig(currentConfig);
    pillLlm.textContent = provider.toUpperCase();
    providerLabel.textContent = provider.toUpperCase();
    updateModelPill(saved);
    apiKeyInput.value = "";
    brainGate.classList.add("is-hidden");
    initActiveChat(provider);
    setMode("voice");
    setUiState("idle", {
      hint: `Friday is ready with ${provider.toUpperCase()}.`,
      subhint: "Voice mode is active and your API key stays in session memory only.",
    });
  } catch (err) {
    // Show the exact server validation message (e.g. "API key required for mode...")
    brainError.textContent = err.message || "Could not save API config. Check your key and try again.";
    apiKeyInput.focus();
  } finally {
    continueApi.disabled = false;
    continueApi.textContent = "Enter with API";
  }
}

async function transcribeAndSend(blob) {
  try {
    // Determine extension from mime type
    const mime = blob.type || "audio/webm";
    let ext = "webm";
    if (mime.includes("wav"))  ext = "wav";
    else if (mime.includes("ogg")) ext = "ogg";
    else if (mime.includes("mp4")) ext = "mp4";

    const form = new FormData();
    form.append("audio", new File([blob], `mic.${ext}`, { type: mime }));

    const res  = await fetch("/api/transcribe", { method: "POST", body: form });
    if (!res.ok) throw new Error(`Transcribe ${res.status}`);
    const data = await res.json();
    const transcript = (data.text || "").trim();

    if (!transcript) {
      updateReplyCard("Couldn't catch that. Try again.");
      setUiState("idle", {
        hint: "Audio was unclear.",
        subhint: "Speak closer to the mic or try text input.",
      });
      return;
    }

    transcriptText.textContent = transcript;
    await sendMessage(transcript, "voice");
  } catch (err) {
    console.error("Transcribe error:", err);
    updateReplyCard("Voice transcription failed.");
    setUiState("idle", {
      hint: "Transcription failed.",
      subhint: "Text input is still available.",
    });
  }
}

sendBtn.addEventListener("click", () => {
  const value = text.value;
  text.value = "";
  resizeTextArea();
  sendMessage(value, "text");
});

text.addEventListener("input", () => {
  clearTimeout(blurTimer);
  if (!brainGate.classList.contains("is-hidden")) return;
  openChatPanel();
  setMode("text", { preserveFocus: true });
  resizeTextArea();
});

// ── Chat panel open/close ────────────────────────────────────────────────────
// The panel slides up when the textarea is focused and stays open while
// a reply is in progress. It collapses again once the user blurs AND
// Friday is not busy (no pending reply, no TTS playing).

function openChatPanel() {
  body.dataset.chat = "open";
}

function closeChatPanel() {
  // Always allow closing — Friday keeps speaking regardless
  delete body.dataset.chat;
}

// After setting latestReply text, check if it actually overflows 2 lines.
// If not, add is-short so the "click to view" hint stays hidden.
function updateReplyCard(replyText) {
  latestReply.textContent = replyText;
  latestReplyCard.classList.remove("is-short");
  requestAnimationFrame(() => {
    const lineHeight = parseFloat(getComputedStyle(latestReply).lineHeight) || 20;
    const isShort = latestReply.scrollHeight <= lineHeight * 2 + 4;
    latestReplyCard.classList.toggle("is-short", isShort);
  });
}

// Clicking the Latest Reply card opens the chat panel and scrolls
// the most recent assistant message into view.
latestReplyCard.addEventListener("click", () => {
  if (!brainGate.classList.contains("is-hidden")) return;
  openChatPanel();
  setMode("text", { focusInput: true });
  requestAnimationFrame(() => {
    const lastMsg = chat.querySelector(".msg.assistant:last-of-type");
    if (lastMsg) lastMsg.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
});

text.addEventListener("focus", () => {
  clearTimeout(blurTimer);
  if (!brainGate.classList.contains("is-hidden")) return;
  openChatPanel();
  setMode("text", { preserveFocus: true });
});

text.addEventListener("blur", () => {
  clearTimeout(blurTimer);
  blurTimer = window.setTimeout(() => {
    // Close whenever user blurs and hasn't typed anything — even mid-response
    // Friday's voice keeps playing regardless
    if (!text.value.trim() && !isRecording && document.activeElement !== text) {
      closeChatPanel();
      setMode("voice");
    }
  }, 140);
});

text.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendBtn.click();
  }
});

// Mode toggle removed — Friday is always in unified mode.
// The toggle button is hidden via CSS; this handler is kept as a no-op
// so references to modeToggle elsewhere don't crash.
modeToggle.addEventListener("click", () => { /* unified UI — no toggle */ });

// ── v0.3 Model pill ────────────────────────────────────────────────────

function updateModelPill(config) {
  if (!config) return;
  const model = config.model || "";
  const mode  = config.mode  || "local";
  pillModel.textContent = model || (mode === "local" ? "local-model" : "—");
  pillModel.title = model;
}

// ── v0.3 Settings drawer ──────────────────────────────────────────────────

let swChoice = "local";

function openSettings() {
  // Pre-fill drawer with current config
  const mode = currentConfig.mode || "local";
  swChoice = mode === "api" ? "api" : "local";
  swLocal.classList.toggle("is-active", swChoice === "local");
  swApi.classList.toggle("is-active",   swChoice === "api");
  swLocalPanel.classList.toggle("is-hidden", swChoice !== "local");
  swApiPanel.classList.toggle("is-hidden",   swChoice !== "api");
  swProviderSelect.value = currentConfig.provider || "openai";
  swModelInput.value = "";
  swApiKey.value = "";
  swError.textContent = "";
  settingsDrawer.classList.add("is-open");
  settingsDrawer.setAttribute("aria-hidden", "false");
  // v0.5 + v0.6 — load health and vault info fresh each time
  checkLmHealth();
  loadVaultInfo();
}

function closeSettings() {
  settingsDrawer.classList.remove("is-open");
  settingsDrawer.setAttribute("aria-hidden", "true");
}

settingsBtn.addEventListener("click", () => {
  if (brainGate.classList.contains("is-hidden")) openSettings();
});

settingsClose.addEventListener("click", closeSettings);

// Click backdrop to close
settingsDrawer.addEventListener("click", (e) => {
  if (e.target === settingsDrawer) closeSettings();
});

// Esc to close
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && settingsDrawer.classList.contains("is-open")) closeSettings();
});

swLocal.addEventListener("click", () => {
  swChoice = "local";
  swLocal.classList.add("is-active");
  swApi.classList.remove("is-active");
  swLocalPanel.classList.remove("is-hidden");
  swApiPanel.classList.add("is-hidden");
  swError.textContent = "";
});

swApi.addEventListener("click", () => {
  swChoice = "api";
  swApi.classList.add("is-active");
  swLocal.classList.remove("is-active");
  swApiPanel.classList.remove("is-hidden");
  swLocalPanel.classList.add("is-hidden");
  swModelInput.value = DEFAULT_PROVIDER_MODELS[swProviderSelect.value] || "";
  swError.textContent = "";
});

swProviderSelect.addEventListener("change", () => {
  swModelInput.value = DEFAULT_PROVIDER_MODELS[swProviderSelect.value] || "";
});

// ── v0.6 LM Studio health check ───────────────────────────────────────────────

async function checkLmHealth() {
  lmHealthDot.className   = "health-dot";
  lmHealthLabel.textContent = "Checking LM Studio...";
  try {
    const res  = await fetch("/api/lm/health");
    const data = await res.json();
    if (data.up) {
      lmHealthDot.className     = "health-dot is-up";
      lmHealthLabel.textContent = `LM Studio is running (${data.latency_ms}ms)`;
    } else {
      lmHealthDot.className     = "health-dot is-down";
      lmHealthLabel.textContent = "LM Studio not reachable — start it before entering local mode.";
    }
  } catch {
    lmHealthDot.className     = "health-dot is-down";
    lmHealthLabel.textContent = "Could not reach LM Studio health endpoint.";
  }
}

lmRecheck.addEventListener("click", checkLmHealth);

// ── v0.5 Vault picker ───────────────────────────────────────────────────────

async function loadVaultInfo() {
  try {
    const res  = await fetch("/api/vault/info");
    const data = await res.json();
    const shortPath = data.path.split(/[\\/]/).slice(-2).join("/");
    vaultPathLabel.textContent = shortPath || data.path;
    vaultPathLabel.title       = data.path;
    vaultNote.textContent      = data.exists
      ? `${data.note_count} notes found`
      : "⚠️ Vault folder not found";
  } catch {
    vaultPathLabel.textContent = "Unknown";
  }
}

vaultPickBtn.addEventListener("click", async () => {
  // showDirectoryPicker() only gives us the folder name, not the full OS path.
  // We ask the user to paste the full path instead — reliable on all browsers.
  const current = vaultPathLabel.title || vaultPathLabel.textContent || "";
  const entered = window.prompt(
    "Enter the full path to your Obsidian vault folder:",
    current
  );
  if (!entered || !entered.trim()) return;

  vaultNote.textContent = "Updating vault path...";

  try {
    const res = await fetch("/api/vault/set", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: entered.trim() }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      vaultNote.textContent = `\u26a0\ufe0f ${err.detail || "Could not set vault path."}  Try using the env var SECOND_BRAIN_VAULT_PATH instead.`;
      return;
    }

    const data = await res.json();
    const shortPath = data.path.split(/[\\/]/).slice(-2).join("/");
    vaultPathLabel.textContent = shortPath;
    vaultPathLabel.title       = data.path;
    vaultNote.textContent      = `\u2705 Vault updated \u2014 ${data.note_count} notes \u2014 rebuilding search index...`;

    setTimeout(loadVaultInfo, 3500);
  } catch (e) {
    vaultNote.textContent = "\u26a0\ufe0f Could not reach server.";
  }
});

swApply.addEventListener("click", async () => {
  swError.textContent = "";
  swApply.disabled = true;
  swApply.textContent = "Applying...";

  let newConfig;

  if (swChoice === "local") {
    newConfig = { mode: "local", provider: "", api_key: "", model: "" };
  } else {
    const provider = swProviderSelect.value;
    const model    = swModelInput.value.trim() || DEFAULT_PROVIDER_MODELS[provider] || "";
    const apiKey   = swApiKey.value.trim();
    // If no new key entered, keep the existing one
    const resolvedKey = apiKey || currentConfig.api_key || "";
    newConfig = { mode: "api", provider, api_key: resolvedKey, model };
  }

  try {
    const saved = await saveConfig(newConfig);
    currentConfig = { ...newConfig };

    // Update all pills
    const label = swChoice === "local" ? "LOCAL" : newConfig.provider.toUpperCase();
    pillLlm.textContent = label;
    providerLabel.textContent = label;
    updateModelPill(saved);

    closeSettings();
  } catch (err) {
    swError.textContent = err.message || "Could not apply config. Check your key and try again.";
  } finally {
    swApply.disabled = false;
    swApply.textContent = "Apply";
  }
});

// Clicking the orb / visualizer area closes the chat panel so the user
// can watch the voice visualizer while Friday is still speaking.
voiceStage.addEventListener("click", (e) => {
  // Don't close if the click was on the mic button or the meta cards
  if (e.target.closest("#micBtn") || e.target.closest(".stage-meta")) return;
  if (body.dataset.chat === "open") {
    closeChatPanel();
    setMode("voice");
    text.blur();
  }
});

micBtn.addEventListener("click", async () => {
  clearTimeout(blurTimer);
  if (!brainGate.classList.contains("is-hidden")) {
    return;
  }
  if (isBusy) {
    return;
  }

  if (!isRecording) {
    try {
      setMode("voice");
      isRecording = true;
      transcriptText.textContent = "Listening for a fresh voice input...";
      setUiState("listening");
      await startMicVizAndRecord();
    } catch {
      isRecording = false;
      await stopRecording();
      setUiState("idle", {
        hint: "Microphone access was blocked.",
        subhint: "Allow mic permission or switch to text mode.",
      });
    }
    return;
  }

  isRecording = false;
  setUiState("thinking", {
    hint: "Recording stopped.",
    subhint: "Friday is transcribing your audio.",
  });
  const blob = await stopRecording();
  recordedChunks = [];
  await transcribeAndSend(blob);
});

tts.addEventListener("play", () => {
  setUiState("speaking");
});

tts.addEventListener("ended", () => {
  setVisualSource(null);
});

window.addEventListener("resize", fitCanvas);

chooseLocal.addEventListener("click", () => setBrainChoice("local"));
chooseApi.addEventListener("click", () => setBrainChoice("api"));
continueLocal.addEventListener("click", enterLocalMode);
continueApi.addEventListener("click", enterApiMode);
providerSelect.addEventListener("change", () => {
  modelInput.value = DEFAULT_PROVIDER_MODELS[providerSelect.value] || "";
});
apiKeyInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    continueApi.click();
  }
});
modelInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    continueApi.click();
  }
});

// ── Write panel ───────────────────────────────────────────────────────────────────

const writePanel      = document.getElementById("writePanel");
const writeBtn        = document.getElementById("writeBtn");
const writeClose      = document.getElementById("writeClose");
const writeEditor     = document.getElementById("writeEditor");
const writePrompt     = document.getElementById("writePrompt");
const writeGoBtn      = document.getElementById("writeGoBtn");
const writePromptRow  = document.getElementById("writePromptRow");
const acPromptRow     = document.getElementById("acPromptRow");
const acPrompt        = document.getElementById("acPrompt");
const acGoBtn         = document.getElementById("acGoBtn");
const writeCopyBtn    = document.getElementById("writeCopyBtn");
const writeSaveBtn    = document.getElementById("writeSaveBtn");
const writeClearBtn   = document.getElementById("writeClearBtn");
const writeGenerating = document.getElementById("writeGenerating");
const writeWordCount  = document.getElementById("writeWordCount");
const writeSaveStatus = document.getElementById("writeSaveStatus");
const writeProvider   = document.getElementById("writeProvider");
const writeTabs       = document.querySelectorAll(".write-tab");

let writeMode       = "write";   // "write" | "autocomplete"
let writeIsRunning  = false;
let writeSaveTimer  = null;

// ── Open / close ───────────────────────────────────────────────────────────

function openWritePanel() {
  writePanel.classList.add("is-open");
  writePanel.setAttribute("aria-hidden", "false");
  // focus the prompt after animation
  setTimeout(() => writePrompt.focus(), 280);
}

function closeWritePanel() {
  writePanel.classList.remove("is-open");
  writePanel.setAttribute("aria-hidden", "true");
}

writeBtn.addEventListener("click", () => {
  if (!brainGate.classList.contains("is-hidden")) return;  // not connected yet
  writePanel.classList.contains("is-open") ? closeWritePanel() : openWritePanel();
});

writeClose.addEventListener("click", closeWritePanel);

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && writePanel.classList.contains("is-open")) {
    closeWritePanel();
  }
});

// ── Tab switching ────────────────────────────────────────────────────────────

writeTabs.forEach(tab => {
  tab.addEventListener("click", () => {
    writeMode = tab.dataset.mode;
    writeTabs.forEach(t => t.classList.toggle("is-active", t === tab));
    writePromptRow.classList.toggle("is-hidden", writeMode !== "write");
    acPromptRow.classList.toggle("is-hidden",    writeMode !== "autocomplete");
    // focus the relevant input
    setTimeout(() => {
      (writeMode === "write" ? writePrompt : acPrompt).focus();
    }, 50);
  });
});

// ── Word count ────────────────────────────────────────────────────────────────

function updateWordCount() {
  const text  = writeEditor.innerText || "";
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  writeWordCount.textContent = `${words} word${words !== 1 ? "s" : ""}`;
}

writeEditor.addEventListener("input", updateWordCount);

// ── Auto-grow prompt textareas ─────────────────────────────────────────────────

[writePrompt, acPrompt].forEach(ta => {
  ta.addEventListener("input", () => {
    ta.style.height = "auto";
    ta.style.height = ta.scrollHeight + "px";
  });
  // Enter = submit, Shift+Enter = newline
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (writeMode === "write")         writeGoBtn.click();
      else if (writeMode === "autocomplete") acGoBtn.click();
    }
  });
});

// ── Ctrl+Space autocomplete trigger ───────────────────────────────────────────

writeEditor.addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.code === "Space") {
    e.preventDefault();
    if (writeMode !== "autocomplete") {
      // Switch to autocomplete mode first
      writeTabs.forEach(t => t.classList.toggle("is-active", t.dataset.mode === "autocomplete"));
      writeMode = "autocomplete";
      writePromptRow.classList.add("is-hidden");
      acPromptRow.classList.remove("is-hidden");
    }
    acGoBtn.click();
  }
});

// ── Core streaming generate / autocomplete ──────────────────────────────────────

async function runWrite(mode) {
  if (writeIsRunning) return;

  const prompt  = (writePrompt.value || "").trim();
  const acInstr = (acPrompt.value    || "").trim();
  const context = (writeEditor.innerText || "").trim();

  if (mode === "write"  && !prompt)  return;
  if (mode === "autocomplete" && !context) {
    showSaveStatus("Type something in the editor first.", false);
    return;
  }

  writeIsRunning = true;
  writeGoBtn.disabled = true;
  acGoBtn.disabled    = true;
  writeGenerating.classList.add("is-visible");

  // In write mode: clear editor and write fresh.
  // In autocomplete mode: append after existing content.
  let insertionPoint = null;
  if (mode === "write") {
    writeEditor.innerHTML = "";
  } else {
    // Move cursor to end so tokens append correctly
    const range = document.createRange();
    const sel   = window.getSelection();
    range.selectNodeContents(writeEditor);
    range.collapse(false);
    sel.removeAllRanges();
    sel.addRange(range);
    // Add a newline separator if editor has content
    if (context) {
      const sep = document.createTextNode("\n");
      writeEditor.appendChild(sep);
    }
  }

  const payload = {
    session_id: sessionId,
    mode,
    prompt:  mode === "write" ? prompt : acInstr,
    context: mode === "autocomplete" ? context : "",
  };

  try {
    const res = await fetch("/api/write/stream", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
    });

    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader  = res.body.getReader();
    const decoder = new TextDecoder();
    let   buf     = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        let evt;
        try { evt = JSON.parse(line.slice(6)); } catch { continue; }

        if (evt.token !== undefined) {
          // Append token as a text node (preserves whitespace/newlines)
          writeEditor.appendChild(document.createTextNode(evt.token));
          writeEditor.scrollTop = writeEditor.scrollHeight;
          updateWordCount();
        }

        if (evt.done) {
          writeProvider.textContent = evt.provider || "";
        }

        if (evt.error) {
          showSaveStatus("Generation failed — is the LLM running?", false);
        }
      }
    }
  } catch (err) {
    showSaveStatus("Connection error.", false);
  } finally {
    writeIsRunning = false;
    writeGoBtn.disabled = false;
    acGoBtn.disabled    = false;
    writeGenerating.classList.remove("is-visible");
    updateWordCount();
  }
}

writeGoBtn.addEventListener("click", () => runWrite("write"));
acGoBtn.addEventListener("click",    () => runWrite("autocomplete"));

// ── Copy / Clear / Save ───────────────────────────────────────────────────────────

writeCopyBtn.addEventListener("click", async () => {
  const text = writeEditor.innerText || "";
  if (!text.trim()) return;
  try {
    await navigator.clipboard.writeText(text);
    showSaveStatus("Copied to clipboard!", true);
  } catch {
    showSaveStatus("Copy failed.", false);
  }
});

writeClearBtn.addEventListener("click", () => {
  if (!writeEditor.innerText.trim()) return;
  if (!confirm("Clear the editor? This cannot be undone.")) return;
  writeEditor.innerHTML = "";
  updateWordCount();
  writeSaveStatus.classList.remove("is-visible");
});

writeSaveBtn.addEventListener("click", async () => {
  // Use textContent not innerText — innerText returns empty on
  // programmatically-filled contenteditable divs in some browsers,
  // which caused files to save as empty with a default "VOID 1" name.
  const content = writeEditor.textContent || "";
  if (!content.trim()) {
    showSaveStatus("Nothing to save.", false);
    return;
  }

  // Pick first non-empty line as the filename base
  const firstLine = content.split("\n").map(l => l.trim()).find(l => l.length > 0)?.slice(0, 48) || "Friday Note";
  const dateStamp = new Date().toISOString().slice(0, 10);
  const filename  = `${firstLine} (${dateStamp})`;

  try {
    const res = await fetch("/api/vault/save", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ filename, content: content.trim() }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showSaveStatus(err.detail || "Save failed.", false);
      return;
    }
    const data = await res.json();
    showSaveStatus(`Saved: ${data.filename}`, true);
  } catch {
    showSaveStatus("Could not reach server.", false);
  }
});

function showSaveStatus(msg, isGood) {
  writeSaveStatus.textContent = msg;
  writeSaveStatus.style.color = isGood ? "var(--good)" : "var(--bad)";
  writeSaveStatus.classList.add("is-visible");
  clearTimeout(writeSaveTimer);
  writeSaveTimer = setTimeout(() => writeSaveStatus.classList.remove("is-visible"), 3200);
}

// ── Theme system ─────────────────────────────────────────────────────────────
// Click brand dot → cycle themes. Long press / right-click → show palette.

const THEMES       = ["forest", "teal", "void"];
const themePalette = document.getElementById("themePalette");
const brandMark    = document.querySelector(".brand-mark");
let   currentTheme = localStorage.getItem("friday_theme") || "forest";
let   pressTimer   = null;
let   wasLongPress = false;

function applyTheme(theme) {
  currentTheme = theme;
  body.dataset.theme = theme === "forest" ? "" : theme;
  if (theme === "forest") {
    delete body.dataset.theme;
  }
  localStorage.setItem("friday_theme", theme);
  // Update active swatch
  document.querySelectorAll(".theme-swatch").forEach(s => {
    s.classList.toggle("is-active", s.dataset.theme === theme);
  });
}

function cycleTheme() {
  const idx = THEMES.indexOf(currentTheme);
  applyTheme(THEMES[(idx + 1) % THEMES.length]);
}

function showPalette() {
  themePalette.classList.remove("is-hidden");
}

function hidePalette() {
  themePalette.classList.add("is-hidden");
}

// Click → cycle
brandMark.addEventListener("click", (e) => {
  if (wasLongPress) { wasLongPress = false; return; }
  cycleTheme();
});

// Long press → palette
brandMark.addEventListener("mousedown", () => {
  wasLongPress = false;
  pressTimer = setTimeout(() => {
    wasLongPress = true;
    showPalette();
    pressTimer = null;
  }, 500);
});
brandMark.addEventListener("mouseup",   () => { clearTimeout(pressTimer); pressTimer = null; });
brandMark.addEventListener("mouseleave",() => { clearTimeout(pressTimer); pressTimer = null; });

// Right-click → palette (prevent context menu)
brandMark.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  showPalette();
});

// Swatch clicks
document.querySelectorAll(".theme-swatch").forEach(s => {
  s.addEventListener("click", () => {
    applyTheme(s.dataset.theme);
    hidePalette();
  });
});

// Click outside palette to close
document.addEventListener("click", (e) => {
  if (!themePalette.contains(e.target) && e.target !== brandMark) {
    hidePalette();
  }
});

// Apply persisted theme on load (called from boot)
function initTheme() {
  applyTheme(currentTheme);
}

// ── Chat history system ─────────────────────────────────────────────────────────────
// Each chat record: { id, title, date, provider, turns: [{role, content}] }
// Stored in localStorage under key "friday_chats" as a JSON array.
// Max 60 chats kept; oldest pruned automatically.

const HISTORY_KEY  = "friday_chats";
const HISTORY_MAX  = 60;

const historyBtn    = document.getElementById("historyBtn");
const historyDrawer = document.getElementById("historyDrawer");
const historyClose  = document.getElementById("historyClose");
const historyList   = document.getElementById("historyList");
const historyEmpty  = document.getElementById("historyEmpty");
const historyClear  = document.getElementById("historyClear");

let activeChat = null;          // the chat record being built this session
let viewingHistory = false;     // true when user has loaded a past chat

function loadChats() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveChats(chats) {
  // Keep newest HISTORY_MAX, prune oldest
  const pruned = chats.slice(-HISTORY_MAX);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(pruned));
}

function initActiveChat(provider) {
  activeChat = {
    id:       sessionId,
    title:    "",          // filled in after first user message
    date:     new Date().toISOString(),
    provider: provider || "local",
    turns:    [],
  };
}

function pushTurnToHistory(userMsg, assistantMsg) {
  if (!activeChat) return;

  // Set title from first user message (truncated to 52 chars)
  if (!activeChat.title) {
    activeChat.title = userMsg.length > 52
      ? userMsg.slice(0, 49) + "…"
      : userMsg;
  }

  activeChat.turns.push(
    { role: "user",      content: userMsg },
    { role: "assistant", content: assistantMsg },
  );

  // Persist — upsert by id
  const chats = loadChats();
  const idx   = chats.findIndex(c => c.id === activeChat.id);
  if (idx >= 0) {
    chats[idx] = activeChat;
  } else {
    chats.push(activeChat);
  }
  saveChats(chats);
}

function formatDate(iso) {
  const d = new Date(iso);
  const now = new Date();
  const diffMs  = now - d;
  const diffMin = Math.floor(diffMs / 60000);
  const diffH   = Math.floor(diffMs / 3600000);
  const diffD   = Math.floor(diffMs / 86400000);

  if (diffMin < 1)  return "Just now";
  if (diffMin < 60) return `${diffMin}m ago`;
  if (diffH   < 24) return `${diffH}h ago`;
  if (diffD   < 7)  return `${diffD}d ago`;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function renderHistory() {
  const chats = loadChats().slice().reverse(); // newest first

  // Clear list except the empty state
  historyList.querySelectorAll(".history-item").forEach(el => el.remove());

  if (chats.length === 0) {
    historyEmpty.style.display = "block";
    return;
  }
  historyEmpty.style.display = "none";

  chats.forEach(chat => {
    const lastAssistant = [...chat.turns].reverse().find(t => t.role === "assistant");
    const preview = lastAssistant ? lastAssistant.content.slice(0, 80) : "—";
    const isActive = activeChat && chat.id === activeChat.id;

    const item = document.createElement("div");
    item.className = `history-item${isActive ? " is-active" : ""}`;
    item.dataset.chatId = chat.id;
    item.innerHTML = `
      <div class="history-item-title">${chat.title || "Untitled chat"}</div>
      <div class="history-item-meta">
        <span>${formatDate(chat.date)}</span>
        <span>·</span>
        <span>${Math.floor(chat.turns.length / 2)} msg${chat.turns.length !== 2 ? "s" : ""}</span>
        <span>·</span>
        <span>${(chat.provider || "local").toUpperCase()}</span>
      </div>
      <div class="history-item-preview">${preview}</div>
    `;

    item.addEventListener("click", () => loadHistoryChat(chat));
    historyList.appendChild(item);
  });
}

function loadHistoryChat(record) {
  const chatEl = document.getElementById("chat");
  chatEl.innerHTML = "";

  record.turns.forEach(turn => {
    const div = document.createElement("div");
    div.className = `msg ${turn.role}`;
    div.textContent = turn.content;
    chatEl.appendChild(div);
  });

  chatEl.scrollTop = chatEl.scrollHeight;

  // Show the chat panel and mark as viewing history
  viewingHistory = true;
  body.dataset.viewingHistory = "true";
  openChatPanel();

  // Update last reply card with the last assistant message
  const lastAss = [...record.turns].reverse().find(t => t.role === "assistant");
  if (lastAss) updateReplyCard(lastAss.content);

  // Highlight this item
  historyList.querySelectorAll(".history-item").forEach(el => {
    el.classList.toggle("is-active", el.dataset.chatId === record.id);
  });

  closeHistory();
}

function openHistory() {
  renderHistory();
  historyDrawer.classList.add("is-open");
  historyDrawer.setAttribute("aria-hidden", "false");
}

function closeHistory() {
  historyDrawer.classList.remove("is-open");
  historyDrawer.setAttribute("aria-hidden", "true");
}

historyBtn.addEventListener("click", () => {
  if (!brainGate.classList.contains("is-hidden")) return;
  if (historyDrawer.classList.contains("is-open")) {
    closeHistory();
  } else {
    openHistory();
  }
});

historyClose.addEventListener("click", closeHistory);

historyDrawer.addEventListener("click", (e) => {
  if (e.target === historyDrawer) closeHistory();
});

historyClear.addEventListener("click", () => {
  if (!confirm("Delete all chat history? This cannot be undone.")) return;
  localStorage.removeItem(HISTORY_KEY);
  activeChat = null;
  initActiveChat(currentConfig.provider || "local");
  renderHistory();
});

// Escape closes history drawer too
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && historyDrawer.classList.contains("is-open")) closeHistory();
});

// When user starts typing a new message while viewing history, exit history view
function exitHistoryView() {
  if (!viewingHistory) return;
  viewingHistory = false;
  delete body.dataset.viewingHistory;
  // Clear the chat panel so the new live session starts fresh
  document.getElementById("chat").innerHTML = "";
}

async function boot() {
  initTheme();
  fitCanvas();
  // Re-fit after layout settles (fixes off-center orb on first paint)
  setTimeout(fitCanvas, 100);
  setTimeout(fitCanvas, 400);
  resizeTextArea();
  drawViz(0);

  const st = await apiStatus();
  pillNet.textContent = st.internet ? "ONLINE" : "OFFLINE";
  pillNet.style.color = st.internet ? "var(--good)" : "var(--bad)";
  pillLlm.textContent = st.default_config?.mode === "local" ? "LOCAL" : "API";
  providerLabel.textContent = pillLlm.textContent;
  modelInput.value = DEFAULT_PROVIDER_MODELS[providerSelect.value] || "";
  setBrainChoice("local");

  if (!st.voice_online) {
    micBtn.disabled = true;
    brainError.textContent = "Voice input dependencies are unavailable. Friday can still run in text mode.";
  }

  setMode("voice");
  setUiState("idle");
}

boot();
