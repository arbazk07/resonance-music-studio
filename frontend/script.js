/* ============================================
   script.js
   Handles: motif selection, generation, the
   click-to-branch piano-roll interaction, and a
   persistent track library with branch lineage.
   ============================================ */

const motifGrid = document.getElementById("motifGrid");
const tempSlider = document.getElementById("tempSlider");
const tempValue = document.getElementById("tempValue");
const tempHint = document.getElementById("tempHint");
const lengthSelect = document.getElementById("lengthSelect");
const generateBtn = document.getElementById("generateBtn");
const errorMsg = document.getElementById("errorMsg");
const activeTrackSection = document.getElementById("activeTrackSection");
const activeTrackCard = document.getElementById("activeTrackCard");
const librarySection = document.getElementById("librarySection");
const libraryGrid = document.getElementById("libraryGrid");
const libraryCardTemplate = document.getElementById("libraryCardTemplate");

// Every token is exactly NOTE_DURATION_SECONDS long in the generated MIDI
// (see backend/generate.py's tokens_to_midi, note_duration=0.5) — this
// fixed, known duration is what lets us convert a click's pixel position
// into an exact token index, rather than an approximation.
const NOTE_DURATION_SECONDS = 0.5;

let selectedMotifId = null;
let currentTrack = null;

const MOTIF_SHAPES = {
  rising_arpeggio: "M2,30 L12,20 L22,10 L32,2 M32,2 L42,20 L52,10 L62,2",
  descending_minor: "M2,4 L14,10 L26,16 L38,22 L50,28 L62,32",
  driving_pulse: "M2,28 L2,8 M14,28 L14,8 M26,28 L26,8 M38,28 L38,8 M50,28 L50,8 M62,28 L62,8",
  sparse_floating: "M2,18 L18,6 M18,6 L34,26 M34,26 L50,4 M50,4 L62,20",
};

async function loadMotifs() {
  try {
    const response = await fetch("/api/motifs");
    const motifs = await response.json();

    motifs.forEach(motif => {
      const card = document.createElement("button");
      card.className = "motif-card";
      card.dataset.motifId = motif.id;
      card.innerHTML = `
        <svg class="motif-shape" viewBox="0 0 64 34" preserveAspectRatio="none">
          <path d="${MOTIF_SHAPES[motif.id] || ''}" />
        </svg>
        <span class="motif-label">${motif.label}</span>
        <span class="motif-description">${motif.description}</span>
      `;
      card.addEventListener("click", () => selectMotif(motif.id, card));
      motifGrid.appendChild(card);
    });
  } catch (err) {
    showError("Couldn't load starting motifs — is the backend running?");
  }
}

function selectMotif(motifId, cardEl) {
  selectedMotifId = motifId;
  document.querySelectorAll(".motif-card").forEach(c => c.classList.remove("selected"));
  cardEl.classList.add("selected");
  generateBtn.disabled = false;
  generateBtn.querySelector(".btn-label").textContent = "Generate";
  hideError();
}

function updateTempDisplay() {
  const temp = parseFloat(tempSlider.value);
  tempValue.textContent = temp.toFixed(2);
  tempHint.textContent = temp < 0.85 ? "close to the motif" : temp < 1.15 ? "balanced" : "wandering further";
}
tempSlider.addEventListener("input", updateTempDisplay);
updateTempDisplay();

generateBtn.addEventListener("click", async () => {
  if (!selectedMotifId) return;

  setLoading(true);
  hideError();

  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        motif_id: selectedMotifId,
        temperature: parseFloat(tempSlider.value),
        length: parseInt(lengthSelect.value, 10)
      })
    });

    if (!response.ok) {
      const errBody = await response.json().catch(() => ({}));
      throw new Error(errBody.error || `Server responded with ${response.status}`);
    }

    const result = await response.json();
    currentTrack = result;
    renderActiveTrack(result);

  } catch (err) {
    showError(err.message || "Couldn't reach the server.");
  } finally {
    setLoading(false);
  }
});

async function continueFromPoint(trackId, cutoffIndex) {
  setLoading(true);
  hideError();

  try {
    const response = await fetch("/api/continue", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_id: trackId,
        cutoff_index: cutoffIndex,
        temperature: parseFloat(tempSlider.value),
        length: parseInt(lengthSelect.value, 10)
      })
    });

    if (!response.ok) {
      const errBody = await response.json().catch(() => ({}));
      throw new Error(errBody.error || `Server responded with ${response.status}`);
    }

    const result = await response.json();
    currentTrack = result;
    renderActiveTrack(result);

  } catch (err) {
    showError(err.message || "Couldn't branch from that point.");
  } finally {
    setLoading(false);
  }
}

function setLoading(isLoading) {
  generateBtn.classList.toggle("loading", isLoading);
  generateBtn.disabled = isLoading || !selectedMotifId;
}

function showError(message) {
  errorMsg.textContent = message;
  errorMsg.classList.add("show");
}
function hideError() {
  errorMsg.classList.remove("show");
}

function renderActiveTrack(track) {
  activeTrackSection.hidden = false;

  const midiUrl = `/api/midi/${track.filename}`;
  const durationSeconds = track.total_tokens * NOTE_DURATION_SECONDS;

  activeTrackCard.innerHTML = `
    <div class="track-meta-row">
      <span class="track-motif-tag">${track.motif_id ? track.motif_id.replace(/_/g, " ") : "branch"}</span>
      ${track.branched_from ? `<span class="track-branch-tag">branched at note ${track.branched_at}</span>` : ""}
    </div>

    <midi-player class="result-player" src="${midiUrl}" sound-font visualizer=".active-viz"></midi-player>

    <div class="branch-viz-wrap" id="brandViz">
      <midi-visualizer class="result-viz active-viz" type="piano-roll" src="${midiUrl}"></midi-visualizer>
      <div class="branch-marker" id="branchMarker"></div>
      <span class="branch-hint">click to branch from here</span>
    </div>

    <div class="stats-row">
      <div class="stat">
        <span class="stat-value">${track.stats.unique_tokens}</span>
        <span class="stat-label">unique notes</span>
      </div>
      <div class="stat">
        <span class="stat-value">${track.stats.repeat_percentage}%</span>
        <span class="stat-label">repeat rate</span>
      </div>
      <div class="stat">
        <span class="stat-value">${durationSeconds.toFixed(0)}s</span>
        <span class="stat-label">duration</span>
      </div>
    </div>

    <div class="track-actions">
      <input type="text" class="save-name-input" placeholder="Name this track..." value="${defaultTrackName(track)}" />
      <button class="save-btn">Save to library</button>
      <a class="download-btn" href="${midiUrl}" download="${defaultTrackName(track)}.mid">Download</a>
    </div>
  `;

  wireBranchClick(track);
  activeTrackCard.querySelector(".save-btn").addEventListener("click", () => {
    const name = activeTrackCard.querySelector(".save-name-input").value.trim() || defaultTrackName(track);
    saveToLibrary(track, name);
  });

  activeTrackSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function defaultTrackName(track) {
  if (track.branched_from) return `Branch at ${track.branched_at}`;
  return track.motif_id ? track.motif_id.replace(/_/g, " ") : "Untitled track";
}

function wireBranchClick(track) {
  const vizWrap = document.getElementById("brandViz");
  const marker = document.getElementById("branchMarker");

  vizWrap.addEventListener("mousemove", (e) => {
    const rect = vizWrap.getBoundingClientRect();
    const xRatio = (e.clientX - rect.left) / rect.width;
    marker.style.left = `${xRatio * 100}%`;
    marker.classList.add("show");
  });

  vizWrap.addEventListener("mouseleave", () => {
    marker.classList.remove("show");
  });

  vizWrap.addEventListener("click", (e) => {
    const rect = vizWrap.getBoundingClientRect();
    const xRatio = (e.clientX - rect.left) / rect.width;

    const totalDurationSeconds = track.total_tokens * NOTE_DURATION_SECONDS;
    const clickedSeconds = xRatio * totalDurationSeconds;
    const cutoffIndex = Math.max(1, Math.round(clickedSeconds / NOTE_DURATION_SECONDS));

    if (cutoffIndex >= track.total_tokens - 5) {
      showError("Click a bit earlier in the track to leave room for a new continuation.");
      return;
    }

    continueFromPoint(track.track_id, cutoffIndex);
  });
}

const LIBRARY_KEY = "resonance_library_v1";

function getLibrary() {
  try {
    return JSON.parse(localStorage.getItem(LIBRARY_KEY)) || [];
  } catch (e) {
    return [];
  }
}

function setLibrary(library) {
  localStorage.setItem(LIBRARY_KEY, JSON.stringify(library));
}

function saveToLibrary(track, name) {
  const library = getLibrary();
  library.push({
    name,
    track_id: track.track_id,
    filename: track.filename,
    motif_id: track.motif_id || null,
    branched_from: track.branched_from || null,
    branched_at: track.branched_at || null,
    stats: track.stats,
    total_tokens: track.total_tokens,
    saved_at: new Date().toISOString()
  });
  setLibrary(library);
  renderLibrary();
}

function renderLibrary() {
  const library = getLibrary();
  librarySection.hidden = library.length === 0;
  libraryGrid.innerHTML = "";

  library.forEach((entry, index) => {
    const card = libraryCardTemplate.content.cloneNode(true);
    const cardEl = card.querySelector(".library-card");

    const isBranchOfSavedTrack = entry.branched_from && library.some(e => e.track_id === entry.branched_from);
    if (isBranchOfSavedTrack) cardEl.classList.add("is-branch");

    const nameInput = card.querySelector(".library-name-input");
    nameInput.value = entry.name;
    nameInput.addEventListener("change", () => {
      const lib = getLibrary();
      lib[index].name = nameInput.value.trim() || "Untitled track";
      setLibrary(lib);
    });

    card.querySelector(".library-card-time").textContent = new Date(entry.saved_at).toLocaleString([], {
      month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"
    });

    const durationSeconds = entry.total_tokens * NOTE_DURATION_SECONDS;
    const sourceLabel = entry.branched_from
      ? `branched at note ${entry.branched_at}`
      : (entry.motif_id || "").replace(/_/g, " ");
    card.querySelector(".library-card-meta").textContent =
      `${sourceLabel} · ${durationSeconds.toFixed(0)}s · ${entry.stats.unique_tokens} unique notes`;

    const midiUrl = `/api/midi/${entry.filename}`;
    const downloadLink = card.querySelector(".library-download-link");
    downloadLink.href = midiUrl;
    downloadLink.setAttribute("download", `${entry.name}.mid`);

    card.querySelector(".library-load-btn").addEventListener("click", () => {
      currentTrack = {
        track_id: entry.track_id,
        filename: entry.filename,
        motif_id: entry.motif_id,
        branched_from: entry.branched_from,
        branched_at: entry.branched_at,
        stats: entry.stats,
        total_tokens: entry.total_tokens
      };
      renderActiveTrack(currentTrack);
    });

    card.querySelector(".library-delete-btn").addEventListener("click", () => {
      const lib = getLibrary().filter((_, i) => i !== index);
      setLibrary(lib);
      renderLibrary();
    });

    libraryGrid.appendChild(card);
  });
}

loadMotifs();
renderLibrary();
