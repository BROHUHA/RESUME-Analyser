const navButtons = document.querySelectorAll(".nav-btn");
const views = ["analyzer", "about"];

navButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.view;
    navButtons.forEach((b) => b.classList.toggle("active", b === btn));
    views.forEach((v) => {
      document.getElementById(`view-${v}`).classList.toggle("hidden", v !== target);
    });
  });
});

// Drag & Drop File Upload
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("resume-file");
const fileNameLabel = document.getElementById("selected-file-name");
let selectedFile = null;
let lastAnalysisId = null;

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    selectedFile = e.dataTransfer.files[0];
    fileNameLabel.textContent = selectedFile.name;
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    selectedFile = fileInput.files[0];
    fileNameLabel.textContent = selectedFile.name;
  }
});

function openAiPerformanceWindow() {
  if (!lastAnalysisId) return;
  const url = `/ai-performance?id=${encodeURIComponent(lastAnalysisId)}`;
  window.open(url, "BROHUHA_AI_Performance", "width=1120,height=820,resizable=yes,scrollbars=yes");
}

document.getElementById("open-ai-window-btn").addEventListener("click", openAiPerformanceWindow);
document.getElementById("open-ai-window-top").addEventListener("click", openAiPerformanceWindow);

// Analyze Form
document.getElementById("analyze-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const errBox = document.getElementById("analyze-error");
  const statusEl = document.getElementById("analyze-status");
  const btn = document.getElementById("analyze-btn");

  errBox.classList.add("hidden");
  if (!selectedFile) {
    errBox.textContent = "Please select a PDF resume first.";
    errBox.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  formData.append("file", selectedFile);
  formData.append("target_jd", document.getElementById("target-jd").value || "");

  btn.disabled = true;
  statusEl.textContent = "Parsing resume & running local AI model...";

  try {
    const resp = await fetch("/api/analyze", { method: "POST", body: formData });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Analysis failed");

    lastAnalysisId = data.analysis_id;
    sessionStorage.setItem("brohuha_last_analysis", JSON.stringify(data));
    renderResults(data);
    statusEl.textContent = `Completed in ${data.performance.total_ms} ms`;
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
    statusEl.textContent = "";
  } finally {
    btn.disabled = false;
  }
});

function renderResults(data) {
  document.getElementById("results-section").classList.remove("hidden");
  document.getElementById("open-ai-window-top").classList.remove("hidden");

  document.getElementById("res-name").textContent = data.profile.name;
  document.getElementById("res-contact").textContent =
    `${data.profile.email}  •  ${data.profile.phone}  •  ${data.profile.page_count} page(s)`;

  document.getElementById("res-ai-score").textContent = `${data.ai.overall_ai_score}%`;
  document.getElementById("res-structure-score").textContent = `${data.resume_score}/100`;
  document.getElementById("res-top-role").textContent = data.ai.primary_role;
  document.getElementById("res-exp-level").textContent = data.profile.experience_level;

  const skillsEl = document.getElementById("res-skills");
  skillsEl.innerHTML = data.profile.skills.length
    ? data.profile.skills.map((s) => `<span class="badge">${s}</span>`).join("")
    : `<p style="color: var(--muted);">No skills extracted.</p>`;

  const checkEl = document.getElementById("res-checklist");
  checkEl.innerHTML = data.checklist
    .map(
      (item) => `
      <div class="check-item">
        <span>${item.present ? "✅" : "⚠️"} ${item.section}</span>
        <span style="color: var(--muted); font-weight: 600;">${item.present ? `+${item.weight}` : "Missing"}</span>
      </div>`
    )
    .join("");

  const coursesEl = document.getElementById("res-courses");
  coursesEl.innerHTML = data.courses
    .map(
      (c) => `
      <a class="metric-box" href="${c.url}" target="_blank" rel="noopener" style="text-decoration: none; color: inherit;">
        <div class="metric-label">Recommended Course</div>
        <div style="font-weight: 700; margin-top: 0.25rem; color: var(--primary);">${c.title} ↗</div>
      </a>`
    )
    .join("");
}
