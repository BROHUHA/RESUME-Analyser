const navButtons = document.querySelectorAll(".nav-btn");
const views = ["analyzer", "batch", "history", "about"];

navButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.view;
    navButtons.forEach((b) => b.classList.toggle("active", b === btn));
    views.forEach((v) => {
      document.getElementById(`view-${v}`).classList.toggle("hidden", v !== target);
    });
    if (target === "history") loadHistory();
    if (target === "about") loadSupportedRoles();
  });
});

// Prevent accidental browser navigation when dropping files outside the dropzone
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

// Drag & Drop File Upload
const ALLOWED_EXTS = [".pdf", ".docx", ".jpg", ".jpeg", ".png"];
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("resume-file");
const fileNameLabel = document.getElementById("selected-file-name");
let selectedFile = null;
let lastAnalysisId = null;
let previewObjectUrl = null;

function renderFilePreview(file) {
  const previewCard = document.getElementById("resume-preview-card");
  const previewBody = document.getElementById("resume-preview-body");
  const previewMeta = document.getElementById("preview-meta");

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }

  const lower = file.name.toLowerCase();
  const sizeKb = Math.max(1, Math.round(file.size / 1024));
  previewMeta.textContent = `${file.name} (${sizeKb} KB)`;
  previewCard.classList.remove("hidden");

  if (lower.endsWith(".pdf")) {
    previewObjectUrl = URL.createObjectURL(file);
    previewBody.innerHTML = `<iframe class="preview-frame" src="${previewObjectUrl}"></iframe>`;
  } else if (lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")) {
    previewObjectUrl = URL.createObjectURL(file);
    previewBody.innerHTML = `<img class="preview-image" src="${previewObjectUrl}" alt="Resume preview" />`;
  } else {
    previewBody.innerHTML = `<div class="status-banner info">Word document attached: <strong>${file.name}</strong> (${sizeKb} KB). Click <strong>Analyze Resume</strong> to parse and score.</div>`;
  }
}

function setSelectedResume(file) {
  if (!file) return;
  const errBox = document.getElementById("analyze-error");
  const lower = file.name.toLowerCase();
  const valid = ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
  if (!valid) {
    errBox.textContent = `Unsupported file "${file.name}". Please use PDF, DOCX, JPG, JPEG, or PNG.`;
    errBox.classList.remove("hidden");
    return;
  }
  errBox.classList.add("hidden");
  selectedFile = file;

  // Sync into fileInput.files so the native input also holds the dropped file
  try {
    const dt = new DataTransfer();
    dt.items.add(file);
    fileInput.files = dt.files;
  } catch (_) {}

  const sizeKb = Math.max(1, Math.round(file.size / 1024));
  fileNameLabel.textContent = `Attached: ${file.name} (${sizeKb} KB)`;
  renderFilePreview(file);
}

dropzone.addEventListener("dragenter", (e) => {
  e.preventDefault();
  e.stopPropagation();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  e.stopPropagation();
  if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", (e) => {
  e.preventDefault();
  e.stopPropagation();
  dropzone.classList.remove("dragover");
});
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  dropzone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0] || fileInput.files?.[0];
  if (file) {
    setSelectedResume(file);
  } else {
    const errBox = document.getElementById("analyze-error");
    errBox.textContent = "No file received from drag source. Please drag from Windows File Explorer or click the box to browse.";
    errBox.classList.remove("hidden");
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files.length > 0) {
    setSelectedResume(fileInput.files[0]);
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
  const fileToUpload = selectedFile || fileInput.files?.[0];
  if (!fileToUpload) {
    errBox.textContent = "Please select a PDF, DOCX, or image (JPG/PNG) resume first.";
    errBox.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  formData.append("file", fileToUpload);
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
  const cats = data.profile.skill_categories;
  if (cats && Object.keys(cats).length) {
    skillsEl.innerHTML = Object.entries(cats)
      .map(
        ([cat, list]) => `
        <div style="margin-bottom:0.75rem;">
          <div style="font-size:0.76rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:var(--volt); margin-bottom:0.25rem;">${cat}</div>
          <div>${list.map((s) => `<span class="badge">${s}</span>`).join("")}</div>
        </div>`
      )
      .join("");
  } else {
    skillsEl.innerHTML = data.profile.skills.length
      ? data.profile.skills.map((s) => `<span class="badge">${s}</span>`).join("")
      : `<p style="color: var(--muted);">No skills extracted.</p>`;
  }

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

// Recruiter Batch Ranking (supports cumulative multi-file selection + drag & drop)
const batchDropzone = document.getElementById("batch-dropzone");
const batchInput = document.getElementById("batch-files");
const batchFileListEl = document.getElementById("batch-file-list");
let batchFiles = [];

function renderBatchFileList() {
  if (!batchFiles.length) {
    batchFileListEl.innerHTML = "";
    return;
  }
  batchFileListEl.innerHTML =
    batchFiles
      .map(
        (f, idx) =>
          `<span class="badge">${f.name} <button type="button" data-remove-idx="${idx}" style="background:none;border:none;color:var(--volt);cursor:pointer;font-weight:800;margin-left:4px;">×</button></span>`
      )
      .join("") +
    ` <button type="button" id="batch-clear-btn" class="btn btn-outline" style="padding:0.25rem 0.6rem;font-size:0.75rem;margin-left:0.35rem;">Clear</button>`;

  batchFileListEl.querySelectorAll("[data-remove-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      batchFiles.splice(Number(btn.dataset.removeIdx), 1);
      renderBatchFileList();
    });
  });
  const clearBtn = document.getElementById("batch-clear-btn");
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      batchFiles = [];
      batchInput.value = "";
      renderBatchFileList();
    });
  }
}

function addBatchFiles(fileList) {
  const errEl = document.getElementById("batch-error");
  errEl.classList.add("hidden");
  for (const f of fileList) {
    const lower = f.name.toLowerCase();
    if (!ALLOWED_EXTS.some((ext) => lower.endsWith(ext))) continue;
    const exists = batchFiles.some((b) => b.name === f.name && b.size === f.size);
    if (!exists) batchFiles.push(f);
  }
  renderBatchFileList();
}

batchDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  e.stopPropagation();
  batchDropzone.classList.add("dragover");
});
batchDropzone.addEventListener("dragleave", () => batchDropzone.classList.remove("dragover"));
batchDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  batchDropzone.classList.remove("dragover");
  if (e.dataTransfer?.files?.length) addBatchFiles(e.dataTransfer.files);
});
batchInput.addEventListener("change", () => {
  if (batchInput.files?.length) addBatchFiles(batchInput.files);
  batchInput.value = "";
});

document.getElementById("batch-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const errEl = document.getElementById("batch-error");
  const statusEl = document.getElementById("batch-status");
  const btn = document.getElementById("batch-btn");

  errEl.classList.add("hidden");
  if (!batchFiles.length) {
    errEl.textContent = "Please select or drop one or more resume files.";
    errEl.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  for (const f of batchFiles) {
    formData.append("files", f);
  }
  formData.append("target_jd", document.getElementById("batch-jd").value || "");

  btn.disabled = true;
  statusEl.textContent = `Ranking ${batchFiles.length} resume(s)...`;

  try {
    const resp = await fetch("/api/batch-rank", { method: "POST", body: formData });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Batch ranking failed");

    document.getElementById("batch-results").classList.remove("hidden");
    document.getElementById("batch-table-body").innerHTML = data.candidates
      .map(
        (c) => `
        <tr>
          <td><strong>#${c.rank}</strong></td>
          <td><strong>${c.candidate_name}</strong><br/><span style="color:var(--muted);font-size:0.8rem;">${c.file_name}</span></td>
          <td>${c.predicted_role}</td>
          <td><span class="badge green">${c.rank_score}%</span></td>
          <td>${c.matched_skills.slice(0, 5).join(", ") || "—"}</td>
          <td>${c.missing_skills.slice(0, 4).join(", ") || "None"}</td>
          <td>${c.ocr_used ? "Image OCR" : "Document"}</td>
        </tr>`
      )
      .join("");
    statusEl.textContent = `Ranked ${data.total_candidates} candidate(s) in ${data.elapsed_ms} ms`;
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
    statusEl.textContent = "";
  } finally {
    btn.disabled = false;
  }
});

async function loadHistory() {
  const tbody = document.getElementById("history-table-body");
  try {
    const resp = await fetch("/api/history");
    const data = await resp.json();
    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="color:var(--muted);">No analyses saved yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = data.items
      .map(
        (r) => `
        <tr>
          <td><strong>${r.candidate_name}</strong><br/><span style="color:var(--muted);font-size:0.8rem;">${r.email}</span></td>
          <td>${r.predicted_role}</td>
          <td>${r.resume_score}/100</td>
          <td>${r.ats_score !== null ? r.ats_score + "%" : "—"}</td>
          <td>${r.pdf_name}</td>
          <td>${r.created_at}</td>
        </tr>`
      )
      .join("");
  } catch (_) {}
}

document.getElementById("refresh-history-btn").addEventListener("click", loadHistory);

let rolesLoaded = false;
async function loadSupportedRoles() {
  if (rolesLoaded) return;
  try {
    const resp = await fetch("/api/roles");
    const data = await resp.json();
    document.getElementById("supported-roles-count").textContent = data.total_roles;
    document.getElementById("supported-roles-grid").innerHTML = data.roles
      .map(
        (r) => `
        <div class="metric-box">
          <div style="font-weight:700; margin-bottom:0.35rem;">${r.role}</div>
          <div>${r.core_skills.map((s) => `<span class="badge">${s}</span>`).join("")}</div>
        </div>`
      )
      .join("");
    rolesLoaded = true;
  } catch (_) {}
}
