async function initPerformanceWindow() {
  const params = new URLSearchParams(window.location.search);
  const analysisId = params.get("id");
  let data = null;

  if (analysisId) {
    try {
      const resp = await fetch(`/api/analysis/${encodeURIComponent(analysisId)}`);
      if (resp.ok) data = await resp.json();
    } catch (_) {}
  }

  if (!data) {
    const cached = sessionStorage.getItem("brohuha_last_analysis");
    if (cached) data = JSON.parse(cached);
  }

  if (!data) {
    document.getElementById("perf-missing").classList.remove("hidden");
    return;
  }

  document.getElementById("perf-content").classList.remove("hidden");
  document.getElementById("perf-subtitle").textContent =
    `Candidate: ${data.profile.name}  •  File: ${data.pdf_name}  •  Evaluated ${data.performance.roles_evaluated} career roles`;
  document.getElementById("perf-overall-score").textContent = `${data.ai.overall_ai_score}%`;

  // Telemetry
  document.getElementById("tel-model").textContent = data.performance.model_name;
  document.getElementById("tel-dim").textContent = `${data.performance.embedding_dim}-d`;
  document.getElementById("tel-parser").textContent = `${data.performance.parser_ms} ms`;
  document.getElementById("tel-ai").textContent = `${data.performance.ai_inference_ms} ms`;

  // ATS
  const atsBlock = document.getElementById("ats-block");
  if (data.ai.ats) {
    const ats = data.ai.ats;
    atsBlock.innerHTML = `
      <div class="grid-2" style="margin-bottom: 0.75rem;">
        <div class="metric-box">
          <div class="metric-label">Overall ATS Score</div>
          <div class="metric-value">${ats.ats_score}%</div>
          <div class="progress-track"><div class="progress-fill" style="width:${ats.ats_score}%"></div></div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Semantic Similarity</div>
          <div class="metric-value">${ats.semantic_pct}%</div>
          <div class="progress-track"><div class="progress-fill" style="width:${ats.semantic_pct}%"></div></div>
        </div>
      </div>
      <p style="margin-bottom: 0.4rem;"><strong>Matched JD Skills:</strong></p>
      <div style="margin-bottom: 0.75rem;">
        ${ats.matched_skills.length ? ats.matched_skills.map((s) => `<span class="badge green">${s}</span>`).join("") : "<span style='color:var(--muted)'>None</span>"}
      </div>
      <p style="margin-bottom: 0.4rem;"><strong>Missing JD Skills:</strong></p>
      <div>
        ${ats.missing_skills.length ? ats.missing_skills.map((s) => `<span class="badge amber">${s}</span>`).join("") : "<span style='color:var(--success)'>None — great match!</span>"}
      </div>
    `;
  } else {
    atsBlock.innerHTML = `<div class="status-banner info">No Target Job Description was provided for this run. Paste a JD in the main window to compute JD-specific ATS match.</div>`;
  }

  // Roles
  const rolesBlock = document.getElementById("roles-block");
  rolesBlock.innerHTML = data.ai.top_roles
    .map(
      (r) => `
      <div style="margin-bottom: 0.9rem;">
        <div style="display:flex; justify-content:space-between; font-weight:600; font-size:0.92rem;">
          <span>${r.role}</span>
          <span>${r.score_pct}%</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${r.score_pct}%"></div></div>
        <div style="font-size:0.8rem; color:var(--muted); margin-top:0.25rem;">
          Missing: ${r.missing_skills.length ? r.missing_skills.slice(0, 5).join(", ") : "None"}
        </div>
      </div>`
    )
    .join("");

  // Health & Impact
  const health = data.ai.health;
  const impact = data.ai.impact;
  document.getElementById("hl-words").textContent = health.word_count;
  document.getElementById("hl-read").textContent = `${health.reading_time_sec}s`;
  document.getElementById("hl-sec").textContent = `${health.completeness_pct}%`;
  document.getElementById("hl-metrics").textContent = impact.metric_count;

  document.getElementById("impact-details").innerHTML = `
    <p style="margin-bottom:0.4rem;"><strong>Strong Action Verbs:</strong> ${
      impact.strong_verbs.length ? impact.strong_verbs.map((v) => `<span class="badge">${v}</span>`).join("") : "<span style='color:var(--muted)'>None detected</span>"
    }</p>
    <p style="margin-bottom:0.4rem;"><strong>Quantified Metrics:</strong> ${
      impact.quantified_metrics.length ? impact.quantified_metrics.map((m) => `<span class="badge green">${m}</span>`).join("") : "<span style='color:var(--warning)'>No metrics (e.g. 30%, 500+ users) detected</span>"
    }</p>
    ${
      impact.weak_lines.length
        ? `<div class="status-banner info" style="margin-top:0.75rem;"><strong>Passive Phrasing Detected:</strong><br/>${impact.weak_lines.map((l) => `• ${l}`).join("<br/>")}</div>`
        : ""
    }
  `;

  // Interview Questions
  document.getElementById("interview-block").innerHTML = data.ai.interview_questions
    .map(
      (q, i) => `
      <div class="metric-box" style="margin-bottom: 0.75rem;">
        <div class="metric-label">${i + 1}. ${q.topic}</div>
        <div style="font-weight: 700; margin: 0.3rem 0;">${q.question}</div>
        <div style="font-size: 0.88rem; color: var(--muted);"><strong>Tip:</strong> ${q.tip}</div>
      </div>`
    )
    .join("");

  // 4-Week Upskilling Roadmap
  const roadmapEl = document.getElementById("roadmap-block");
  if (data.ai.roadmap && data.ai.roadmap.length) {
    roadmapEl.innerHTML = data.ai.roadmap
      .map(
        (step) => `
        <div class="metric-box">
          <div class="metric-label">${step.week} — ${step.focus}</div>
          <div style="margin-top: 0.35rem; font-size: 0.92rem;">${step.action}</div>
        </div>`
      )
      .join("");
  }

  // Download report
  document.getElementById("download-report-btn").addEventListener("click", () => {
    const blob = new Blob([data.ai.report_md], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "BROHUHA_AI_Resume_Report.md";
    a.click();
  });

  // Model evaluation benchmark
  try {
    const bmResp = await fetch("/api/model-benchmark");
    if (bmResp.ok) {
      const bm = await bmResp.json();
      document.getElementById("bm-top1").textContent = `${bm.top1_accuracy_pct}%`;
      document.getElementById("bm-top3").textContent = `${bm.top3_accuracy_pct}%`;
      document.getElementById("bm-prec").textContent = `${bm.precision_pct}%`;
      document.getElementById("bm-f1").textContent = `${bm.f1_score_pct}%`;
      document.getElementById("bm-table-body").innerHTML = bm.samples
        .map(
          (s) => `
          <tr>
            <td>${s.expected}</td>
            <td>${s.predicted}</td>
            <td>${s.confidence_pct}%</td>
            <td>${s.top1_match ? "✅" : "❌"}</td>
            <td>${s.top3_match ? "✅" : "❌"}</td>
          </tr>`
        )
        .join("");
    }
  } catch (_) {}
}

initPerformanceWindow();
