// Resume AI Assistant — browser side.
// The server is stateless, so the processed resume (text, chunks, embeddings)
// lives here and is sent back with each request.

const $ = (id) => document.getElementById(id);

const state = {
  resume: null,        // { filename, text, chunks, embeddings, analysis, stats }
  pdfUrl: null,
  history: [],
  questions: [],
  selectedQuestion: "",
};

// ---------------- Helpers ---------------- //

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function renderMarkdown(md) {
  if (window.marked && window.DOMPurify) {
    return DOMPurify.sanitize(marked.parse(md));
  }
  return `<p>${escapeHtml(md).replace(/\n/g, "<br>")}</p>`;
}

function note(kind, html) {
  return `<div class="note ${kind}">${html}</div>`;
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => t.classList.add("hidden"), 3500);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  let body;
  try { body = await res.json(); } catch { body = null; }
  if (!res.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return body;
}

function postJson(path, data) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

async function withBusy(button, label, fn) {
  const original = button.innerHTML;
  button.disabled = true;
  button.innerHTML = `<span class="spinner"></span>${label}`;
  try {
    return await fn();
  } finally {
    button.disabled = false;
    button.innerHTML = original;
  }
}

// ---------------- Upload ---------------- //

async function handleFile(file) {
  if (!file) return;
  const status = $("upload-status");
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
    status.innerHTML = note("warning", "Please choose a PDF file.");
    return;
  }
  if (file.size > 4 * 1024 * 1024) {
    status.innerHTML = note("warning", "The PDF is larger than 4 MB.");
    return;
  }

  $("drop-label").textContent = file.name;
  status.innerHTML = note("info", `<span class="spinner"></span>Processing resume — extracting text and creating embeddings...`);

  const form = new FormData();
  form.append("file", file);

  try {
    const data = await api("/api/process", { method: "POST", body: form });
    state.resume = data;
    state.history = [];
    if (state.pdfUrl) URL.revokeObjectURL(state.pdfUrl);
    state.pdfUrl = URL.createObjectURL(file);
    status.innerHTML = note("success", "✅ Resume processed successfully!");
    renderResume();
    renderHistory();
  } catch (err) {
    status.innerHTML = note("error", `❌ ${escapeHtml(err.message)}`);
  }
}

function renderResume() {
  const r = state.resume;
  if (!r) {
    $("side-resume").className = "note info";
    $("side-resume").textContent = "No resume uploaded";
    $("side-stats").innerHTML = note("info", "Upload a resume");
    $("insights").classList.add("hidden");
    $("preview").classList.add("hidden");
    $("pdf-frame").removeAttribute("src");
    return;
  }

  $("side-resume").className = "note success";
  $("side-resume").innerHTML = `Resume uploaded<br><small>${escapeHtml(r.filename || "resume.pdf")}</small>`;
  renderStats();

  const a = r.analysis;
  $("metrics").innerHTML = ["Skills", "Projects", "Experience", "Education", "Certificates"]
    .map((k) => `<div class="metric"><span>${k}</span><strong>${a[k]}</strong></div>`)
    .join("");
  $("skills").innerHTML = a["Detected Skills"].length
    ? a["Detected Skills"].map((s) => `<span class="tag">${escapeHtml(s)}</span>`).join("")
    : `<span class="muted">No common skills detected.</span>`;
  $("insights").classList.remove("hidden");

  $("pdf-frame").src = state.pdfUrl;
  $("preview").classList.remove("hidden");
}

function renderStats() {
  const stats = state.resume ? state.resume.stats : null;
  if (!stats) return;
  $("side-stats").innerHTML = Object.entries(stats)
    .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`)
    .join("");
}

// ---------------- Ask AI ---------------- //

async function ask(question) {
  question = question.trim();
  const box = $("answer");
  if (!state.resume) { box.innerHTML = note("warning", "Please upload a resume first."); return; }
  if (!question) { box.innerHTML = note("warning", "Please enter a question."); return; }

  const button = document.querySelector("#ask-form button");
  box.innerHTML = note("info", `<span class="spinner"></span>🤖 Thinking...`);

  await withBusy(button, "Thinking...", async () => {
    try {
      const data = await postJson("/api/ask", {
        question,
        chunks: state.resume.chunks,
        embeddings: state.resume.embeddings,
      });
      box.innerHTML = `<div class="answer-box markdown">${renderMarkdown(data.answer)}</div>`;
      $("context").textContent = data.context;
      $("context-box").classList.remove("hidden");
      state.resume.stats["Processing Time"] = `${data.seconds} sec`;
      renderStats();
      state.history.push({ question, answer: data.answer });
      renderHistory();
      $("question").value = "";
    } catch (err) {
      box.innerHTML = note("error", `❌ ${escapeHtml(err.message)}`);
    }
  });
}

function renderHistory() {
  const wrap = $("history-wrap");
  // The latest answer is already shown above, so history lists earlier turns.
  const earlier = state.history.slice(0, -1).reverse();
  if (!earlier.length) { wrap.classList.add("hidden"); return; }
  $("history").innerHTML = earlier.map((c) => `
    <div class="chat q"><b>👤 You</b>${escapeHtml(c.question)}</div>
    <div class="chat a markdown"><b>🤖 AI</b>${renderMarkdown(c.answer)}</div>`).join("");
  wrap.classList.remove("hidden");
}

// ---------------- Match ---------------- //

async function analyzeMatch() {
  const out = $("match-result");
  const jd = $("jd").value.trim();
  if (!state.resume) { out.innerHTML = note("warning", "Please upload a resume first."); return; }
  if (!jd) { out.innerHTML = note("warning", "Please paste a job description."); return; }

  await withBusy($("match-btn"), "Analyzing...", async () => {
    try {
      const r = await postJson("/api/match", { resume_text: state.resume.text, job_description: jd });
      const tags = (list, cls) => list.map((s) => `<span class="tag ${cls}">${escapeHtml(s)}</span>`).join("");
      out.innerHTML = `
        <h3>📊 Match Analysis</h3>
        <div class="metrics">
          <div class="metric"><span>Overall Match Score</span><strong>${r.score}%</strong></div>
          <div class="metric"><span>Semantic Similarity</span><strong>${r.semantic}%</strong></div>
          <div class="metric"><span>Skill Match</span><strong>${r.skill_score}%</strong></div>
        </div>
        <div class="progress"><div style="width:${Math.min(100, r.score)}%"></div></div>
        <h3>✅ Matching Skills</h3>
        ${r.matched.length ? `<div class="tags">${tags(r.matched, "ok")}</div>` : note("warning", "No matching skills found.")}
        <h3>❌ Missing Skills</h3>
        ${r.missing.length ? `<div class="tags">${tags(r.missing, "miss")}</div>` : note("success", "No missing skills. Great match!")}
        <h3>💡 Recommendation</h3>
        ${note(r.recommendation.level, escapeHtml(r.recommendation.message))}`;
    } catch (err) {
      out.innerHTML = note("error", `❌ ${escapeHtml(err.message)}`);
    }
  });
}

// ---------------- Interview ---------------- //

async function generateQuestions() {
  const list = $("questions");
  const jd = $("jd").value.trim();
  if (!state.resume) { toast("Upload a resume first."); return; }
  if (!jd) { toast("Paste a job description first."); $("jd").focus(); return; }

  await withBusy($("questions-btn"), "Generating Interview Questions...", async () => {
    try {
      const data = await postJson("/api/questions", { resume_text: state.resume.text, job_description: jd });
      state.questions = data.questions;
      list.innerHTML = data.questions
        .map((q, i) => `<li><button type="button" data-i="${i}">${escapeHtml(q)}</button></li>`)
        .join("");
      selectQuestion("");
    } catch (err) {
      list.innerHTML = `<li class="note error">❌ ${escapeHtml(err.message)}</li>`;
    }
  });
}

function selectQuestion(q) {
  state.selectedQuestion = q;
  const box = $("selected-question");
  const custom = $("custom-question");
  document.querySelectorAll("#questions button").forEach((b) => {
    b.classList.toggle("selected", state.questions[b.dataset.i] === q && q !== "");
  });
  if (q) {
    box.className = "note success";
    box.innerHTML = `<b>Selected question:</b> ${escapeHtml(q)}`;
    custom.classList.add("hidden");
  } else {
    box.className = "note info";
    box.textContent = state.questions.length
      ? "Click a question above to answer it — or type your own question here."
      : "Generate questions above, then click one to answer it — or type your own question here.";
    custom.classList.remove("hidden");
  }
}

async function evaluateAnswer() {
  const out = $("evaluation");
  const question = state.selectedQuestion || $("custom-question").value.trim();
  const answer = $("user-answer").value.trim();
  if (!question) { out.innerHTML = note("warning", "Select or type an interview question first."); return; }
  if (!answer) { out.innerHTML = note("warning", "Please write an answer."); return; }

  await withBusy($("evaluate-btn"), "Evaluating...", async () => {
    try {
      const data = await postJson("/api/evaluate", {
        question, answer, job_description: $("jd").value.trim(),
      });
      out.innerHTML = `<h3>🤖 AI Feedback</h3><div class="answer-box markdown">${renderMarkdown(data.feedback)}</div>`;
    } catch (err) {
      out.innerHTML = note("error", `❌ ${escapeHtml(err.message)}`);
    }
  });
}

// ---------------- Clear ---------------- //

function clearAll() {
  if (state.pdfUrl) URL.revokeObjectURL(state.pdfUrl);
  Object.assign(state, { resume: null, pdfUrl: null, history: [], questions: [], selectedQuestion: "" });
  $("file-input").value = "";
  $("drop-label").innerHTML = "Drag &amp; drop a PDF here, or <u>browse</u>";
  $("upload-status").innerHTML = "";
  $("answer").innerHTML = note("info", "Upload a resume and ask a question to begin.");
  $("context-box").classList.add("hidden");
  $("match-result").innerHTML = "";
  $("questions").innerHTML = "";
  $("evaluation").innerHTML = "";
  $("user-answer").value = "";
  $("custom-question").value = "";
  renderResume();
  renderHistory();
  selectQuestion("");
  toast("Cleared.");
}

// ---------------- Wire up ---------------- //

document.addEventListener("DOMContentLoaded", () => {
  const drop = $("dropzone");
  $("file-input").addEventListener("change", (e) => handleFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => {
    e.preventDefault(); drop.classList.remove("drag");
  }));
  drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));

  $("ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask($("question").value); });
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
    $("question").value = c.dataset.q;
    ask(c.dataset.q);
  }));

  $("match-btn").addEventListener("click", analyzeMatch);
  $("questions-btn").addEventListener("click", generateQuestions);
  $("questions").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const q = state.questions[b.dataset.i];
    selectQuestion(state.selectedQuestion === q ? "" : q);
  });
  $("evaluate-btn").addEventListener("click", evaluateAnswer);
  $("clear-btn").addEventListener("click", clearAll);
  selectQuestion("");
});
