"use strict";

const $ = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));

const messageInput = $("message");
const batchInput = $("batch");

function updateCounts() {
  $("char-count").textContent = `${messageInput.value.length.toLocaleString()} / 10,000`;
  const lines = batchInput.value.split("\n").filter((line) => line.trim()).length;
  $("batch-count").textContent = `${lines} message${lines === 1 ? "" : "s"}`;
}
messageInput.addEventListener("input", updateCounts);
batchInput.addEventListener("input", updateCounts);

document.querySelectorAll(".sample").forEach((button) => {
  button.addEventListener("click", () => {
    messageInput.value = button.dataset.sample;
    updateCounts();
    messageInput.focus();
  });
});

$("tab-single").addEventListener("click", () => switchTab("single"));
$("tab-batch").addEventListener("click", () => switchTab("batch"));

function switchTab(tab) {
  const single = tab === "single";
  $("tab-single").classList.toggle("active", single);
  $("tab-batch").classList.toggle("active", !single);
  $("tab-single").setAttribute("aria-selected", String(single));
  $("tab-batch").setAttribute("aria-selected", String(!single));
  $("panel-single").hidden = !single;
  $("panel-batch").hidden = single;
}

document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    if (!$("panel-batch").hidden) analyzeBatch();
    else analyze();
  }
});

$("clear").addEventListener("click", () => {
  messageInput.value = "";
  $("result").hidden = true;
  $("alert").hidden = true;
  updateCounts();
});

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}

function showError(elementId, error) {
  const box = $(elementId);
  box.textContent = error.message || "Something went wrong.";
  box.hidden = false;
}

function signalRows(signals) {
  const labels = {
    url_count: "Links", phone_count: "Phone numbers", money_count: "Money mentions",
    exclamation_count: "Excitement", urgency_words: "Urgency words", reward_words: "Reward words",
    action_words: "Call-to-action", uppercase_ratio: "Uppercase share", digit_ratio: "Digit share",
  };
  return Object.entries(labels).map(([key, label]) => `
    <div class="signal"><span>${label}</span><b>${Number(signals[key] || 0).toFixed(2)}</b></div>
  `).join("");
}

function renderPrediction(item) {
  const pct = Math.round(item.spam_score * 100);
  const spam = item.label === "spam";
  const color = spam ? "var(--danger)" : "var(--success)";
  const explanation = item.explanation.length
    ? item.explanation.map((entry) => `<span class="chip ${entry.direction}">${escapeHtml(entry.feature)}<small>${entry.weight > 0 ? "+" : ""}${entry.weight}</small></span>`).join("")
    : '<span class="chip">No standout features</span>';

  return `
    <div class="verdict ${item.label}">
      <div class="ring" style="--pct:${pct}; --ring-color:${color}">
        <div class="ring-inner"><strong>${pct}%</strong><span>spam score</span></div>
      </div>
      <div>
        <div class="verdict-label">
          <h3>${spam ? "Likely spam" : "Looks legitimate"}</h3>
          <span class="pill ${item.risk}">${item.risk} risk</span>
        </div>
        <p>${spam
          ? "The model saw patterns common in spam: reward language, contact requests, links or phone numbers."
          : "No strong spam indicators found. Treat unexpected messages with care regardless."}</p>
        <div class="meta-row">
          <span>Confidence <b>${(item.confidence * 100).toFixed(1)}%</b></span>
          <span>Cutoff <b>${item.threshold}</b></span>
          <span>Model <b>${escapeHtml(item.model_name)}</b></span>
          <span>Latency <b>${item.latency_ms ?? "—"} ms</b></span>
        </div>
      </div>
    </div>
    <div class="result-grid">
      <div class="result-box">
        <h4>What drove this verdict</h4>
        <div class="chips">${explanation}</div>
        <div class="normalized">Normalized text used by the model:<code>${escapeHtml(item.normalized_text) || "(empty)"}</code></div>
      </div>
      <div class="result-box">
        <h4>Signal analysis</h4>
        <div class="signal-list">${signalRows(item.signals)}</div>
      </div>
    </div>`;
}

async function analyze() {
  const text = messageInput.value.trim();
  if (!text) {
    showError("alert", new Error("Please enter a message first."));
    return;
  }
  $("alert").hidden = true;
  $("result").hidden = true;
  const button = $("analyze");
  button.disabled = true;
  button.textContent = "Analyzing…";
  try {
    const payload = await postJSON("/predict", { message: text });
    $("result").innerHTML = renderPrediction(payload);
    $("result").hidden = false;
  } catch (error) {
    showError("alert", error);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Analyze message <span aria-hidden="true">→</span>';
  }
}

async function analyzeBatch() {
  const messages = batchInput.value.split("\n").map((line) => line.trim()).filter(Boolean);
  if (!messages.length) {
    showError("batch-alert", new Error("Add at least one message."));
    return;
  }
  $("batch-alert").hidden = true;
  $("batch-result").hidden = true;
  try {
    const payload = await postJSON("/predict/batch", { messages });
    const rows = payload.results.map((item, index) => `
      <tr>
        <td><span class="muted">#${index + 1}</span><br>${escapeHtml(messages[index])}</td>
        <td><span class="tag ${item.label}">${item.label.toUpperCase()}</span></td>
        <td>${Math.round(item.spam_score * 100)}%</td>
        <td>${item.risk}</td>
      </tr>`).join("");
    $("batch-result").innerHTML = `
      <div class="batch-summary">
        <div class="summary-card"><strong>${payload.count}</strong><span>messages</span></div>
        <div class="summary-card"><strong style="color:var(--danger)">${payload.spam}</strong><span>spam</span></div>
        <div class="summary-card"><strong style="color:var(--success)">${payload.ham}</strong><span>ham</span></div>
        <div class="summary-card"><strong>${payload.latency_ms} ms</strong><span>total time</span></div>
      </div>
      <table class="batch-table">
        <thead><tr><th>Message</th><th>Verdict</th><th>Spam score</th><th>Risk</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
    $("batch-result").hidden = false;
  } catch (error) {
    showError("batch-alert", error);
  }
}

$("analyze").addEventListener("click", analyze);
$("analyze-batch").addEventListener("click", analyzeBatch);

async function loadModelInfo() {
  try {
    const response = await fetch("/model");
    if (!response.ok) throw new Error("unavailable");
    const info = await response.json();
    const metrics = info.test_metrics;
    $("model-badge").textContent = `${info.model_name} · v${info.model_version}`;
    $("model-report").innerHTML = [
      ["Test F1", metrics.f1], ["Precision", metrics.precision], ["Recall", metrics.recall],
      ["ROC-AUC", metrics.roc_auc], ["PR-AUC", metrics.pr_auc], ["Decision threshold", info.threshold],
    ].map(([label, value]) => `<div class="metric-tile"><strong>${value}</strong><span>${label}</span></div>`).join("");
    $("hero-stats").innerHTML = `
      <div class="stat"><strong>${metrics.f1}</strong><span>test F1</span></div>
      <div class="stat"><strong>${metrics.roc_auc}</strong><span>ROC-AUC</span></div>
      <div class="stat"><strong>${info.dataset.rows.toLocaleString()}</strong><span>training messages</span></div>`;
    $("model-status").classList.add("ready");
    $("model-status").innerHTML = `<span class="status-dot"></span> Model ready · ${info.dataset.rows.toLocaleString()} messages`;
  } catch {
    $("model-status").innerHTML = '<span class="status-dot"></span> Model not trained';
    $("model-report").innerHTML = '<p class="muted">Train the model with <code>python -m spamshield.cli train</code> to see metrics here.</p>';
  }
}

loadModelInfo();
updateCounts();
