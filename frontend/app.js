// frontend/app.js - Client-side logic for ChurnGuard AI

const state = {
  token: localStorage.getItem("cg_token") || "",
  user: null,
  apiOnline: false,
  uniPreview: null,
  uniModel: null,
};

function escapeHtml(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function getHeaders(extra = {}) {
  const headers = { ...extra };
  if (state.token) {
    headers["Authorization"] = `Bearer ${state.token}`;
  }
  return headers;
}

async function apiFetch(path, options = {}) {
  const base = getApiBaseUrl();
  if (!base) {
    throw new Error("Backend API URL is not configured yet. Click the API status pill in the top bar to connect your Render URL.");
  }
  const res = await fetch(`${base}${path}`, {
    ...options,
    headers: getHeaders(options.headers || {}),
  });
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    if (res.status === 401 && state.token) {
      clearSession();
    }
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

// ==================== NAVIGATION & AUTH UI ====================
function navigate(viewName) {
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  const target = document.getElementById(`view-${viewName}`);
  if (target) target.classList.add("active");

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === viewName);
  });

  if (viewName === "profile" && state.user) {
    loadProfileData();
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function updateAuthUI() {
  const loggedIn = Boolean(state.user);
  document.getElementById("guestActions").classList.toggle("hidden", loggedIn);
  document.getElementById("userActions").classList.toggle("hidden", !loggedIn);

  document.querySelectorAll("[data-lock-tag]").forEach((el) => {
    el.classList.toggle("hidden", loggedIn);
  });
  document.querySelectorAll("[data-auth-gate]").forEach((el) => {
    el.classList.toggle("hidden", loggedIn);
  });
  document.querySelectorAll("[data-protected]").forEach((el) => {
    el.classList.toggle("hidden", !loggedIn);
  });

  if (loggedIn) {
    const initials = (state.user.full_name || "U").trim().charAt(0).toUpperCase();
    document.getElementById("navAvatar").textContent = initials;
    document.getElementById("navUserName").textContent = state.user.full_name.split(" ")[0];
  }
}

function clearSession() {
  state.token = "";
  state.user = null;
  localStorage.removeItem("cg_token");
  updateAuthUI();
}

const authDialog = document.getElementById("authDialog");
const apiDialog = document.getElementById("apiDialog");

function openAuthModal(mode = "login") {
  switchAuthTab(mode);
  document.getElementById("loginError").textContent = "";
  document.getElementById("signupError").textContent = "";
  authDialog.showModal();
}

function switchAuthTab(mode) {
  document.querySelectorAll(".auth-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.authTab === mode);
  });
  document.getElementById("loginForm").classList.toggle("hidden", mode !== "login");
  document.getElementById("signupForm").classList.toggle("hidden", mode !== "signup");
}

function attachBackdropDismiss(dialogEl) {
  dialogEl.addEventListener("click", (e) => {
    if (e.target === dialogEl) dialogEl.close();
  });
}

// ==================== API HEALTH & PUBLIC DATA ====================
async function checkApiStatus() {
  const dot = document.getElementById("apiDot");
  const txt = document.getElementById("apiStatusText");
  const base = getApiBaseUrl();

  if (!base) {
    state.apiOnline = false;
    dot.className = "dot offline";
    txt.textContent = "Connect API";
    return;
  }

  try {
    const res = await fetch(`${base}/health`);
    if (res.ok) {
      state.apiOnline = true;
      dot.className = "dot online";
      txt.textContent = "API Online";
      loadPublicOverview();
      loadPublicModels();
      if (state.token) {
        await restoreUserSession();
      }
      return;
    }
  } catch {
    // Backend sleeping or unreachable
  }
  state.apiOnline = false;
  dot.className = "dot offline";
  txt.textContent = "API Offline";
}

async function loadPublicOverview() {
  try {
    const data = await apiFetch("/api/overview");
    const k = data.kpis;
    document.getElementById("kpiTotal").textContent = k.total_customers.toLocaleString();
    document.getElementById("kpiChurnRate").textContent = `${k.churn_rate}%`;
    document.getElementById("kpiChurnedCount").textContent = `${k.churned_customers.toLocaleString()} customers left`;
    document.getElementById("kpiRetained").textContent = k.retained_customers.toLocaleString();
    document.getElementById("kpiAvgCharge").textContent = `$${k.avg_monthly_charges}`;

    const tbody = document.querySelector("#overviewSampleTable tbody");
    tbody.innerHTML = data.sample_rows
      .map(
        (r) => `
      <tr>
        <td>${escapeHtml(r.customerID)}</td>
        <td>${escapeHtml(r.gender)}</td>
        <td>${escapeHtml(r.tenure)} mo</td>
        <td>${escapeHtml(r.Contract)}</td>
        <td>${escapeHtml(r.InternetService)}</td>
        <td>$${escapeHtml(r.MonthlyCharges)}</td>
        <td><span class="tag ${r.Churn === "Yes" ? "tag-yes" : "tag-no"}">${escapeHtml(r.Churn)}</span></td>
      </tr>`
      )
      .join("");
  } catch {
    // Keep built-in static fallback
  }
}

async function loadPublicModels() {
  try {
    const data = await apiFetch("/api/models");
    const tbody = document.querySelector("#modelResultsTable tbody");
    const best = data.best_model;
    tbody.innerHTML = data.results
      .map(
        (r) => `
      <tr class="${r.Model === best ? "row-highlight" : ""}">
        <td><strong>${escapeHtml(r.Model)}</strong></td>
        <td>${escapeHtml(r.Accuracy)}</td>
        <td>${escapeHtml(r.Precision)}</td>
        <td>${escapeHtml(r.Recall)}</td>
        <td><strong>${escapeHtml(r["F1-Score"])}</strong></td>
      </tr>`
      )
      .join("");
    const bestRow = data.results.find((r) => r.Model === best);
    if (bestRow) {
      document.getElementById("bestModelTitle").textContent =
        `${best} — ${bestRow.Accuracy}% Accuracy | ${bestRow["F1-Score"]}% F1-Score`;
    }
  } catch {
    // Keep static fallback
  }
}

async function restoreUserSession() {
  try {
    const data = await apiFetch("/api/auth/me");
    state.user = data.user;
    updateAuthUI();
  } catch {
    clearSession();
  }
}

// ==================== RESULT RENDERING HELPERS ====================
function renderRiskCardHtml(res, tips = []) {
  const cls =
    res.risk_level === "High Risk"
      ? "risk-high"
      : res.risk_level === "Medium Risk"
      ? "risk-medium"
      : "risk-low";
  const icon = res.risk_level === "High Risk" ? "🔴" : res.risk_level === "Medium Risk" ? "🟡" : "🟢";
  const verdict = res.churn === "Yes" ? "Likely to Churn (Leave)" : "Likely to Stay (Retained)";
  const retentionConf = (100 - Number(res.probability)).toFixed(2);

  const tipsHtml = tips.length
    ? `<div style="margin-top:0.85rem;">
         <strong>Recommended Retention Actions:</strong>
         <ul class="tips-list">${tips.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul>
       </div>`
    : "";

  return `
    <div class="result-card ${cls}">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
        <strong style="font-size:1.15rem;">${icon} ${verdict} — ${escapeHtml(res.risk_level)}</strong>
        <span class="pill">Model: ${escapeHtml(res.model_used || "Best Model")}</span>
      </div>
      <div class="prob-bar-bg">
        <div class="prob-bar-fill" style="width:${Math.min(100, Number(res.probability))}%"></div>
      </div>
      <p style="margin:0;">
        Churn Probability: <strong>${escapeHtml(res.probability)}%</strong> &nbsp;|&nbsp;
        Retention Confidence: <strong>${retentionConf}%</strong>
      </p>
      ${tipsHtml}
    </div>
  `;
}

function renderDynamicTable(rows) {
  if (!rows || !rows.length) return "<p class='muted'>No rows to display.</p>";
  const cols = Object.keys(rows[0]);
  return `
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows
            .map(
              (r) => `<tr>${cols.map((c) => `<td>${escapeHtml(r[c])}</td>`).join("")}</tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
  `;
}

function triggerCsvDownload(csvText, filename) {
  const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// ==================== PROFILE ====================
async function loadProfileData() {
  try {
    const data = await apiFetch("/api/auth/me");
    state.user = data.user;
    updateAuthUI();

    document.getElementById("profileAvatar").textContent = data.user.full_name.charAt(0).toUpperCase();
    document.getElementById("profileDisplayName").textContent = data.user.full_name;
    document.getElementById("profileDisplayEmail").textContent = data.user.email;
    document.getElementById("profNameInput").value = data.user.full_name;
    document.getElementById("profCompanyInput").value = data.user.company || "";
    document.getElementById("profTotalPreds").textContent = data.stats.total_predictions;
    document.getElementById("profHighRisk").textContent = data.stats.high_risk_count;

    const wrap = document.getElementById("profileHistoryWrap");
    if (!data.history.length) {
      wrap.innerHTML = "<p class='muted'>No predictions recorded yet. Run a prediction to see it logged here.</p>";
    } else {
      wrap.innerHTML = renderDynamicTable(
        data.history.map((h) => ({
          Time: h.created_at,
          Mode: h.mode,
          Details: h.summary,
          Prediction: h.predicted_churn,
          "Prob (%)": h.probability,
          Risk: h.risk_level,
        }))
      );
    }
  } catch (err) {
    document.getElementById("profileHistoryWrap").innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
  }
}

// ==================== UNIVERSAL MODE HANDLERS ====================
function renderUniversalPreview(data) {
  state.uniPreview = data;
  state.uniModel = null;
  document.getElementById("uniResultsCard").classList.add("hidden");
  document.getElementById("uniPredictCard").classList.add("hidden");

  const box = document.getElementById("uniPreviewBox");
  box.classList.remove("hidden");
  box.innerHTML = `
    <div style="margin-top:1rem;">
      <p><strong>Loaded:</strong> ${escapeHtml(data.source_name)} (${data.rows.toLocaleString()} rows × ${data.cols} columns)</p>
      ${renderDynamicTable(data.preview.slice(0, 6))}
    </div>
  `;

  const targetSel = document.getElementById("uniTargetCol");
  targetSel.innerHTML = data.columns
    .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
    .join("");
  targetSel.value = data.target_guess;

  syncPositiveOptions();
  document.getElementById("uniDropCols").value = data.id_guesses.join(", ");
  document.getElementById("uniTrainCard").classList.remove("hidden");
}

function syncPositiveOptions() {
  if (!state.uniPreview) return;
  const col = document.getElementById("uniTargetCol").value;
  const vals = state.uniPreview.unique_values[col] || ["Yes", "No"];
  const posSel = document.getElementById("uniPositiveLabel");
  posSel.innerHTML = vals.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
  if (vals.includes(state.uniPreview.positive_guess)) {
    posSel.value = state.uniPreview.positive_guess;
  }
}

function renderUniversalTrained(data) {
  state.uniModel = data;
  const bestRow = data.results.find((r) => r.Model === data.best_name) || data.results[0];

  document.getElementById("uniKpiGrid").innerHTML = `
    <div class="kpi-card"><span class="kpi-label">Best Model</span><strong class="kpi-value" style="font-size:1.25rem;">${escapeHtml(data.best_name)}</strong></div>
    <div class="kpi-card"><span class="kpi-label">Test Accuracy</span><strong class="kpi-value">${escapeHtml(bestRow.Accuracy)}%</strong></div>
    <div class="kpi-card"><span class="kpi-label">Test F1-Score</span><strong class="kpi-value">${escapeHtml(bestRow["F1-Score"])}%</strong></div>
    <div class="kpi-card"><span class="kpi-label">Dataset Churn Rate</span><strong class="kpi-value text-danger">${escapeHtml(data.churn_rate)}%</strong></div>
  `;

  document.getElementById("uniModelTableWrap").innerHTML = renderDynamicTable(data.results);

  const maxImp = Math.max(...data.importance.map((x) => Number(x.Importance)), 0.01);
  document.getElementById("uniImportanceBars").innerHTML = data.importance
    .slice(0, 8)
    .map((item) => {
      const pct = Math.round((Number(item.Importance) / maxImp) * 100);
      return `
        <div class="bar-item">
          <span title="${escapeHtml(item.Feature)}">${escapeHtml(item.Feature)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          <span>${Number(item.Importance).toFixed(3)}</span>
        </div>`;
    })
    .join("");

  // Build dynamic single customer form from feature_schema
  const fieldsWrap = document.getElementById("uniDynamicFields");
  fieldsWrap.innerHTML = data.feature_schema
    .map((f) => {
      if (f.type === "numeric") {
        const step = f.is_int ? "1" : "0.1";
        const val = f.is_int ? Math.round(f.default) : Number(f.default).toFixed(2);
        return `
          <label>${escapeHtml(f.name)}
            <input type="number" step="${step}" name="${escapeHtml(f.name)}" value="${escapeHtml(val)}" data-num="1" required />
          </label>`;
      }
      return `
        <label>${escapeHtml(f.name)}
          <select name="${escapeHtml(f.name)}">
            ${f.options.map((opt) => `<option value="${escapeHtml(opt)}">${escapeHtml(opt)}</option>`).join("")}
          </select>
        </label>`;
    })
    .join("");

  document.getElementById("uniSingleResult").classList.add("hidden");
  document.getElementById("uniBatchResult").classList.add("hidden");
  document.getElementById("uniResultsCard").classList.remove("hidden");
  document.getElementById("uniPredictCard").classList.remove("hidden");
}

// ==================== EVENT WIRING ====================
document.addEventListener("DOMContentLoaded", () => {
  attachBackdropDismiss(authDialog);
  attachBackdropDismiss(apiDialog);

  // Navigation buttons
  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => navigate(btn.dataset.nav));
  });

  // Sub-tabs
  document.querySelectorAll(".subtab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const parent = tab.closest(".protected-area");
      parent.querySelectorAll(".subtab").forEach((t) => t.classList.remove("active"));
      parent.querySelectorAll(".subtab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`subtab-${tab.dataset.subtab}`).classList.add("active");
    });
  });

  // Auth modal buttons
  document.getElementById("openLoginBtn").addEventListener("click", () => openAuthModal("login"));
  document.getElementById("openSignupBtn").addEventListener("click", () => openAuthModal("signup"));
  document.getElementById("closeAuthBtn").addEventListener("click", () => authDialog.close());
  document.querySelectorAll("[data-open-auth]").forEach((btn) => {
    btn.addEventListener("click", () => openAuthModal(btn.dataset.openAuth));
  });
  document.querySelectorAll(".auth-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchAuthTab(tab.dataset.authTab));
  });

  // API config dialog
  document.getElementById("apiStatusBtn").addEventListener("click", () => {
    document.getElementById("apiUrlInput").value = getApiBaseUrl();
    document.getElementById("apiConfigMsg").textContent = "";
    apiDialog.showModal();
  });
  document.getElementById("closeApiBtn").addEventListener("click", () => apiDialog.close());
  document.getElementById("resetApiBtn").addEventListener("click", async () => {
    localStorage.removeItem("cg_api_url");
    document.getElementById("apiUrlInput").value = getApiBaseUrl();
    await checkApiStatus();
    document.getElementById("apiConfigMsg").textContent = "Reset to automatic detection.";
  });
  document.getElementById("apiConfigForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = document.getElementById("apiUrlInput").value.trim().replace(/\/+$/, "");
    if (url) localStorage.setItem("cg_api_url", url);
    await checkApiStatus();
    document.getElementById("apiConfigMsg").textContent = state.apiOnline
      ? "Connected successfully!"
      : "Could not reach /health on that URL (if on Render free tier, wait 20s for wake-up and try again).";
  });

  // Login submit
  document.getElementById("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = document.getElementById("loginError");
    errEl.textContent = "";
    try {
      const data = await apiFetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: document.getElementById("loginEmail").value,
          password: document.getElementById("loginPassword").value,
        }),
      });
      state.token = data.token;
      state.user = data.user;
      localStorage.setItem("cg_token", data.token);
      updateAuthUI();
      authDialog.close();
    } catch (err) {
      errEl.textContent = err.message;
    }
  });

  // Signup submit
  document.getElementById("signupForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = document.getElementById("signupError");
    errEl.textContent = "";
    try {
      const data = await apiFetch("/api/auth/signup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: document.getElementById("signupName").value,
          email: document.getElementById("signupEmail").value,
          company: document.getElementById("signupCompany").value,
          password: document.getElementById("signupPassword").value,
        }),
      });
      state.token = data.token;
      state.user = data.user;
      localStorage.setItem("cg_token", data.token);
      updateAuthUI();
      authDialog.close();
    } catch (err) {
      errEl.textContent = err.message;
    }
  });

  // Logout
  document.getElementById("logoutBtn").addEventListener("click", async () => {
    try {
      await apiFetch("/api/auth/logout", { method: "POST" });
    } catch {
      // Ignore network errors on logout
    }
    clearSession();
    navigate("overview");
  });

  // Profile update
  document.getElementById("profileUpdateForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msgEl = document.getElementById("profileSaveMsg");
    msgEl.textContent = "";
    try {
      const data = await apiFetch("/api/auth/profile", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          full_name: document.getElementById("profNameInput").value,
          company: document.getElementById("profCompanyInput").value,
        }),
      });
      state.user = data.user;
      updateAuthUI();
      document.getElementById("profileDisplayName").textContent = data.user.full_name;
      document.getElementById("profileAvatar").textContent = data.user.full_name.charAt(0).toUpperCase();
      msgEl.textContent = "Profile saved!";
    } catch (err) {
      msgEl.textContent = err.message;
    }
  });

  // Telco single prediction
  document.getElementById("telcoForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const payload = {};
    for (const [k, v] of formData.entries()) {
      if (["SeniorCitizen", "tenure"].includes(k)) payload[k] = Number.parseInt(v, 10);
      else if (["MonthlyCharges", "TotalCharges"].includes(k)) payload[k] = Number.parseFloat(v);
      else payload[k] = v;
    }
    const outBox = document.getElementById("telcoSingleResult");
    outBox.classList.remove("hidden");
    outBox.innerHTML = "<p class='muted'>Running prediction...</p>";
    try {
      const res = await apiFetch("/api/predict/telco", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      outBox.innerHTML = renderRiskCardHtml(res, res.retention_tips);
    } catch (err) {
      outBox.innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
    }
  });

  // Telco batch template & upload
  document.getElementById("downloadTelcoTemplateBtn").addEventListener("click", () => {
    const base = getApiBaseUrl();
    if (!base) {
      alert("Connect your Backend API first.");
      return;
    }
    window.open(`${base}/api/telco-template`, "_blank");
  });

  document.getElementById("telcoBatchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = document.getElementById("telcoBatchFile").files[0];
    if (!file) return;
    const outBox = document.getElementById("telcoBatchResult");
    outBox.classList.remove("hidden");
    outBox.innerHTML = "<p class='muted'>Scoring CSV rows...</p>";
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await apiFetch("/api/predict/telco-batch", { method: "POST", body: fd });
      outBox.innerHTML = `
        <div class="kpi-grid" style="margin-top:1rem;">
          <div class="kpi-card"><span class="kpi-label">Rows Scored</span><strong class="kpi-value">${res.rows_processed}</strong></div>
          <div class="kpi-card"><span class="kpi-label">Predicted Churn</span><strong class="kpi-value text-danger">${res.predicted_churn_count}</strong></div>
          <div class="kpi-card"><span class="kpi-label">High Risk</span><strong class="kpi-value text-danger">${res.high_risk_count}</strong></div>
          <div class="kpi-card" style="justify-content:center;">
            <button type="button" class="btn btn-primary" id="dlTelcoBatchBtn">Download Scored CSV</button>
          </div>
        </div>
        ${renderDynamicTable(res.preview)}
      `;
      document.getElementById("dlTelcoBatchBtn").addEventListener("click", () => {
        triggerCsvDownload(res.csv_output, "telco_churn_predictions.csv");
      });
    } catch (err) {
      outBox.innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
    }
  });

  // Universal mode: upload / demos
  document.getElementById("universalUploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = document.getElementById("uniFileInput").files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file_format", document.getElementById("uniFileFormat").value);
    fd.append("file", file);
    try {
      const data = await apiFetch("/api/universal/preview", { method: "POST", body: fd });
      renderUniversalPreview(data);
    } catch (err) {
      alert(err.message);
    }
  });

  async function loadDemo(demoName) {
    const fd = new FormData();
    fd.append("demo", demoName);
    try {
      const data = await apiFetch("/api/universal/preview", { method: "POST", body: fd });
      renderUniversalPreview(data);
    } catch (err) {
      alert(err.message);
    }
  }

  document.getElementById("loadSpotifyDemoBtn").addEventListener("click", () => loadDemo("spotify"));
  document.getElementById("loadTelcoDemoBtn").addEventListener("click", () => loadDemo("telco"));
  document.getElementById("uniTargetCol").addEventListener("change", syncPositiveOptions);

  // Universal train
  document.getElementById("uniTrainBtn").addEventListener("click", async () => {
    if (!state.uniPreview) return;
    const btn = document.getElementById("uniTrainBtn");
    btn.disabled = true;
    btn.textContent = "Training 3 ML Models...";
    const dropRaw = document.getElementById("uniDropCols").value;
    const dropCols = dropRaw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    try {
      const data = await apiFetch("/api/universal/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.uniPreview.dataset_id,
          target_col: document.getElementById("uniTargetCol").value,
          positive_label: document.getElementById("uniPositiveLabel").value,
          drop_cols: dropCols,
        }),
      });
      renderUniversalTrained(data);
    } catch (err) {
      alert(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Train & Compare 3 ML Models";
    }
  });

  // Universal single prediction
  document.getElementById("uniDynamicForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.uniModel) return;
    const inputs = {};
    e.target.querySelectorAll("input, select").forEach((el) => {
      inputs[el.name] = el.dataset.num ? Number(el.value) : el.value;
    });
    const outBox = document.getElementById("uniSingleResult");
    outBox.classList.remove("hidden");
    outBox.innerHTML = "<p class='muted'>Predicting...</p>";
    try {
      const res = await apiFetch("/api/universal/predict-one", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: state.uniModel.model_id, inputs }),
      });
      outBox.innerHTML = renderRiskCardHtml(res);
    } catch (err) {
      outBox.innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
    }
  });

  // Universal batch prediction
  document.getElementById("uniBatchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.uniModel) return;
    const file = document.getElementById("uniBatchFile").files[0];
    if (!file) return;
    const outBox = document.getElementById("uniBatchResult");
    outBox.classList.remove("hidden");
    outBox.innerHTML = "<p class='muted'>Scoring file...</p>";
    const fd = new FormData();
    fd.append("model_id", state.uniModel.model_id);
    fd.append("file_format", document.getElementById("uniBatchFmt").value);
    fd.append("file", file);
    try {
      const res = await apiFetch("/api/universal/predict-batch", { method: "POST", body: fd });
      outBox.innerHTML = `
        <div class="kpi-grid" style="margin-top:1rem;">
          <div class="kpi-card"><span class="kpi-label">Rows Scored</span><strong class="kpi-value">${res.rows_processed}</strong></div>
          <div class="kpi-card"><span class="kpi-label">Predicted Churn</span><strong class="kpi-value text-danger">${res.predicted_churn_count}</strong></div>
          <div class="kpi-card"><span class="kpi-label">High Risk</span><strong class="kpi-value text-danger">${res.high_risk_count}</strong></div>
          <div class="kpi-card" style="justify-content:center;">
            <button type="button" class="btn btn-primary" id="dlUniBatchBtn">Download Scored CSV</button>
          </div>
        </div>
        ${renderDynamicTable(res.preview)}
      `;
      document.getElementById("dlUniBatchBtn").addEventListener("click", () => {
        triggerCsvDownload(res.csv_output, "custom_churn_predictions.csv");
      });
    } catch (err) {
      outBox.innerHTML = `<p class="form-error">${escapeHtml(err.message)}</p>`;
    }
  });

  updateAuthUI();
  checkApiStatus();
});
