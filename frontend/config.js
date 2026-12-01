// frontend/config.js
// Set your deployed Render API URL here after deploying api.py on Render.
// Example: "https://churnguard-api.onrender.com"

window.CHURNGUARD_CONFIG = {
  RENDER_API_URL: "https://churnguard-api-vk2y.onrender.com",
};

function getApiBaseUrl() {
  const saved = localStorage.getItem("cg_api_url");
  if (saved && saved.trim()) {
    return saved.trim().replace(/\/+$/, "");
  }
  const host = window.location.hostname;
  if (host === "localhost" || host === "127.0.0.1") {
    return window.location.port === "8000"
      ? window.location.origin
      : "http://127.0.0.1:8000";
  }
  return (window.CHURNGUARD_CONFIG.RENDER_API_URL || "").replace(/\/+$/, "");
}
