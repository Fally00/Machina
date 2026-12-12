// All backend calls go through here (contract: docs/API_DOCUMENTATION.md)
const API = {
  async request(path, options = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  },
  get(path) { return this.request(path); },
  post(path, body) { return this.request(path, { method: "POST", body: JSON.stringify(body) }); },

  overview: () => API.get("/api/overview"),
  models: () => API.get("/api/models"),
  metrics: () => API.get("/api/metrics"),
  engines: () => API.get("/api/engines"),
  trajectory: (id, model) => API.get(`/api/engines/${id}/trajectory?model=${encodeURIComponent(model)}`),
  predict: (body) => API.post("/api/predict/risk", body),
};
