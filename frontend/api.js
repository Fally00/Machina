/**
 * Machina API Client (Rayan)
 *
 * The single frontend module that communicates with the Flask backend.
 * Pure fetch helpers only — never touches the DOM or Plotly.
 * Endpoints match docs/API_DOCUMENTATION.md.
 */
(function (global) {
  "use strict";

  const BASE_URL = "";

  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.name = "ApiError";
      this.status = status;
    }
  }

  async function request(path, options) {
    let response;
    try {
      response = await fetch(BASE_URL + path, options);
    } catch (networkErr) {
      throw new ApiError(
        "Cannot reach the Machina backend. Start it with `python run.py`.",
        0
      );
    }

    let payload = null;
    try {
      payload = await response.json();
    } catch (_parseErr) {
      payload = null;
    }

    if (!response.ok) {
      const msg =
        (payload && typeof payload.error === "string" && payload.error) ||
        `Request failed with status ${response.status}`;
      throw new ApiError(msg, response.status);
    }

    return payload;
  }

  function getHealth() {
    return request("/api/health", { method: "GET" });
  }

  function getOverview() {
    return request("/api/overview", { method: "GET" });
  }

  function getModels() {
    return request("/api/models", { method: "GET" });
  }

  function getFeatures() {
    return request("/api/features", { method: "GET" });
  }

  function getMetrics() {
    return request("/api/metrics", { method: "GET" });
  }

  function getEngines() {
    return request("/api/engines", { method: "GET" });
  }

  function getEngineTrajectory(engineId, model) {
    const query = model ? `?model=${encodeURIComponent(model)}` : "";
    return request(`/api/engines/${encodeURIComponent(engineId)}/trajectory${query}`, {
      method: "GET",
    });
  }

  function predictRisk(payload) {
    return request("/api/predict/risk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  global.MachinaAPI = Object.freeze({
    ApiError,
    getHealth,
    getOverview,
    getModels,
    getFeatures,
    getMetrics,
    getEngines,
    getEngineTrajectory,
    predictRisk,
  });
})(window);
