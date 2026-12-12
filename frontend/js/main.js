// Shared helpers
const MODEL_COLORS = { logistic_regression: "#4f8cff", random_forest: "#34c38f", gradient_boosting: "#f1b44c" };
const MODEL_LABELS = { logistic_regression: "Logistic Regression", random_forest: "Random Forest", gradient_boosting: "Gradient Boosting" };

function fmt(v, digits = 3) {
  return v === null || v === undefined ? "–" : Number(v).toFixed(digits);
}

function showError(message) {
  const el = document.getElementById("status");
  if (!el) return;
  el.textContent = message;
  el.hidden = false;
}

const PLOT_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#cfd6e4", size: 12 }, margin: { t: 10, r: 10, b: 40, l: 50 },
  xaxis: { gridcolor: "#262d3d" }, yaxis: { gridcolor: "#262d3d" },
  legend: { orientation: "h", y: -0.25 },
};
const PLOT_CONFIG = { displayModeBar: false, responsive: true };
