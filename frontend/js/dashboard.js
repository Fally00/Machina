document.addEventListener("DOMContentLoaded", async () => {
  try {
    const o = await API.overview();
    document.getElementById("c-rule").textContent = `RUL ≤ ${o.rul_threshold} cycles`;
    if (!o.trained) {
      showError("Models are not trained yet. Run: python -m src.classification.train");
      return;
    }
    document.getElementById("c-train").textContent = o.dataset.n_train_engines + o.dataset.n_val_engines;
    document.getElementById("c-test").textContent = o.dataset.n_test_engines;
    document.getElementById("c-best").textContent = `${o.best_model.label} (${fmt(o.best_model.validation_auc)})`;

    const m = await API.metrics();
    const head = document.querySelector("#results-table thead");
    const body = document.querySelector("#results-table tbody");
    head.innerHTML = "<tr><th>Model</th><th>AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>";
    body.innerHTML = Object.entries(m.models).map(([name, e]) => {
      const t = e.test;
      return `<tr><td>${MODEL_LABELS[name] || name}</td><td>${fmt(t.auc)}</td><td>${fmt(t.accuracy)}</td>` +
             `<td>${fmt(t.precision)}</td><td>${fmt(t.recall)}</td><td>${fmt(t.f1)}</td></tr>`;
    }).join("");
  } catch (e) { showError(e.message); }
});
