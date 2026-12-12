document.addEventListener("DOMContentLoaded", async () => {
  let m;
  try { m = await API.metrics(); } catch (e) { showError(e.message); return; }

  const c = m.config;
  document.getElementById("cfg-line").textContent =
    `${c.dataset} · RUL ≤ ${c.rul_threshold} = Approaching Maintenance · ${c.split} · ${c.cv} · window ${c.window} · ${c.n_features} features`;

  const splitSel = document.getElementById("split");
  const names = Object.keys(m.models);

  function drawTable() {
    const split = splitSel.value;
    document.querySelector("#metrics-table thead").innerHTML =
      "<tr><th>Model</th><th>AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>CV AUC (mean ± std)</th></tr>";
    document.querySelector("#metrics-table tbody").innerHTML = names.map((n) => {
      const e = m.models[n], t = e[split];
      const cv = e.cv_auc_mean !== undefined ? `${fmt(e.cv_auc_mean)} ± ${fmt(e.cv_auc_std)}` : "–";
      return `<tr><td>${MODEL_LABELS[n] || n}</td><td>${fmt(t.auc)}</td><td>${fmt(t.accuracy)}</td>` +
             `<td>${fmt(t.precision)}</td><td>${fmt(t.recall)}</td><td>${fmt(t.f1)}</td><td>${cv}</td></tr>`;
    }).join("");
  }

  function drawRoc() {
    const split = splitSel.value;
    const traces = names.filter((n) => m.models[n][split].roc).map((n) => {
      const t = m.models[n][split];
      return { x: t.roc.fpr, y: t.roc.tpr, mode: "lines", name: `${MODEL_LABELS[n]} (AUC ${fmt(t.auc)})`,
               line: { color: MODEL_COLORS[n], width: 2.5 } };
    });
    traces.push({ x: [0, 1], y: [0, 1], mode: "lines", name: "Chance", line: { color: "#59627a", dash: "dot" } });
    Plotly.react("roc", traces, { ...PLOT_LAYOUT, xaxis: { ...PLOT_LAYOUT.xaxis, title: "False positive rate" },
                                  yaxis: { ...PLOT_LAYOUT.yaxis, title: "True positive rate" } }, PLOT_CONFIG);
  }

  function drawConfusion() {
    const split = splitSel.value;
    document.getElementById("cms").innerHTML = names.map((n) => {
      const [[tn, fp], [fn, tp]] = m.models[n][split].confusion_matrix;
      return `<div class="cm"><div class="k">${MODEL_LABELS[n]}</div>
        <table><tr><th></th><th>Pred Normal</th><th>Pred Maintenance</th></tr>
        <tr><th>Actual Normal</th><td>${tn}</td><td class="warn">${fp}</td></tr>
        <tr><th>Actual Maintenance</th><td class="warn">${fn}</td><td>${tp}</td></tr></table></div>`;
    }).join("");
  }

  function drawSensitivity() {
    const thr = Object.keys(m.threshold_sensitivity);
    const traces = names.map((n) => ({
      x: thr.map((t) => `RUL ≤ ${t}`), y: thr.map((t) => m.threshold_sensitivity[t][n].f1),
      type: "bar", name: MODEL_LABELS[n], marker: { color: MODEL_COLORS[n] },
    }));
    Plotly.react("sens", traces, { ...PLOT_LAYOUT, barmode: "group",
      yaxis: { ...PLOT_LAYOUT.yaxis, title: "F1 (test set)", range: [0, 1] } }, PLOT_CONFIG);
  }

  function drawImportance() {
    const fi = [...m.feature_importance].reverse();
    Plotly.react("fi", [{ x: fi.map((f) => f.importance), y: fi.map((f) => f.feature), type: "bar",
      orientation: "h", marker: { color: "#34c38f" } }],
      { ...PLOT_LAYOUT, margin: { t: 10, r: 10, b: 40, l: 110 } }, PLOT_CONFIG);
  }

  function redraw() { drawTable(); drawRoc(); drawConfusion(); }
  splitSel.addEventListener("change", redraw);
  redraw(); drawSensitivity(); drawImportance();
});
