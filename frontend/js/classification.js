document.addEventListener("DOMContentLoaded", async () => {
  const modelSel = document.getElementById("model");
  const engineSel = document.getElementById("engine");
  const slider = document.getElementById("cycle");
  const cycleLabel = document.getElementById("cycle-label");
  let engines = [];
  let traj = null;

  try {
    const models = await API.models();
    modelSel.innerHTML = models.classification
      .filter((n) => models.trained[n])
      .map((n) => `<option value="${n}" ${n === models.default ? "selected" : ""}>${models.labels[n]}</option>`).join("");
    if (!modelSel.options.length) throw new Error("Models are not trained yet. Run: python -m src.classification.train");

    engines = (await API.engines()).engines;
    engineSel.innerHTML = engines.map((e) => `<option value="${e.engine_id}">Engine ${e.engine_id} (${e.n_cycles} cycles)</option>`).join("");
    await loadEngine();
  } catch (e) { showError(e.message); return; }

  async function loadEngine() {
    const id = Number(engineSel.value);
    const eng = engines.find((e) => e.engine_id === id);
    slider.max = eng.n_cycles;
    slider.value = eng.n_cycles;
    traj = await API.trajectory(id, modelSel.value);
    await refresh();
  }

  async function refresh() {
    const id = Number(engineSel.value);
    const cycle = Number(slider.value);
    cycleLabel.textContent = cycle;
    try {
      const r = await API.predict({ model: modelSel.value, engine_id: id, up_to_cycle: cycle });
      const risky = r.risk_label === "Approaching Maintenance";
      const verdict = document.getElementById("verdict");
      verdict.textContent = r.risk_label;
      verdict.className = "verdict " + (risky ? "bad" : "good");
      const fill = document.getElementById("bar-fill");
      fill.style.width = `${(r.probability * 100).toFixed(0)}%`;
      fill.className = risky ? "bad" : "good";
      document.getElementById("prob").textContent = `P(approaching maintenance) = ${fmt(r.probability)}`;
      document.getElementById("truth").textContent = `True RUL: ${r.true_rul} cycles → ${r.true_label}`;
      drawTrajectory(cycle);
    } catch (e) { showError(e.message); }
  }

  function drawTrajectory(cycle) {
    const first = traj.rul.findIndex((r) => r <= traj.rul_threshold);
    const shapes = [
      { type: "line", x0: 0, x1: 1, xref: "paper", y0: 0.5, y1: 0.5, line: { color: "#59627a", dash: "dot" } },
      { type: "line", x0: cycle, x1: cycle, y0: 0, y1: 1, line: { color: "#ffffff", width: 1 } },
    ];
    if (first >= 0) {
      shapes.push({ type: "rect", x0: traj.cycles[first], x1: traj.cycles[traj.cycles.length - 1],
                    y0: 0, y1: 1, fillcolor: "rgba(239,83,80,0.12)", line: { width: 0 } });
    }
    Plotly.react("traj", [{
      x: traj.cycles, y: traj.probability, mode: "lines", name: "P(approaching maintenance)",
      line: { color: MODEL_COLORS[traj.model] || "#4f8cff", width: 2.5 },
    }], { ...PLOT_LAYOUT, shapes, yaxis: { ...PLOT_LAYOUT.yaxis, range: [0, 1], title: "risk" },
          xaxis: { ...PLOT_LAYOUT.xaxis, title: "cycle" }, showlegend: false }, PLOT_CONFIG);
  }

  modelSel.addEventListener("change", loadEngine);
  engineSel.addEventListener("change", loadEngine);
  slider.addEventListener("input", refresh);
});
