/**
 * Machina Charts (Basouny)
 *
 * Plotly chart renderers for:
 *   - drawRoc(data)                        -> #roc
 *   - drawTrajectory(data, onCycleSelect)  -> #trajectory
 *   - drawSensitivity(data)                -> #sensitivity
 *   - drawImportance(data)                 -> #importance
 *
 * Pure drawing functions only — NEVER fetches from the API.
 */
(function (global) {
  "use strict";

  const PALETTE = {
    plumVoid: "#150016",
    indigoDeep: "#29104A",
    plumRoyal: "#522C5D",
    roseUmber: "#845162",
    blushDust: "#E3B6B1",
    peachCream: "#FFE3D8",
    risk: "#C43D35",
    normal: "#2F7D5C",
    amber: "#D96B27",
    teal: "#1D7A8A",
    grid: "#EFE2E8",
  };

  const MODEL_STYLES = {
    random_forest: { color: PALETTE.plumRoyal, dash: "solid", width: 3 },
    gradient_boosting: { color: PALETTE.amber, dash: "dash", width: 2.5 },
    logistic_regression: { color: PALETTE.teal, dash: "dot", width: 2.5 },
  };

  const BASE_LAYOUT = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "#FDF7F8",
    font: {
      family: '"IBM Plex Sans", -apple-system, BlinkMacSystemFont, sans-serif',
      size: 12,
      color: PALETTE.plumVoid,
    },
    hoverlabel: {
      bgcolor: PALETTE.plumVoid,
      bordercolor: PALETTE.roseUmber,
      font: {
        family: '"JetBrains Mono", monospace',
        size: 11,
        color: PALETTE.peachCream,
      },
    },
  };

  const PLOTLY_CONFIG = {
    responsive: true,
    displayModeBar: false,
  };

  function getContainer(id) {
    const el = document.getElementById(id);
    return el && typeof global.Plotly !== "undefined" ? el : null;
  }

  /**
   * Draw ROC curves for all models + diagonal random-chance baseline in #roc.
   * Supports `data.zoom` (true = zoom top-left [0..0.25] x [0.65..1.01] to
   * separate closely grouped high-AUC models).
   */
  function drawRoc(data) {
    const el = getContainer("roc");
    if (!el || !data || !Array.isArray(data.curves)) return;

    const zoomed = Boolean(data.zoom);
    const fallbackStyles = [
      { color: PALETTE.plumRoyal, dash: "solid", width: 3 },
      { color: PALETTE.amber, dash: "dash", width: 2.5 },
      { color: PALETTE.teal, dash: "dot", width: 2.5 },
    ];

    const traces = data.curves.map((curve, idx) => {
      const style = MODEL_STYLES[curve.name] || fallbackStyles[idx % fallbackStyles.length];
      const aucText = typeof curve.auc === "number" ? curve.auc.toFixed(4) : "—";
      return {
        type: "scatter",
        mode: "lines",
        name: `${curve.display_name || curve.name} (AUC ${aucText})`,
        x: curve.fpr || [],
        y: curve.tpr || [],
        line: style,
        hovertemplate:
          `<b>${curve.display_name || curve.name}</b><br>` +
          "False Alarm Rate (FPR): %{x:.1%}<br>" +
          "Failures Caught (Recall): %{y:.1%}<extra></extra>",
      };
    });

    if (!zoomed) {
      traces.push({
        type: "scatter",
        mode: "lines",
        name: "Random Guessing (AUC 0.50)",
        x: [0, 1],
        y: [0, 1],
        line: { color: "#B8A4AE", width: 1.5, dash: "dash" },
        hoverinfo: "skip",
      });
    }

    const annotations = [
      {
        x: 0.004,
        y: 0.995,
        xref: "x",
        yref: "y",
        text: "★ Ideal (100% caught, 0% false alarms)",
        showarrow: true,
        arrowhead: 2,
        ax: 38,
        ay: 24,
        font: { size: 10.5, color: PALETTE.normal, family: '"JetBrains Mono", monospace' },
        bgcolor: "rgba(231, 244, 238, 0.92)",
        bordercolor: "#A8D5C2",
        borderwidth: 1,
        borderpad: 3,
      },
    ];

    const layout = {
      ...BASE_LAYOUT,
      margin: { t: 16, r: 18, b: 50, l: 58 },
      xaxis: {
        title: zoomed ? "False Alarm Rate (FPR — zoomed 0% to 25%)" : "False Alarm Rate (FPR)",
        range: zoomed ? [-0.005, 0.25] : [-0.01, 1.02],
        tickformat: ".0%",
        gridcolor: PALETTE.grid,
        zerolinecolor: PALETTE.grid,
      },
      yaxis: {
        title: zoomed ? "Failures Caught (Recall — 65% to 100%)" : "Failures Caught (Recall / TPR)",
        range: zoomed ? [0.65, 1.015] : [-0.01, 1.02],
        tickformat: ".0%",
        gridcolor: PALETTE.grid,
        zerolinecolor: PALETTE.grid,
      },
      annotations,
      legend: {
        x: 0.98,
        y: 0.04,
        xanchor: "right",
        yanchor: "bottom",
        bgcolor: "rgba(255, 255, 255, 0.94)",
        bordercolor: "#E5D4DC",
        borderwidth: 1,
        font: { size: 11 },
      },
    };

    global.Plotly.react(el, traces, layout, PLOTLY_CONFIG);
  }

  /**
   * Draw risk probability trajectory across one engine's cycles in #trajectory,
   * with the shaded True Danger Zone (RUL <= threshold), 50% Alert Cutoff,
   * selected-cycle marker, and optional click-to-scrub handler.
   */
  function drawTrajectory(data, onCycleSelect) {
    const el = getContainer("trajectory");
    if (!el || !data || !Array.isArray(data.cycles) || !data.cycles.length) return;

    const cycles = data.cycles;
    const probs = data.probabilities || [];
    const ruls = data.true_rul || [];
    const cutoff = typeof data.decision_threshold === "number" ? data.decision_threshold : 0.5;
    const rulThr = typeof data.rul_threshold === "number" ? data.rul_threshold : 30;
    const maxCycle = cycles[cycles.length - 1];
    const currentCycle = data.current_cycle || maxCycle;

    const dangerStart =
      data.danger_start_cycle !== undefined
        ? data.danger_start_cycle
        : cycles.find((_, i) => ruls[i] !== undefined && ruls[i] <= rulThr) ?? null;

    const customdata = cycles.map((_c, i) => {
      const p = probs[i] ?? 0;
      const r = ruls[i];
      const predTxt = p >= cutoff ? "Alert (Risk)" : "Normal";
      const truthTxt = r === undefined ? "—" : r <= rulThr ? "True Danger Zone" : "True Normal";
      return [r !== undefined ? r : "—", predTxt, truthTxt];
    });

    const traces = [
      {
        type: "scatter",
        mode: "lines",
        name: "Model Risk Probability",
        x: cycles,
        y: probs,
        customdata,
        fill: "tozeroy",
        fillcolor: "rgba(82, 44, 93, 0.11)",
        line: { color: PALETTE.plumRoyal, width: 2.5 },
        hovertemplate:
          "<b>Cycle %{x}</b><br>" +
          "Predicted Risk: %{y:.1%} (%{customdata[1]})<br>" +
          "True RUL: %{customdata[0]} cyc (%{customdata[2]})<extra></extra>",
      },
    ];

    const currentIdx = cycles.indexOf(currentCycle);
    if (currentIdx !== -1) {
      const currProb = probs[currentIdx];
      traces.push({
        type: "scatter",
        mode: "markers",
        name: `Selected Cycle (#${currentCycle})`,
        x: [currentCycle],
        y: [currProb],
        marker: {
          size: 12,
          color: currProb >= cutoff ? PALETTE.risk : PALETTE.normal,
          line: { color: "#FFFFFF", width: 2.5 },
        },
        hovertemplate: `<b>Selected Cycle %{x}</b><br>Predicted Risk: %{y:.1%}<extra></extra>`,
      });
    }

    const shapes = [
      // Horizontal 50% decision cutoff
      {
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        yref: "y",
        y0: cutoff,
        y1: cutoff,
        line: { color: PALETTE.risk, width: 1.6, dash: "dash" },
      },
      // Vertical selected cycle guide
      {
        type: "line",
        xref: "x",
        x0: currentCycle,
        x1: currentCycle,
        yref: "paper",
        y0: 0,
        y1: 1,
        line: { color: PALETTE.indigoDeep, width: 1.4, dash: "dot" },
      },
    ];

    const annotations = [
      {
        xref: "paper",
        x: 0.01,
        yref: "y",
        y: cutoff,
        text: `Alert Cutoff (${(cutoff * 100).toFixed(0)}%)`,
        showarrow: false,
        xanchor: "left",
        yanchor: "bottom",
        font: { size: 10.5, color: PALETTE.risk, family: '"JetBrains Mono", monospace' },
        bgcolor: "rgba(253, 247, 248, 0.85)",
      },
    ];

    if (dangerStart !== null) {
      // Shaded ground-truth maintenance window (RUL <= 30)
      shapes.unshift({
        type: "rect",
        xref: "x",
        x0: dangerStart,
        x1: maxCycle,
        yref: "paper",
        y0: 0,
        y1: 1,
        fillcolor: "rgba(196, 61, 53, 0.13)",
        line: { color: "rgba(196, 61, 53, 0.45)", width: 1 },
        layer: "below",
      });
      annotations.push({
        xref: "x",
        x: dangerStart,
        yref: "paper",
        y: 0.99,
        text: `True Danger Zone starts (Cycle ${dangerStart}, RUL ≤ ${rulThr})`,
        showarrow: false,
        xanchor: dangerStart > maxCycle * 0.62 ? "right" : "left",
        yanchor: "top",
        font: { size: 10.5, color: PALETTE.risk, family: '"JetBrains Mono", monospace' },
        bgcolor: "rgba(252, 230, 227, 0.9)",
        borderpad: 3,
      });
    } else if (ruls.length) {
      const minRul = Math.min(...ruls);
      annotations.push({
        xref: "paper",
        x: 0.99,
        yref: "paper",
        y: 0.97,
        text: `Healthy engine · never reaches RUL ≤ ${rulThr} (min true RUL = ${minRul} cyc)`,
        showarrow: false,
        xanchor: "right",
        yanchor: "top",
        font: { size: 10.5, color: PALETTE.normal, family: '"JetBrains Mono", monospace' },
        bgcolor: "rgba(231, 244, 238, 0.92)",
        borderpad: 4,
      });
    }

    const layout = {
      ...BASE_LAYOUT,
      hovermode: "x unified",
      margin: { t: 22, r: 20, b: 48, l: 58 },
      xaxis: {
        title: "Engine Age (Operating Cycle)",
        range: [cycles[0], maxCycle],
        gridcolor: PALETTE.grid,
        zerolinecolor: PALETTE.grid,
      },
      yaxis: {
        title: "Predicted Failure Risk",
        range: [-0.04, 1.06],
        tickformat: ".0%",
        gridcolor: PALETTE.grid,
        zerolinecolor: PALETTE.grid,
      },
      shapes,
      annotations,
      legend: { orientation: "h", y: 1.13, x: 0, font: { size: 11 } },
    };

    global.Plotly.react(el, traces, layout, PLOTLY_CONFIG);

    if (typeof onCycleSelect === "function") {
      el.removeAllListeners && el.removeAllListeners("plotly_click");
      el.on("plotly_click", (ev) => {
        if (ev && ev.points && ev.points.length) {
          onCycleSelect(Number(ev.points[0].x));
        }
      });
    }
  }

  /**
   * Draw grouped bars for label-rule threshold sensitivity (RUL <= 20 / 30 / 50)
   * in #sensitivity with high-contrast metric colors and direct percentage labels.
   */
  function drawSensitivity(data) {
    const el = getContainer("sensitivity");
    if (!el || !data || !Array.isArray(data.thresholds)) return;

    const activeThr = data.active_threshold !== undefined ? String(data.active_threshold) : "30";
    const labels = data.thresholds.map((t) =>
      String(t) === activeThr ? `<b>RUL ≤ ${t} ★ Active</b>` : `RUL ≤ ${t}`
    );

    const series = [
      { name: "AUC", values: data.auc || [], color: PALETTE.indigoDeep },
      { name: "Recall", values: data.recall || [], color: PALETTE.normal },
      { name: "Precision", values: data.precision || [], color: PALETTE.amber },
      { name: "F1", values: data.f1 || [], color: PALETTE.roseUmber },
    ];

    const traces = series.map((item) => ({
      type: "bar",
      name: item.name,
      x: labels,
      y: item.values,
      text: item.values.map((v) => (typeof v === "number" ? `${(v * 100).toFixed(0)}%` : "")),
      textposition: "outside",
      textfont: { family: '"JetBrains Mono", monospace', size: 10, color: PALETTE.plumVoid },
      cliponaxis: false,
      marker: { color: item.color, line: { color: "rgba(21,0,22,0.12)", width: 1 } },
      hovertemplate: `%{x} · ${item.name}: %{y:.1%}<extra></extra>`,
    }));

    const layout = {
      ...BASE_LAYOUT,
      barmode: "group",
      bargap: 0.24,
      bargroupgap: 0.08,
      margin: { t: 28, r: 16, b: 48, l: 54 },
      xaxis: { title: "Maintenance Warning Window", gridcolor: PALETTE.grid },
      yaxis: {
        title: "Score (%)",
        range: [0, 1.14],
        tickformat: ".0%",
        gridcolor: PALETTE.grid,
        zerolinecolor: PALETTE.grid,
      },
      legend: { orientation: "h", y: 1.14, x: 0.5, xanchor: "center", font: { size: 11 } },
    };

    global.Plotly.react(el, traces, layout, PLOTLY_CONFIG);
  }

  function formatFeatureLabel(item) {
    const raw = item.feature || "";
    const isMean = raw.endsWith("_mean");
    const isStd = raw.endsWith("_std");
    const code = raw.replace(/_(mean|std)$/, "");
    const suffix = isMean ? "avg" : isStd ? "std" : "raw";

    let desc = (item.description || "")
      .replace(/\s*\(rolling (mean|std)\)\s*$/i, "")
      .replace(/^Total temperature at /i, "Temp: ")
      .replace(/^Total pressure at /i, "Pressure: ")
      .replace(/^Static pressure at /i, "Static pressure: ")
      .replace(/^Ratio of fuel flow to static pressure at HPC outlet$/i, "Fuel-to-pressure ratio (HPC)")
      .trim();

    if (!desc || desc === "Unknown feature") {
      return `${code} (${suffix})`;
    }
    return `${desc} [${code} ${suffix}]`;
  }

  /**
   * Draw horizontal bar chart for top predictive features in #importance,
   * using human-readable sensor names, direct % labels, and color-coding
   * 10-cycle rolling trends vs. raw single-cycle readings.
   */
  function drawImportance(data) {
    const el = getContainer("importance");
    if (!el || !data || !Array.isArray(data.features)) return;

    const sorted = [...data.features]
      .slice(0, 15)
      .sort((a, b) => a.importance - b.importance);

    const maxVal = sorted.length ? Math.max(...sorted.map((item) => item.importance)) : 0.15;

    const rollingItems = sorted.filter((item) => /_(mean|std)$/.test(item.feature || ""));
    const rawItems = sorted.filter((item) => !/_(mean|std)$/.test(item.feature || ""));

    const makeTrace = (items, name, color) => ({
      type: "bar",
      orientation: "h",
      name,
      y: items.map(formatFeatureLabel),
      x: items.map((item) => item.importance),
      text: items.map((item) => `${(item.importance * 100).toFixed(1)}%`),
      textposition: "outside",
      textfont: { family: '"JetBrains Mono", monospace', size: 10.5, color: PALETTE.plumVoid },
      cliponaxis: false,
      customdata: items.map((item) => [item.feature, item.description || item.feature]),
      marker: { color, line: { color: "rgba(21,0,22,0.12)", width: 1 } },
      hovertemplate:
        "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Importance Share: %{x:.2%}<extra></extra>",
    });

    const traces = [];
    if (rollingItems.length) traces.push(makeTrace(rollingItems, "10-Cycle Rolling Trend", PALETTE.plumRoyal));
    if (rawItems.length) traces.push(makeTrace(rawItems, "Raw Single-Cycle Sensor", PALETTE.amber));

    const layout = {
      ...BASE_LAYOUT,
      barmode: "overlay",
      margin: { t: 28, r: 54, b: 46, l: 245 },
      xaxis: {
        title: "Share of Model Decision Importance (%)",
        range: [0, maxVal * 1.16],
        tickformat: ".0%",
        gridcolor: PALETTE.grid,
        zerolinecolor: PALETTE.grid,
      },
      yaxis: {
        automargin: true,
        categoryorder: "array",
        categoryarray: sorted.map(formatFeatureLabel),
        tickfont: { family: '"IBM Plex Sans", sans-serif', size: 11.5 },
      },
      legend: { orientation: "h", y: 1.09, x: 0, font: { size: 11 } },
    };

    global.Plotly.react(el, traces, layout, PLOTLY_CONFIG);
  }

  global.drawRoc = drawRoc;
  global.drawTrajectory = drawTrajectory;
  global.drawSensitivity = drawSensitivity;
  global.drawImportance = drawImportance;

  global.MachinaCharts = Object.freeze({
    drawRoc,
    drawTrajectory,
    drawSensitivity,
    drawImportance,
  });
})(window);
