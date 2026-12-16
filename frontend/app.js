/**
 * Machina Application Logic (Abdelrahman)
 *
 * Drives all three views (dashboard, predict, compare) using:
 *   - window.MachinaAPI    (frontend/api.js)
 *   - window.MachinaCharts (frontend/charts.js)
 */
(function (global) {
  "use strict";

  const API = global.MachinaAPI;
  const Charts = global.MachinaCharts;

  const MODEL_ROLE_LABELS = {
    logistic_regression: "LINEAR BASELINE",
    random_forest: "DEFAULT DEMO · FEATURE IMP",
    gradient_boosting: "BOOSTED TREES",
  };

  // ------------------------------------------------------------------ helpers
  const $ = (id) => document.getElementById(id);

  const fmtMetric = (val, digits = 3) =>
    typeof val === "number" && Number.isFinite(val) ? val.toFixed(digits) : "—";

  const fmtInt = (val) =>
    typeof val === "number" && Number.isFinite(val) ? val.toLocaleString("en-US") : "—";

  const fmtPct = (val, digits = 1) =>
    typeof val === "number" && Number.isFinite(val) ? `${(val * 100).toFixed(digits)}%` : "—";

  const escapeHtml = (text) =>
    String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function showAlert(status, message, isRisk = false) {
    const banner = $("system-alert");
    if (!banner) return;
    banner.hidden = false;
    banner.classList.toggle("alert-banner--risk", isRisk);
    banner.classList.toggle("alert-banner--caution", !isRisk);

    const labels = {
      400: "INVALID REQUEST",
      404: "MODELS NOT TRAINED",
      503: "DATASET MISSING",
      500: "SERVER ERROR",
      0: "BACKEND OFFLINE",
    };
    const prefix = status ? `${status} · ` : "";
    if ($("system-alert-title")) {
      $("system-alert-title").textContent = `${prefix}${labels[status] || "SYSTEM NOTICE"}`;
    }
    if ($("system-alert-message")) {
      $("system-alert-message").textContent = message;
    }
  }

  function hideAlert() {
    const banner = $("system-alert");
    if (banner) banner.hidden = true;
  }

  async function checkApiHealth() {
    const badge = $("api-health-badge");
    const text = $("api-health-text");
    if (!badge || !text) return;

    try {
      const res = await API.getHealth();
      if (res && res.status === "healthy") {
        badge.className = "status-badge status-badge--healthy";
        const port = global.location.port ? `:${global.location.port}` : "ONLINE";
        text.textContent = `API HEALTHY · ${port}`;
      }
    } catch (_err) {
      badge.className = "status-badge status-badge--caution";
      text.textContent = "API OFFLINE";
    }
  }

  function bindSplitTabs(containerId, onSelect) {
    const container = $(containerId);
    if (!container) return;
    container.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".segmented-btn");
      if (!btn) return;
      container.querySelectorAll(".segmented-btn").forEach((el) => {
        const active = el === btn;
        el.classList.toggle("is-active", active);
        el.setAttribute("aria-selected", active ? "true" : "false");
      });
      onSelect(btn.dataset.split || "validation");
    });
  }

  function orderedModelEntries(metrics) {
    const models = (metrics && metrics.models) || {};
    const bestName = metrics && metrics.best_model && metrics.best_model.name;
    return Object.entries(models).sort(([nameA, a], [nameB, b]) => {
      if (nameA === bestName) return -1;
      if (nameB === bestName) return 1;
      return ((b.validation && b.validation.auc) || 0) - ((a.validation && a.validation.auc) || 0);
    });
  }

  // ---------------------------------------------------------------- dashboard
  async function initDashboard() {
    let metricsData = null;
    let activeSplit = "validation";

    function renderTable(split) {
      const tbody = $("dashboard-metrics-tbody");
      if (!tbody || !metricsData) return;
      const bestName = metricsData.best_model && metricsData.best_model.name;

      tbody.innerHTML = orderedModelEntries(metricsData)
        .map(([name, info]) => {
          const m = info[split] || {};
          const isBest = name === bestName;
          const badgeClass = isBest ? "status-badge--winner" : "status-badge--neutral";
          const roleText = isBest ? "BEST VAL AUC" : MODEL_ROLE_LABELS[name] || "CLASSIFIER";

          return `
            <tr class="${isBest ? "table-row--highlight" : ""}" data-model="${escapeHtml(name)}">
              <td class="cell-model">${escapeHtml(info.display_name || name)}</td>
              <td class="cell-metric ${isBest ? "cell-metric--accent" : ""}">${fmtMetric(m.auc)}</td>
              <td class="cell-metric">${fmtMetric(m.accuracy)}</td>
              <td class="cell-metric">${fmtMetric(m.precision)}</td>
              <td class="cell-metric">${fmtMetric(m.recall)}</td>
              <td class="cell-metric">${fmtMetric(m.f1)}</td>
              <td>
                <span class="status-badge ${badgeClass}">
                  <span class="status-dot" aria-hidden="true"></span>
                  <span>${escapeHtml(roleText)}</span>
                </span>
              </td>
            </tr>`;
        })
        .join("");
    }

    async function load() {
      hideAlert();
      try {
        const [overview, metrics] = await Promise.all([API.getOverview(), API.getMetrics()]);
        metricsData = metrics;

        if ($("dashboard-data-badge")) {
          $("dashboard-data-badge").className = "status-badge status-badge--winner";
        }
        if ($("dashboard-data-badge-text")) {
          $("dashboard-data-badge-text").textContent = "LIVE METRICS · METRICS.JSON";
        }

        const threshold = overview.label_rule && overview.label_rule.threshold;
        if ($("dashboard-subtitle") && threshold !== undefined) {
          $("dashboard-subtitle").textContent =
            `Binary turbofan risk classification (Normal vs. Approaching Maintenance) · Positive class: RUL ≤ ${threshold} cycles`;
        }

        const best = overview.best_model || {};
        if ($("kpi-best-model-value")) $("kpi-best-model-value").textContent = fmtMetric(best.validation_auc);
        if ($("kpi-best-model-meta")) {
          $("kpi-best-model-meta").textContent = `${best.display_name || best.name || "—"} · Selected on Val`;
        }
        if ($("kpi-rul-threshold-value")) $("kpi-rul-threshold-value").textContent = `RUL ≤ ${threshold ?? "—"}`;
        if ($("kpi-rul-threshold-meta")) {
          $("kpi-rul-threshold-meta").textContent = `Positive label · Rolling window = ${overview.window ?? "—"}`;
        }

        const eng = overview.engines || {};
        const totalTrain = (eng.train || 0) + (eng.validation || 0);
        if ($("kpi-dataset-scope-value")) $("kpi-dataset-scope-value").textContent = `${totalTrain} / ${eng.test ?? "—"}`;
        if ($("kpi-dataset-scope-meta")) {
          $("kpi-dataset-scope-meta").textContent =
            `${overview.dataset || "FD001"} Train (${eng.train ?? 0}+${eng.validation ?? 0} val) / Test engines`;
        }
        if ($("kpi-models-ready-value")) {
          $("kpi-models-ready-value").textContent = `${overview.models_trained ?? 0} / ${overview.models_total ?? 0}`;
        }

        renderTable(activeSplit);
      } catch (err) {
        showAlert(err.status, err.message, err.status >= 500);
      }
    }

    bindSplitTabs("dashboard-split-tabs", (split) => {
      activeSplit = split;
      renderTable(split);
    });
    if ($("system-alert-retry")) $("system-alert-retry").addEventListener("click", load);
    await load();
  }

  // ------------------------------------------------------------------ predict
  async function initPredict() {
    let enginesList = [];
    let currentTrajectory = null;
    let decisionThreshold = 0.5;

    const form = $("predict-form");
    const modelSelect = $("model-select");
    const engineSelect = $("engine-select");
    const cycleSlider = $("cycle-slider");
    const cycleReadout = $("cycle-readout");

    const selectedEngine = () =>
      enginesList.find((e) => e.engine_id === Number(engineSelect && engineSelect.value)) || null;

    function syncSlider(totalCycles, value) {
      if (!cycleSlider) return;
      const maxVal = Math.max(1, Number(totalCycles) || 1);
      const val = Math.min(Math.max(1, Number(value) || maxVal), maxVal);
      cycleSlider.min = "1";
      cycleSlider.max = String(maxVal);
      cycleSlider.value = String(val);

      if (cycleReadout) cycleReadout.textContent = `Cycle ${val} / ${maxVal}`;
      if ($("cycle-tick-min")) $("cycle-tick-min").textContent = "Cycle 1";
      if ($("cycle-tick-q1")) $("cycle-tick-q1").textContent = String(Math.round(maxVal * 0.33));
      if ($("cycle-tick-q2")) $("cycle-tick-q2").textContent = String(Math.round(maxVal * 0.66));
      if ($("cycle-tick-max")) $("cycle-tick-max").textContent = String(maxVal);
    }

    function renderVerdict(result) {
      const prob = Number(result.probability);
      const conf = Number(result.confidence);
      const isRisk = result.risk_label === "Approaching Maintenance";

      if ($("verdict-context")) {
        $("verdict-context").textContent = `RISK VERDICT · ENGINE #${result.engine_id} AT CYCLE ${result.cycle}`;
      }
      if ($("verdict-headline")) {
        $("verdict-headline").textContent = isRisk
          ? "Maintenance Intervention Recommended"
          : "Engine Operating Within Normal Margin";
      }
      if ($("verdict-badge")) {
        $("verdict-badge").className = `status-badge ${isRisk ? "status-badge--risk" : "status-badge--normal"}`;
      }
      if ($("verdict-badge-text")) {
        $("verdict-badge-text").textContent = isRisk ? "APPROACHING MAINTENANCE" : "NORMAL";
      }

      const probEl = $("verdict-probability");
      if (probEl) {
        probEl.textContent = fmtPct(prob);
        probEl.className = `kpi-hero ${isRisk ? "kpi-hero--risk" : "kpi-hero--normal"}`;
      }
      if ($("verdict-cutoff-note")) {
        $("verdict-cutoff-note").textContent =
          `Alert cutoff: ${fmtPct(decisionThreshold)} · P(Normal): ${fmtPct(1 - prob)}`;
      }

      const fill = $("risk-bar-fill");
      if (fill) {
        fill.style.width = `${Math.min(100, Math.max(0, prob * 100)).toFixed(1)}%`;
        fill.className = `risk-bar__fill ${isRisk ? "risk-bar__fill--risk" : "risk-bar__fill--normal"}`;
      }
      const progressBar = document.querySelector("#verdict-card .risk-bar");
      if (progressBar) progressBar.setAttribute("aria-valuenow", String(Math.round(prob * 100)));

      if ($("verdict-confidence")) $("verdict-confidence").textContent = fmtPct(conf);
      if ($("verdict-cycles-used")) {
        $("verdict-cycles-used").textContent = `${result.cycles_used} ${result.cycles_used === 1 ? "cycle" : "cycles"}`;
      }
      if ($("verdict-model-used")) $("verdict-model-used").textContent = result.model;

      const isMatch = result.risk_label === result.true_label;
      if ($("ground-truth-summary")) {
        $("ground-truth-summary").textContent =
          `GROUND TRUTH · True RUL: ${result.true_rul} cyc · True Label: ${result.true_label}`;
      }
      if ($("ground-truth-badge")) {
        $("ground-truth-badge").className = `status-badge ${isMatch ? "status-badge--normal" : "status-badge--caution"}`;
      }
      if ($("ground-truth-badge-text")) {
        $("ground-truth-badge-text").textContent = isMatch ? "MATCH ✓" : "MISMATCH";
      }
    }

    function updateTrajectoryHeader(traj) {
      if ($("trajectory-title")) {
        $("trajectory-title").textContent = `Engine #${traj.engine_id} — Risk Trajectory Over Life`;
      }

      const summaryEl = $("trajectory-summary");
      if (summaryEl) {
        if (traj.danger_start_cycle !== null) {
          const alertText =
            traj.first_alert_cycle !== null
              ? `First model alert at Cycle ${traj.first_alert_cycle}`
              : "Model never triggered an alert";
          summaryEl.textContent =
            `True danger zone (RUL ≤ ${traj.rul_threshold}) begins at Cycle ${traj.danger_start_cycle} · ${alertText} · Final true RUL: ${traj.final_rul} cyc`;
        } else {
          const alertText =
            traj.first_alert_cycle !== null
              ? `False alarm first raised at Cycle ${traj.first_alert_cycle}`
              : "Zero false alarms across all cycles";
          summaryEl.textContent =
            `Healthy engine throughout recorded life (Final true RUL: ${traj.final_rul} cyc) · ${alertText}`;
        }
      }

      const badge = $("trajectory-agreement-badge");
      const badgeText = $("trajectory-agreement-text");
      if (badge && badgeText && typeof traj.cycle_agreement === "number") {
        const pct = fmtPct(traj.cycle_agreement);
        badge.className = `status-badge ${traj.cycle_agreement >= 0.9 ? "status-badge--normal" : "status-badge--caution"}`;
        badgeText.textContent = `${pct} CYCLE AGREEMENT`;
      }
    }

    // Instant UI update at any cycle using the already-fetched causal trajectory.
    function inspectCycleFromTrajectory(cycle) {
      if (!currentTrajectory || !Array.isArray(currentTrajectory.points)) return;
      const target = Number(cycle);
      const pt = currentTrajectory.points.find((p) => p.cycle === target);
      if (!pt) return;

      syncSlider(currentTrajectory.total_cycles, target);
      const isRisk = pt.probability >= decisionThreshold;
      renderVerdict({
        model: currentTrajectory.model,
        engine_id: currentTrajectory.engine_id,
        cycle: pt.cycle,
        cycles_used: pt.cycle,
        probability: pt.probability,
        confidence: isRisk ? pt.probability : 1 - pt.probability,
        risk_label: isRisk ? "Approaching Maintenance" : "Normal",
        true_rul: pt.true_rul,
        true_label: pt.true_label,
      });
      Charts.drawTrajectory(
        { ...currentTrajectory, current_cycle: target },
        inspectCycleFromTrajectory
      );
    }

    async function loadEngineAndPredict() {
      hideAlert();
      const model = modelSelect ? modelSelect.value : "random_forest";
      const meta = selectedEngine();
      if (!meta) return;

      const cycle = Number(cycleSlider ? cycleSlider.value : meta.total_cycles);
      try {
        const [traj, pred] = await Promise.all([
          API.getEngineTrajectory(meta.engine_id, model),
          API.predictRisk({ model, engine_id: meta.engine_id, up_to_cycle: cycle }),
        ]);
        currentTrajectory = traj;
        if (typeof traj.decision_threshold === "number") {
          decisionThreshold = traj.decision_threshold;
        }
        updateTrajectoryHeader(traj);
        renderVerdict(pred);
        Charts.drawTrajectory(
          { ...traj, current_cycle: cycle },
          inspectCycleFromTrajectory
        );
      } catch (err) {
        showAlert(err.status, err.message, err.status >= 400);
      }
    }

    if (modelSelect) modelSelect.addEventListener("change", loadEngineAndPredict);

    if (engineSelect) {
      engineSelect.addEventListener("change", () => {
        const meta = selectedEngine();
        if (meta) {
          syncSlider(meta.total_cycles, meta.total_cycles);
          loadEngineAndPredict();
        }
      });
    }

    if (cycleSlider) {
      cycleSlider.addEventListener("input", () => inspectCycleFromTrajectory(cycleSlider.value));
    }

    if ($("reset-cycle-btn")) {
      $("reset-cycle-btn").addEventListener("click", () => {
        const meta = selectedEngine();
        if (meta) inspectCycleFromTrajectory(meta.total_cycles);
      });
    }

    if (form) {
      form.addEventListener("submit", (ev) => {
        ev.preventDefault();
        loadEngineAndPredict();
      });
    }

    if ($("system-alert-retry")) $("system-alert-retry").addEventListener("click", hideAlert);

    try {
      const [modelsRes, enginesRes] = await Promise.all([API.getModels(), API.getEngines()]);

      if (modelSelect && Array.isArray(modelsRes.models)) {
        modelSelect.innerHTML = modelsRes.models
          .map((m) => {
            const suffix = m.name === modelsRes.default ? " (default)" : "";
            const selected = m.name === modelsRes.default ? " selected" : "";
            return `<option value="${escapeHtml(m.name)}"${selected}>${escapeHtml(m.display_name || m.name)}${suffix}</option>`;
          })
          .join("");
      }

      enginesList = Array.isArray(enginesRes.engines) ? enginesRes.engines : [];
      if (engineSelect && enginesList.length) {
        const defaultEngine =
          enginesList.find((e) => e.engine_id === 31) ||
          enginesList.find((e) => e.final_label === "Approaching Maintenance") ||
          enginesList[0];

        engineSelect.innerHTML = enginesList
          .map((e) => {
            const tag = e.final_label === "Approaching Maintenance" ? "Risk" : "Healthy";
            const selected = e.engine_id === defaultEngine.engine_id ? " selected" : "";
            return `<option value="${e.engine_id}"${selected}>Engine #${e.engine_id} · ${e.total_cycles} cyc · Final RUL ${e.final_rul} (${tag})</option>`;
          })
          .join("");

        syncSlider(defaultEngine.total_cycles, defaultEngine.total_cycles);
      }

      await loadEngineAndPredict();
    } catch (err) {
      showAlert(err.status, err.message, err.status >= 400);
    }
  }

  // ------------------------------------------------------------------ compare
  async function initCompare() {
    let metricsData = null;
    let activeSplit = "validation";
    let rocZoomed = true;

    function renderTable(split) {
      const tbody = $("compare-metrics-tbody");
      if (!tbody || !metricsData) return;
      const bestName = metricsData.best_model && metricsData.best_model.name;

      tbody.innerHTML = orderedModelEntries(metricsData)
        .map(([name, info]) => {
          const m = info[split] || {};
          const cm = m.confusion || {};
          const isBest = name === bestName;

          return `
            <tr class="${isBest ? "table-row--highlight" : ""}" data-model="${escapeHtml(name)}">
              <td class="cell-model">${escapeHtml(info.display_name || name)}</td>
              <td class="cell-metric ${isBest ? "cell-metric--accent" : ""}">${fmtMetric(m.auc)}</td>
              <td class="cell-metric">${fmtMetric(m.accuracy)}</td>
              <td class="cell-metric">${fmtMetric(m.precision)}</td>
              <td class="cell-metric">${fmtMetric(m.recall)}</td>
              <td class="cell-metric">${fmtMetric(m.f1)}</td>
              <td class="cell-metric cell-metric--normal">${fmtInt(cm.tp)}</td>
              <td class="cell-metric">${fmtInt(cm.fp)}</td>
              <td class="cell-metric cell-metric--risk">${fmtInt(cm.fn)}</td>
              <td class="cell-metric">${fmtInt(cm.tn)}</td>
            </tr>`;
        })
        .join("");
    }

    function renderRocChart(split) {
      if (!metricsData) return;
      const entries = orderedModelEntries(metricsData);
      Charts.drawRoc({
        split,
        zoom: rocZoomed,
        curves: entries
          .filter(([, info]) => info[split] && info[split].roc)
          .map(([name, info]) => ({
            name,
            display_name: info.display_name || name,
            auc: info[split].auc,
            fpr: info[split].roc.fpr,
            tpr: info[split].roc.tpr,
          })),
      });
    }

    function renderCharts(split) {
      if (!metricsData) return;
      const entries = orderedModelEntries(metricsData);

      renderRocChart(split);

      const bestDisplay =
        (metricsData.best_model && metricsData.best_model.display_name) || "Best Model";
      if ($("sensitivity-model-badge-text")) {
        $("sensitivity-model-badge-text").textContent = `MODEL: ${bestDisplay.toUpperCase()}`;
      }

      const sensSplit = split === "validation" ? "validation" : "test";
      const sensMap = metricsData.threshold_sensitivity || {};
      const thresholds = Object.keys(sensMap).sort((a, b) => Number(a) - Number(b));
      Charts.drawSensitivity({
        thresholds,
        active_threshold: metricsData.label_rule && metricsData.label_rule.threshold,
        auc: thresholds.map((t) => sensMap[t] && sensMap[t][sensSplit] && sensMap[t][sensSplit].auc),
        precision: thresholds.map((t) => sensMap[t] && sensMap[t][sensSplit] && sensMap[t][sensSplit].precision),
        recall: thresholds.map((t) => sensMap[t] && sensMap[t][sensSplit] && sensMap[t][sensSplit].recall),
        f1: thresholds.map((t) => sensMap[t] && sensMap[t][sensSplit] && sensMap[t][sensSplit].f1),
      });

      const models = metricsData.models || {};
      const impModel =
        (models.random_forest && models.random_forest.feature_importance && models.random_forest) ||
        (metricsData.best_model && models[metricsData.best_model.name]) ||
        entries[0][1];

      if (impModel && Array.isArray(impModel.feature_importance)) {
        if ($("importance-title")) {
          $("importance-title").textContent =
            `Top Predictive Sensor Features (${impModel.display_name || "Model"} Importance)`;
        }
        const top = impModel.feature_importance.slice(0, 15);
        const rollingCount = top.filter((f) => /_(mean|std)$/.test(f.feature || "")).length;
        if ($("importance-summary-badge-text")) {
          $("importance-summary-badge-text").textContent = `${rollingCount}/${top.length} ROLLING TRENDS`;
        }
        Charts.drawImportance({
          model_name: impModel.display_name,
          features: top,
        });
      }
    }

    async function load() {
      hideAlert();
      try {
        metricsData = await API.getMetrics();
        if ($("compare-data-badge")) $("compare-data-badge").className = "status-badge status-badge--winner";
        if ($("compare-data-badge-text")) {
          $("compare-data-badge-text").textContent = "LIVE DATA · POPULATED FROM METRICS.JSON";
        }
        renderTable(activeSplit);
        renderCharts(activeSplit);
      } catch (err) {
        showAlert(err.status, err.message, err.status >= 500);
      }
    }

    bindSplitTabs("compare-split-tabs", (split) => {
      activeSplit = split;
      renderTable(split);
      renderCharts(split);
    });

    const zoomTabs = $("roc-zoom-tabs");
    if (zoomTabs) {
      zoomTabs.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".segmented-btn");
        if (!btn) return;
        zoomTabs.querySelectorAll(".segmented-btn").forEach((el) => {
          const active = el === btn;
          el.classList.toggle("is-active", active);
          el.setAttribute("aria-selected", active ? "true" : "false");
        });
        rocZoomed = btn.dataset.zoom !== "full";
        renderRocChart(activeSplit);
      });
    }

    if ($("system-alert-retry")) $("system-alert-retry").addEventListener("click", load);
    await load();
  }

  // ---------------------------------------------------------------- bootstrap
  document.addEventListener("DOMContentLoaded", () => {
    checkApiHealth();
    const page = document.body.dataset.page;
    if (page === "dashboard") initDashboard();
    else if (page === "predict") initPredict();
    else if (page === "compare") initCompare();
  });
})(window);
