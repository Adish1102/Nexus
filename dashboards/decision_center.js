/* NEXUS Decision Center - filtering and rendering logic (Task 6.8).
 *
 * Pure functions (filterRecords, facetValues, classCounts, countBy,
 * formatNumber, impactText, ...) are exported through module.exports so the
 * node test can exercise them without a browser. DOM wiring is guarded and
 * only runs in a browser, so the page works directly over file:// with the
 * generated recommendations_data.js - no server, no fetch, no CORS.
 *
 * Honesty rules carry over from the engines: class-labelled metrics only,
 * display rounding %.6g, priority bands = within-engine ordering only.
 */
"use strict";

var MAX_ROWS = 200;

var CLASS_LABELS = {
  actual: "Actual (observed)",
  model_prediction: "Model prediction",
  estimated_outcome: "Estimated outcome",
};

var allRecords = [];
var current = [];

/** Field access for filters: most keys are top-level, segment and product
 * live inside the verbatim P4 record (supporting_metrics / target_entity). */
function fieldValue(r, key) {
  var v;
  if (key === "segment_name") {
    v = (r.supporting_metrics || {}).segment_name;
  } else if (key === "product_category") {
    v =
      r.target_entity && r.target_entity.entity_type === "product_category"
        ? r.target_entity.entity_id
        : "";
  } else {
    v = r[key];
  }
  return v === null || v === undefined ? "" : v;
}

/** Apply transparent filters; empty/missing values mean "no filter". */
function filterRecords(records, filters) {
  var f = filters || {};
  return records.filter(function (r) {
    if (f.source_engine && r.source_engine !== f.source_engine) return false;
    if (f.recommendation_type && r.recommendation_type !== f.recommendation_type) {
      return false;
    }
    if (f.segment_name && fieldValue(r, "segment_name") !== f.segment_name) return false;
    if (f.product_category && fieldValue(r, "product_category") !== f.product_category) {
      return false;
    }
    if (f.priority_band && r.priority_band !== f.priority_band) return false;
    return true;
  });
}

/** Sorted unique values of a key ("" kept - it means "no value"). */
function facetValues(records, key) {
  var seen = {};
  records.forEach(function (r) {
    seen[String(fieldValue(r, key))] = true;
  });
  return Object.keys(seen).sort();
}

/** Counts per metric class over the classified metric rows of records. */
function classCounts(records) {
  var counts = { actual: 0, model_prediction: 0, estimated_outcome: 0 };
  records.forEach(function (r) {
    (r.metrics || []).forEach(function (m) {
      if (Object.prototype.hasOwnProperty.call(counts, m[1])) counts[m[1]] += 1;
    });
  });
  return counts;
}

/** Counts per value of a string key (engine, band, ...). */
function countBy(records, key) {
  var counts = {};
  records.forEach(function (r) {
    var v = r[key];
    var k = v === null || v === undefined ? "" : String(v);
    counts[k] = (counts[k] || 0) + 1;
  });
  return counts;
}

/** Display rounding: %.6g (6 significant digits), integers kept exact. */
function formatNumber(v) {
  if (v === null || v === undefined || v === "") return "\u2013";
  if (typeof v !== "number") return String(v);
  if (!isFinite(v)) return String(v);
  if (Number.isInteger(v)) return String(v);
  return String(Number(v.toPrecision(6)));
}

/** "discount_10pct" -> "Discount 10pct". */
function prettyAction(s) {
  return String(s || "")
    .split("_")
    .map(function (w) {
      return w.charAt(0).toUpperCase() + w.slice(1);
    })
    .join(" ");
}

/** Short business-impact text; every wording states what kind of number it is. */
function impactText(r) {
  var m = r.supporting_metrics || {};
  if (typeof m.expected_benefit_brl === "number") {
    return "Est. benefit: " + formatNumber(m.expected_benefit_brl) + " BRL (declared projection)";
  }
  if (typeof m.revenue_at_risk_brl === "number") {
    return "Rev. at risk: " + formatNumber(m.revenue_at_risk_brl) + " BRL (observed history)";
  }
  if (typeof m.list_size === "number") {
    return "Population: " + formatNumber(m.list_size) + " customers (no economic rank)";
  }
  if (typeof m.reorder_point_units === "number") {
    return "Plan: reorder point " + formatNumber(m.reorder_point_units) + " units (no cost data)";
  }
  return "\u2013";
}

/** First `limit` metric chips as [{label, cls}] for a record. */
function metricChips(r, limit) {
  var out = [];
  var metrics = r.metrics || [];
  for (var i = 0; i < metrics.length && i < limit; i += 1) {
    out.push({
      label: metrics[i][0].replace(/[._]/g, " ") + " " + formatNumber(metrics[i][2]),
      cls: metrics[i][1],
    });
  }
  if (metrics.length > limit) {
    out.push({ label: "+" + (metrics.length - limit) + " more", cls: "" });
  }
  return out;
}

/* ------------------------------------------------------------------ DOM */

function el(tag, className, text) {
  var node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function renderLegend(counts) {
  var legend = document.getElementById("class-legend");
  legend.textContent = "";
  Object.keys(CLASS_LABELS).forEach(function (cls) {
    var chip = el("span", "chip " + cls);
    chip.appendChild(el("span", "", CLASS_LABELS[cls]));
    chip.appendChild(el("span", "count", formatNumber(counts[cls])));
    legend.appendChild(chip);
  });
}

function renderTable(records) {
  var body = document.getElementById("rec-body");
  body.textContent = "";
  records.slice(0, MAX_ROWS).forEach(function (r) {
    var tr = document.createElement("tr");
    tr.dataset.id = r.recommendation_id;

    var bandCell = document.createElement("td");
    bandCell.appendChild(el("span", "band " + r.priority_band, r.priority_band));
    tr.appendChild(bandCell);

    tr.appendChild(el("td", "mono", r.priority.source_rank));
    tr.appendChild(el("td", "", r.source_engine));
    tr.appendChild(el("td", "", prettyAction(r.recommendation_type)));
    tr.appendChild(el("td", "mono", r.target_entity.entity_id));
    tr.appendChild(el("td", "", impactText(r)));

    var ev = document.createElement("td");
    metricChips(r, 3).forEach(function (c) {
      ev.appendChild(el("span", "metric-chip " + c.cls, c.label));
    });
    tr.appendChild(ev);

    body.appendChild(tr);
  });
}

function fillList(id, items) {
  var ul = document.getElementById(id);
  ul.textContent = "";
  (items || []).forEach(function (item) {
    ul.appendChild(el("li", "", item));
  });
}

function openDetail(id) {
  var r = null;
  for (var i = 0; i < allRecords.length; i += 1) {
    if (allRecords[i].recommendation_id === id) {
      r = allRecords[i];
      break;
    }
  }
  if (!r) return;

  var data = globalThis.NEXUS_DECISION_CENTER;
  var m = r.supporting_metrics || {};

  document.getElementById("detail-title").textContent =
    prettyAction(r.recommendation_type) + " \u2192 " + r.target_entity.entity_id;
  document.getElementById("detail-sub").textContent =
    r.recommendation_id +
    " | engine: " + r.source_engine +
    " | priority: " + r.priority_band +
    " (rank " + r.priority.source_rank +
    ", within-engine percentile " + formatNumber(r.priority.priority_percentile) +
    ") | segment: " + (m.segment_name || "\u2013") +
    " | source: " + (r.source_artefact || "decisions/unified_recommendations.json");

  var box = document.getElementById("detail-metrics");
  box.textContent = "";
  var table = document.createElement("table");
  table.className = "metrics";
  var head = document.createElement("tr");
  ["Metric", "Value", "Class", "Provenance (declared)"].forEach(function (h) {
    head.appendChild(el("th", "", h));
  });
  table.appendChild(head);
  (r.metrics || []).forEach(function (metric) {
    var name = metric[0];
    var cls = metric[1];
    var row = document.createElement("tr");
    row.appendChild(el("td", "", name));
    row.appendChild(el("td", "mono", formatNumber(metric[2])));
    var clsCell = document.createElement("td");
    clsCell.appendChild(el("span", "metric-chip " + cls, CLASS_LABELS[cls] || cls));
    row.appendChild(clsCell);
    var prov = (data.metric_classes[name] || {}).provenance || "";
    row.appendChild(el("td", "", prov));
    table.appendChild(row);
  });
  box.appendChild(table);

  document.getElementById("detail-reasoning").textContent = r.reasoning || "\u2013";
  fillList("detail-assumptions", r.assumptions);
  document.getElementById("detail-uncertainty").textContent = r.uncertainty || "\u2013";
  fillList("detail-limitations", r.limitations);
  document.getElementById("detail-priority-basis").textContent =
    r.priority.source_basis + " | " + (r.priority.percentile_note || "");

  document.getElementById("detail").hidden = false;
  document.getElementById("detail").scrollIntoView({ block: "nearest" });
}

function closeDetail() {
  document.getElementById("detail").hidden = true;
}

function currentFilters() {
  var f = {};
  document.querySelectorAll(".filters select").forEach(function (sel) {
    if (sel.value) f[sel.dataset.key] = sel.value;
  });
  return f;
}

function applyFilters() {
  current = filterRecords(allRecords, currentFilters());
  renderLegend(classCounts(current));
  renderTable(current);
  document.getElementById("summary").textContent =
    current.length + " of " + allRecords.length + " recommendations match the current filters";
  document.getElementById("table-note").textContent =
    current.length > MAX_ROWS
      ? "Showing the first " +
        MAX_ROWS +
        " of " +
        current.length +
        " matching records (declared priority order). Click a row for full evidence."
      : current.length +
        " record(s) in declared priority order. Click a row for full evidence.";
}

function init() {
  var data = globalThis.NEXUS_DECISION_CENTER;
  if (!data || !Array.isArray(data.recommendations)) {
    document.getElementById("summary").textContent =
      "recommendations_data.js not found - run: uv run python -m nexus.prescriptive.dashboard_export";
    return;
  }
  allRecords = data.recommendations;

  document.getElementById("source-info").textContent =
    data.total +
    " records from " +
    data.source +
    " (sha " +
    String(data.source_sha256).slice(0, 16) +
    "\u2026)";
  document.getElementById("source-info").title = data.source_sha256;

  document.querySelectorAll(".filters select").forEach(function (sel) {
    facetValues(allRecords, sel.dataset.key).forEach(function (v) {
      var opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v === "" ? "(none)" : v;
      sel.appendChild(opt);
    });
    sel.addEventListener("change", applyFilters);
  });

  document.getElementById("f-reset").addEventListener("click", function () {
    document.querySelectorAll(".filters select").forEach(function (s) {
      s.value = "";
    });
    applyFilters();
  });

  document.getElementById("rec-body").addEventListener("click", function (ev) {
    var tr = ev.target && ev.target.closest ? ev.target.closest("tr") : null;
    if (tr && tr.dataset && tr.dataset.id) openDetail(tr.dataset.id);
  });
  document.getElementById("detail-close").addEventListener("click", closeDetail);

  applyFilters();
}

if (typeof document !== "undefined" && document.getElementById) {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    CLASS_LABELS: CLASS_LABELS,
    filterRecords: filterRecords,
    facetValues: facetValues,
    classCounts: classCounts,
    countBy: countBy,
    formatNumber: formatNumber,
    prettyAction: prettyAction,
    impactText: impactText,
    metricChips: metricChips,
  };
}
