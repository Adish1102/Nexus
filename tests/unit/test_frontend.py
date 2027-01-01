"""Guards for Task 7.8 — frontend scaffold and SPA hosting contract.

Two layers: (1) structural pins on the approved stack (Q1: Vite + React 18
+ TypeScript, react-router, recharts, dev proxy) and (2) the Q3 serving
contract — browser navigations get the SPA, API clients keep the JSON root,
deep links fall back to index.html, /api misses and non-GET methods keep
their original 404s, and a missing build changes nothing.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app

FRONTEND = Path("frontend")
INDEX_HTML = "<!doctype html><html><body><div id=\"root\"></div></body></html>"
NODE = shutil.which("node")


def _text(rel: str) -> str:
    return (FRONTEND / rel).read_text(encoding="utf-8")


def _app_with_dist(tmp_path: Path) -> TestClient:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text(INDEX_HTML, encoding="utf-8")
    return TestClient(create_app(frontend_dist=dist))


# ------------------------------------------------- scaffold structure


def test_package_json_declares_the_approved_stack():
    package = json.loads(_text("package.json"))
    deps, dev = package["dependencies"], package["devDependencies"]
    # Q1: React 18 exactly (not 19), react-router, recharts
    assert deps["react"].startswith("^18.")
    assert deps["react-dom"].startswith("^18.")
    assert "react-router-dom" in deps and "recharts" in deps
    # toolchain: Vite + TypeScript + the react plugin
    assert dev["vite"].startswith("^") and dev["typescript"].startswith("^")
    assert "@vitejs/plugin-react" in dev
    assert dev["@types/react"].startswith("^18.")
    scripts = package["scripts"]
    for name in ("dev", "build", "typecheck", "preview"):
        assert name in scripts, name
    assert "tsc" in scripts["build"]  # typecheck gates every build


def test_vite_config_proxies_the_api_and_builds_to_dist():
    config = _text("vite.config.ts")
    # Q1 dev proxy → default NEXUS_API_PORT; Q3 build output
    assert "http://127.0.0.1:8000" in config
    assert '"/api"' in config and '"/health"' in config
    assert 'outDir: "dist"' in config
    assert "5173" in config  # documented dev port


def test_tsconfig_is_strict_and_checks_src_only():
    tsconfig = json.loads(_text("tsconfig.json"))
    options = tsconfig["compilerOptions"]
    assert options["strict"] is True
    assert options["jsx"] == "react-jsx"
    assert options["noEmit"] is True
    assert tsconfig["include"] == ["src"]


def test_entry_files_exist_and_wire_the_router():
    html = _text("index.html")
    assert 'id="root"' in html and "/src/main.tsx" in html
    main = _text("src/main.tsx")
    assert "BrowserRouter" in main and "./App" in main
    app = _text("src/App.tsx")
    assert "Routes" in app and "HomePage" in app and "NotFoundPage" in app


def test_api_client_attaches_the_bearer_token_and_json_headers():
    client = _text("src/api/client.ts")
    assert "Authorization" in client and "Bearer" in client
    assert '"Content-Type"' in client and "application/json" in client
    assert "getToken" in client  # token comes from the single auth module
    token = _text("src/auth/token.ts")
    assert "localStorage" in token and "nexus_token" in token


def test_gitignore_covers_node_modules_and_the_build_output():
    ignore = Path(".gitignore").read_text(encoding="utf-8")
    patterns = {line.strip() for line in ignore.splitlines() if line.strip()}
    assert "node_modules/" in patterns
    assert "frontend/dist/" in patterns
    # coverage data from the pytest-cov runs (Task 7.7) is generated output
    assert ".coverage" in patterns and "htmlcov/" in patterns
    # the lockfile must stay tracked (reproducible installs)
    assert "package-lock.json" not in patterns


def test_lockfile_exists_for_reproducible_installs():
    lock = json.loads(_text("package-lock.json"))
    assert lock["lockfileVersion"] >= 3
    packages = lock["packages"]
    assert "node_modules/react" in packages
    assert packages["node_modules/react"]["version"].startswith("18.")


def test_built_spa_is_served_from_dist_when_present():
    index = FRONTEND / "dist" / "index.html"
    if not index.is_file():
        pytest.skip("frontend not built yet (npm run build)")
    body = index.read_text(encoding="utf-8")
    assert 'id="root"' in body
    assets = list((FRONTEND / "dist" / "assets").glob("*.js"))
    assert assets, "vite build must emit a JS bundle"


# ------------------------------------------------------- Q3 serving


def test_browser_get_root_serves_the_spa_and_api_clients_keep_json(tmp_path):
    client = _app_with_dist(tmp_path)
    browser = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"})
    assert browser.status_code == 200
    assert browser.headers["content-type"].startswith("text/html")
    assert 'id="root"' in browser.text
    # Accept: */* / application/json → the JSON info root, byte contract
    api_client = client.get("/")
    assert api_client.status_code == 200
    assert sorted(api_client.json()) == ["docs", "endpoints", "name", "version"]


def test_deep_links_fall_back_to_index_html(tmp_path):
    client = _app_with_dist(tmp_path)
    for route in ("/dashboard", "/decisions/unified", "/customers/123"):
        r = client.get(route, headers={"Accept": "text/html"})
        assert r.status_code == 200, route
        assert 'id="root"' in r.text, route


def test_unknown_api_paths_keep_their_json_404(tmp_path):
    client = _app_with_dist(tmp_path)
    r = client.get("/api/v1/definitely-not-a-route")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")
    assert r.json() == {"detail": "Not Found"}


def test_missing_assets_keep_404_and_post_is_not_turned_into_405(tmp_path):
    client = _app_with_dist(tmp_path)
    assert client.get("/assets/nope.js").status_code == 404
    assert client.get("/favicon.ico").status_code == 404
    # unknown POST used to be 404 before the mount; StaticFiles would say 405
    r = client.post("/api/v1/users", json={})
    assert r.status_code == 404
    assert r.json() == {"detail": "Not Found"}
    assert client.post("/api/v1/auth/register", json={}).status_code == 404


def test_api_routes_docs_and_openapi_win_over_the_mount(tmp_path):
    client = _app_with_dist(tmp_path)
    assert client.get("/health").json() == {"status": "ok", "artefact_present": True}
    assert client.get("/health/ready").status_code in (200, 503)
    assert client.get("/docs").status_code == 200
    assert len(client.get("/openapi.json").json()["paths"]) == 25  # +5 in Task 9.5


def test_without_a_build_the_api_behaves_exactly_as_before(tmp_path):
    empty = tmp_path / "no-dist"
    empty.mkdir()
    client = TestClient(create_app(frontend_dist=empty))
    r = client.get("/")
    assert r.status_code == 200
    assert sorted(r.json()) == ["docs", "endpoints", "name", "version"]
    assert client.get("/deep/link").status_code == 404
    # and a factory without the kwarg keeps working (Rule 12)
    assert TestClient(create_app()).get("/health").status_code == 200


# ------------------------------------------- Task 7.9 — executive dashboard


def test_dashboard_route_is_registered_and_linked_in_the_nav():
    app = _text("src/App.tsx")
    assert 'path="/dashboard"' in app
    assert "DashboardPage" in app
    assert 'to="/dashboard"' in app
    # recharts page loads on demand (route-level code splitting)
    assert "lazy(" in app and "Suspense" in app


def test_dashboard_page_requests_the_executive_endpoints():
    page = _text("src/pages/DashboardPage.tsx")
    assert '"/api/v1/dashboard/overview"' in page
    assert '"/api/v1/analytics/sales?limit=1000"' in page
    # Rule 11 guard: no anchor figure may be hardcoded in the page — every
    # displayed number must arrive from the API (observed anchors from
    # tests/integration/test_api_analytics.py).
    for anchor in ("15843553", "15,843,553", "99441", "99,441", "96096", "96,096", "7827", "8.11"):
        assert anchor not in page, f"hardcoded anchor {anchor!r} in DashboardPage"


def test_dashboard_page_renders_kpis_chart_and_grain_honesty():
    page = _text("src/pages/DashboardPage.tsx")
    for label in ("Revenue", "Orders", "Customers with orders", "Late deliveries", "CSAT"):
        assert label in page, label
    # recharts trend of the sales endpoint
    assert 'from "recharts"' in page
    assert "AreaChart" in page and "ResponsiveContainer" in page
    # honesty contract: declared grain + dataset period + advice-only stance
    assert "declared grain" in page
    assert "never summed across grains" in page
    assert "dataset_period" in page
    assert "advice only, a human decides" in page


def test_dashboard_page_handles_loading_and_auth_errors():
    page = _text("src/pages/DashboardPage.tsx")
    assert "Loading executive KPIs" in page
    assert "ApiError" in page
    assert "401" in page  # auth configured but no session token
    assert "503" in page  # warehouse down → honest degraded state


def test_format_helpers_are_shared_by_the_dashboard():
    fmt = _text("src/lib/format.ts")
    page = _text("src/pages/DashboardPage.tsx")
    for name in ("formatBrl", "formatInt", "formatPct", "formatMonth"):
        assert f"export function {name}" in fmt, name
        assert name in page, name
    assert 'Intl.NumberFormat("pt-BR"' in fmt
    assert 'currency: "BRL"' in fmt


def test_built_bundle_contains_the_dashboard_contract():
    assets = list((FRONTEND / "dist" / "assets").glob("*.js"))
    if not assets:
        pytest.skip("frontend not built yet (npm run build)")
    bundle = "".join(path.read_text(encoding="utf-8") for path in assets)
    # the page code actually made it into the shipped build
    assert "/api/v1/dashboard/overview" in bundle
    assert "/api/v1/analytics/sales" in bundle
    # and the heavy chart library sits in its own lazy chunk
    assert any(path.name.startswith("DashboardPage-") for path in assets), (
        "recharts must not ship in the entry chunk"
    )


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_format_helpers_behave_as_documented_via_node(tmp_path: Path):
    """Cross-language check (the decision_center.js pattern): execute the
    actual TS with node's type stripping and pin the observed outputs.

    Gotcha (observed): on Windows a dynamic import of an absolute path
    raises ERR_UNSUPPORTED_ESM_URL_SCHEME — the runner must convert it to
    a file:// URL first."""
    runner = tmp_path / "runner.mjs"
    runner.write_text(
        'import { pathToFileURL } from "node:url";\n'
        "const m = await import(pathToFileURL(process.argv[2]).href);\n"
        "process.stdout.write(JSON.stringify({\n"
        "  brl: m.formatBrl(15843553.24),\n"
        "  brlSmall: m.formatBrl(160.5),\n"
        "  int: m.formatInt(99441),\n"
        "  pct: m.formatPct(8.11),\n"
        "  pct2: m.formatPct(0.301408, 2),\n"
        "  month: m.formatMonth('2016-09-01'),\n"
        "}));\n",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(
        [NODE, str(runner), str((FRONTEND / "src/lib/format.ts").resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",  # node writes UTF-8; locale decoding is cp1252 here
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    # node 24 emits NBSP (U+00A0) after R$ — normalize before asserting
    assert got["brl"].replace("\u00a0", " ") == "R$ 15.843.553,24"
    assert got["brlSmall"].replace("\u00a0", " ") == "R$ 160,50"
    assert got["int"] == "99.441"
    assert got["pct"] == "8.1%"
    assert got["pct2"] == "0.30%"
    assert got["month"] == "Sep 2016"


# --------------------------------- Task 7.10 — customer intelligence page


def test_customers_route_is_registered_and_linked_in_the_nav():
    app = _text("src/App.tsx")
    assert 'path="/customers"' in app
    assert "CustomersPage" in app
    assert 'to="/customers"' in app
    assert "lazy(" in app  # shares the route-level split with the dashboard


def test_customers_page_requests_segments_cohorts_and_scoring():
    page = _text("src/pages/CustomersPage.tsx")
    assert '"/api/v1/customers/segments"' in page
    assert '"/api/v1/analytics/customers?max_months_since=3&limit=1000"' in page
    assert '"/api/v1/predictions"' in page
    assert "apiPost" in page  # scoring is the one POST in the frontend
    assert "customer_ids" in page  # request body key per PredictionRequest
    # Rule 11 guard: observed anchors must never be hardcoded in the page
    for anchor in (
        "75435",
        "2373",
        "77808",
        "0.5119006016500481",
        "199.48983180324586",
        "12030228",
    ):
        assert anchor not in page, f"hardcoded anchor {anchor!r} in CustomersPage"


def test_customers_page_shows_segments_with_honesty_context():
    page = _text("src/pages/CustomersPage.tsx")
    # segment metrics rendered from the response fields
    for field in (
        "chosen_k",
        "median_recency_days",
        "median_frequency",
        "median_monetary_brl",
        "revenue_share",
        "repeat_share",
        "dataset_period",
        "artefact_sha256",
        "population",
    ):
        assert field in page, field
    # the committed evidence ships limitations — they must be on the page
    assert "limitations" in page and "map((line)" in page


def test_customers_page_renders_cohorts_and_scoring_states():
    page = _text("src/pages/CustomersPage.tsx")
    # cohort pivot → table with month columns
    assert "pivotCohorts" in page
    for column in ("Cohort", "M0", "M1", "M2", "M3"):
        assert f"<th>{column}</th>" in page, column
    # scoring result contract surfaced honestly
    assert "not_found" in page
    assert "bundle_shas" in page
    assert "snapshot" in page
    assert "never imputed" in page
    # auth/role failure states: 401 token, 403 viewer, 503 models/warehouse
    assert "401" in page and "403" in page and "503" in page
    assert "analyst" in page  # role requirement stated in the UI
    # model outputs labelled as estimates, not observed facts
    assert "model outputs, not observed facts" in page


def test_customer_helpers_are_shared_by_the_page():
    lib = _text("src/lib/customer.ts")
    page = _text("src/pages/CustomersPage.tsx")
    for name in ("parseCustomerIds", "pivotCohorts"):
        assert f"export function {name}" in lib, name
        assert name in page, name
    assert "CohortRow" in lib and "CohortRow" in page  # shared row type


def test_built_bundle_contains_the_customer_contract():
    assets = list((FRONTEND / "dist" / "assets").glob("*.js"))
    if not assets:
        pytest.skip("frontend not built yet (npm run build)")
    bundle = "".join(path.read_text(encoding="utf-8") for path in assets)
    assert "/api/v1/customers/segments" in bundle
    assert "/api/v1/predictions" in bundle
    assert any(path.name.startswith("CustomersPage-") for path in assets), (
        "the customer page must ship as its own lazy chunk"
    )


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_customer_helpers_behave_as_documented_via_node(tmp_path: Path):
    """Cross-language check: execute lib/customer.ts with node's type
    stripping and pin the observed parse/pivot outputs."""
    runner = tmp_path / "runner.mjs"
    runner.write_text(
        'import { pathToFileURL } from "node:url";\n'
        "const m = await import(pathToFileURL(process.argv[2]).href);\n"
        "const rows = [\n"
        '  {cohort_month: "2017-06-01", cohort_size: 3139, months_since: 1,'
        " active_customers: 15, retention_pct: 0.4775},\n"
        '  {cohort_month: "2017-06-01", cohort_size: 3139, months_since: 0,'
        " active_customers: 3139, retention_pct: 100},\n"
        '  {cohort_month: "2016-09-01", cohort_size: 4, months_since: 0,'
        " active_customers: 4, retention_pct: 100},\n"
        "];\n"
        "process.stdout.write(JSON.stringify({\n"
        '  mixed: m.parseCustomerIds(" abc,def abc\\n;def,, "),\n'
        '  empty: m.parseCustomerIds("   , ; "),\n'
        '  cap: m.parseCustomerIds(Array.from({length: 1000}, (_, i)'
        ' => "c" + i).join(",")).length,\n'
        "  pivot: m.pivotCohorts(rows),\n"
        "}));\n",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(
        [NODE, str(runner), str((FRONTEND / "src/lib/customer.ts").resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["mixed"] == ["abc", "def"]  # dedupe, order preserved
    assert got["empty"] == []  # no ids → the page shows a prompt, not a POST
    assert got["cap"] == 500  # server batch limit respected client-side
    # pivot sorts by cohort and keys retention by months_since
    assert got["pivot"] == [
        {"cohort_month": "2016-09-01", "cohort_size": 4, "retention": {"0": 100}},
        {
            "cohort_month": "2017-06-01",
            "cohort_size": 3139,
            "retention": {"1": 0.4775, "0": 100},
        },
    ]


# ------------------------------------ Task 7.11 — decision center page


def test_decisions_route_is_registered_and_linked_in_the_nav():
    app = _text("src/App.tsx")
    assert 'path="/decisions"' in app
    assert "DecisionCenterPage" in app
    assert 'to="/decisions"' in app
    assert "lazy(" in app  # shares the route-level split with the other pages


def test_decisions_page_streams_the_endpoints_with_paging():
    page = _text("src/pages/DecisionCenterPage.tsx")
    # the three reads: summary stats, artefact catalogue, the record stream
    assert '"/api/v1/summary"' in page
    assert '"/api/v1/decisions"' in page
    assert "`/api/v1/recommendations?limit=1000&offset=${offset}`" in page
    # 2076 records > the 1000 cap → the page must page, not truncate silently
    assert "[0, 1000, 2000]" in page
    # ...and the loaded count is shown next to the server total, so a
    # shortfall (artefact growing past 3,000 records) is visible, not silent
    assert "records.length" in page and "loaded" in page
    assert "total_recommendations" in page
    # filters run client-side over the loaded set (the static centre's model)
    assert "filterRecords" in page and "facetValues" in page
    # Rule 11 guard: observed totals must never be hardcoded in the page
    for anchor in ("2076", "2000 recommendations", "15843553"):
        assert anchor not in page, f"hardcoded anchor {anchor!r} in DecisionCenterPage"


def test_decisions_page_states_the_honesty_contract():
    page = _text("src/pages/DecisionCenterPage.tsx")
    # class-labelled metrics only, with declared provenance on the detail view
    assert "CLASS_LABELS" in page
    assert "classifyMetrics" in page
    assert "metricProvenance" in page
    assert "Declared provenance" in page
    # bands are within-engine ordering — stated, not implied
    assert "within-engine ordering only" in page
    assert "never inferred" in page
    assert "nothing is computed in the browser" in page
    # %.6g display rounding is the shared helper, not Number.toFixed
    assert "formatNumber" in page
    assert ".toFixed(" not in page
    # human decides posture
    assert "a human decides" in page
    # the impact column states what kind of number it is
    assert "impactText" in page


def test_decision_helpers_are_shared_by_the_page():
    lib = _text("src/lib/decisions.ts")
    page = _text("src/pages/DecisionCenterPage.tsx")
    for name in (
        "priorityBand",
        "filterRecords",
        "facetValues",
        "classifyMetrics",
        "classCounts",
        "impactText",
        "metricChips",
        "prettyAction",
        "formatNumber",
    ):
        assert f"export function {name}" in lib, name
        assert name in page, name
    # class constants match unified.py's observed strings
    assert 'actual: "Actual (observed)"' in lib
    assert 'model_prediction: "Model prediction"' in lib
    assert 'estimated_outcome: "Estimated outcome"' in lib


def test_metric_class_map_matches_the_python_source():
    """Parity pin: the JSON map embedded in lib/decisions.ts must equal
    unified.METRIC_CLASSES / EXCLUDED_NUMERIC exactly.

    If unified.py gains or rewords a metric, this fails — the browser can
    never silently disagree with the Python export layer.
    """
    import re

    from nexus.prescriptive import unified

    lib = _text("src/lib/decisions.ts")
    m = re.search(r"METRIC_CLASSES_JSON = `(.*?)`;", lib, re.DOTALL)
    assert m, "METRIC_CLASSES_JSON template literal not found"
    embedded = json.loads(m.group(1))
    expected = {
        name: {"class": cls, "provenance": prov}
        for name, (cls, prov) in unified.METRIC_CLASSES.items()
    }
    assert embedded == expected

    m2 = re.search(r"EXCLUDED_NUMERIC_JSON = `(.*?)`;", lib, re.DOTALL)
    assert m2, "EXCLUDED_NUMERIC_JSON template literal not found"
    assert json.loads(m2.group(1)) == unified.EXCLUDED_NUMERIC


def test_built_bundle_contains_the_decision_contract():
    assets = list((FRONTEND / "dist" / "assets").glob("*.js"))
    if not assets:
        pytest.skip("frontend not built yet (npm run build)")
    bundle = "".join(path.read_text(encoding="utf-8") for path in assets)
    assert "/api/v1/recommendations" in bundle
    assert "/api/v1/summary" in bundle
    # the declared provenance strings ship with the page
    assert "Platt-calibrated propensity" in bundle
    assert any(path.name.startswith("DecisionCenterPage-") for path in assets), (
        "the decision centre must ship as its own lazy chunk"
    )


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_decision_helpers_behave_as_documented_via_node(tmp_path: Path):
    """Cross-language check: execute lib/decisions.ts with node's type
    stripping and pin the band / rounding / filter / classify behaviour."""
    runner = tmp_path / "runner.mjs"
    runner.write_text(
        'import { pathToFileURL } from "node:url";\n'
        "const m = await import(pathToFileURL(process.argv[2]).href);\n"
        "const recs = [\n"
        "  {recommendation_id: 'r1', source_engine: 'retention',\n"
        "   recommendation_type: 'discount_10pct',\n"
        "   target_entity: {entity_type: 'customer', entity_id: 'c1'},\n"
        "   priority: {source_rank: 1, source_basis: 'x',\n"
        "     priority_percentile: 0.9, percentile_note: 'n'},\n"
        "   supporting_metrics: {churn_risk: 0.8, revenue_at_risk_brl: 1234.5,\n"
        "     segment_id: 7, segment_name: 'Recent', cost_brl: 10},\n"
        "   global_rank: 1},\n"
        "  {recommendation_id: 'r2', source_engine: 'campaign',\n"
        "   recommendation_type: 'reactivate_dormant',\n"
        "   target_entity: {entity_type: 'campaign_objective', entity_id: 'x'},\n"
        "   priority: {source_rank: 2, source_basis: 'y',\n"
        "     priority_percentile: null, percentile_note: 'n'},\n"
        "   supporting_metrics: {list_size: 38486},\n"
        "   global_rank: 0},\n"
        "];\n"
        "process.stdout.write(JSON.stringify({\n"
        "  bands: [m.priorityBand(0.9), m.priorityBand(0.5),\n"
        "    m.priorityBand(0.1), m.priorityBand(null)],\n"
        "  num: [m.formatNumber(1234.5), m.formatNumber(38486),\n"
        "    m.formatNumber(0.30140812), m.formatNumber(null)],\n"
        "  filtered: m.filterRecords(recs, {source_engine: 'campaign'}).length,\n"
        "  bandFiltered: m.filterRecords(recs, {priority_band: 'unranked'})\n"
        "    .map(r => r.recommendation_id),\n"
        "  facets: m.facetValues(recs, 'source_engine'),\n"
        "  classes: m.classifyMetrics(recs[0].supporting_metrics),\n"
        "  counts: m.classCounts(recs),\n"
        "  impact: [m.impactText(recs[0]), m.impactText(recs[1])],\n"
        "  pretty: m.prettyAction('discount_10pct'),\n"
        "  prov: m.metricProvenance('churn_risk'),\n"
        "}));\n",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(
        [NODE, str(runner), str((FRONTEND / "src/lib/decisions.ts").resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)

    # band rule mirrors unified.priority_band exactly
    assert got["bands"] == ["high", "medium", "low", "unranked"]
    # %.6g display rounding, integers exact, null → en dash
    assert got["num"] == ["1234.5", "38486", "0.301408", "\u2013"]
    assert got["filtered"] == 1
    assert got["bandFiltered"] == ["r2"]  # null percentile = unranked
    assert got["facets"] == ["campaign", "retention"]
    # segment_id is declared-excluded, not a metric; classes come from the map
    assert [(x["name"], x["cls"]) for x in got["classes"]] == [
        ("churn_risk", "model_prediction"),
        ("revenue_at_risk_brl", "actual"),
        ("cost_brl", "estimated_outcome"),
    ]
    # recs[0] contributes revenue_at_risk (actual) + churn (model) + cost
    # (estimated); recs[1] contributes list_size (actual) → actual = 2
    assert got["counts"]["actual"] == 2
    assert got["counts"]["model_prediction"] == 1
    assert got["counts"]["estimated_outcome"] == 1
    assert got["counts"]["unclassified"] == 0
    # impact text always names the number's kind
    assert got["impact"][0].startswith("Rev. at risk:")
    assert "observed history" in got["impact"][0]
    assert got["impact"][1].startswith("Population:")
    assert "no economic rank" in got["impact"][1]
    assert got["pretty"] == "Discount 10pct"
    assert "Platt-calibrated" in got["prov"]


# ------------------------------------ Task 8.7 — ask page (analyst surface)


def test_ask_route_is_registered_and_linked_in_the_nav():
    app = _text("src/App.tsx")
    assert 'path="/ask"' in app
    assert "AskPage" in app
    assert 'to="/ask"' in app
    assert "lazy(" in app  # shares the route-level split with the other pages


def test_ask_page_posts_the_question_and_reads_the_state():
    page = _text("src/pages/AskPage.tsx")
    assert '"/api/v1/ai/ask"' in page
    assert '"/api/v1/ai/schema"' in page
    assert "apiPostRaw" in page  # 400/503 carry the ask state, not {"detail"}
    assert "question" in page and "sql" in page  # request body keys per AskRequest
    # Rule 11 guard: business numbers must arrive from the API, never be
    # typed into the page (observed anchors from the Phase-6 artefacts).
    for anchor in ("2076", "38486", "5351.67", "99591.97", "77808", "12972"):
        assert anchor not in page, f"hardcoded anchor {anchor!r} in AskPage"
    # the server's own texts are rendered from the state, never reproduced
    # (OFFLINE_NOTICE and REFUSAL are the API's to change, not the page's)
    assert "No language model is configured" not in page
    assert "Please provide a non-empty question." not in page


def test_ask_page_renders_route_evidence_and_result():
    page = _text("src/pages/AskPage.tsx")
    for token in (
        "routeLabel",
        "isAskState",
        "citation",
        "excerpt",
        "provenance",
        "cellText",
        "hits",
        "row_count",
        "columns",
        "answer",
        "provider",
    ):
        assert token in page, token
    # evidence and SQL result are rendered from the state, row by row
    assert "state.result" in page and "state.hits" in page


def test_ask_page_handles_loading_and_rbac_states():
    page = _text("src/pages/AskPage.tsx")
    assert "Asking…" in page  # busy state on the submit button
    # auth/role/contract failure states: 401 token, 403 viewer, 422 bounds,
    # 503 knowledge base or provider down (ApiError covers the schema GET)
    for token in ("401", "403", "422", "503", "ApiError"):
        assert token in page, token
    assert "analyst" in page  # role requirement stated in the UI


def test_ask_page_states_the_honesty_contract():
    page = _text("src/pages/AskPage.tsx")
    assert "advice only, a human decides" in page
    assert "never invents numbers" in page  # evidence-bounded disclosure
    assert "privilege-derived" in page  # the schema view says what it omits
    # offline identity travels with the answer (Rule 4), as a chip
    assert 'state.provider === "offline"' in page


def test_ask_helpers_are_shared_by_the_page():
    lib = _text("src/lib/ask.ts")
    page = _text("src/pages/AskPage.tsx")
    for name in (
        "routeLabel",
        "isAskState",
        "detailOf",
        "citation",
        "provenance",
        "excerpt",
        "cellText",
    ):
        assert f"export function {name}" in lib, name
        assert name in page, name
    # the contract types mirror schemas_ai.py and are imported by the page
    for contract in ("AskState", "AskSqlResult"):
        assert f"interface {contract}" in lib, contract
        assert contract in page, contract
    assert "interface AskHit" in lib  # evidence rows share the API's shape


def test_built_bundle_contains_the_ask_contract():
    assets = list((FRONTEND / "dist" / "assets").glob("*.js"))
    if not assets:
        pytest.skip("frontend not built yet (npm run build)")
    bundle = "".join(path.read_text(encoding="utf-8") for path in assets)
    assert "/api/v1/ai/ask" in bundle
    assert "/api/v1/ai/schema" in bundle
    assert any(path.name.startswith("AskPage-") for path in assets), (
        "the ask page must ship as its own lazy chunk"
    )


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_ask_helpers_behave_as_documented_via_node(tmp_path: Path):
    """Cross-language check: execute lib/ask.ts with node's type stripping
    and pin the routing labels, state/detail discrimination, citations,
    provenance disclosure, excerpts and cell rendering."""
    runner = tmp_path / "runner.mjs"
    runner.write_text(
        'import { pathToFileURL } from "node:url";\n'
        "const m = await import(pathToFileURL(process.argv[2]).href);\n"
        "const offline = {question: 'q', route: 'retrieval', provider: 'offline', model: 'none'};\n"
        "const online = {question: 'q', route: 'sql', provider: 'openai', model: 'gpt-x'};\n"
        "process.stdout.write(JSON.stringify({\n"
        "  labels: [m.routeLabel('sql'), m.routeLabel('retrieval'),\n"
        "    m.routeLabel('refuse'), m.routeLabel('nope')],\n"
        "  isState: [m.isAskState(offline), m.isAskState({detail: 'x'}),\n"
        "    m.isAskState(null), m.isAskState({question: 'q'})],\n"
        "  detail: [m.detailOf({detail: 'requires role analyst or higher'}),\n"
        "    m.detailOf({}), m.detailOf(null, 'fallback')],\n"
        "  cite: m.citation({chunk_id: 1, source: 'docs/API.md',\n"
        "    heading: 'Endpoints', text: 't', score: 0.5}),\n"
        "  prov: [m.provenance(offline),\n"
        "    m.provenance({question: 'q', route: 'refuse'}),\n"
        "    m.provenance(online)],\n"
        "  excerpt: [m.excerpt('short'), m.excerpt('x'.repeat(250)),\n"
        "    m.excerpt('x'.repeat(250), 10)],\n"
        "  cells: [m.cellText(null), m.cellText('abc'), m.cellText(5),\n"
        "    m.cellText(true), m.cellText({a: 1})],\n"
        "}));\n",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(
        [NODE, str(runner), str((FRONTEND / "src/lib/ask.ts").resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",  # node writes UTF-8; locale decoding is cp1252 here
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["labels"] == [
        "SQL execution",
        "Knowledge retrieval",
        "Refused",
        "Unknown route (nope)",
    ]
    # state vs {"detail"} vs malformed bodies
    assert got["isState"] == [True, False, False, False]
    assert got["detail"] == [
        "requires role analyst or higher",
        "request failed",
        "fallback",
    ]
    assert got["cite"] == "[docs/API.md#Endpoints]"
    # offline disclosure travels; a refusal generated by code has no provider
    assert got["prov"] == ["offline · none", None, "openai · gpt-x"]
    assert got["excerpt"][0] == "short"
    assert got["excerpt"][1] == "x" * 200 + "…"
    assert got["excerpt"][2] == "x" * 10 + "…"
    assert got["cells"] == ["–", "abc", "5", "true", '{"a":1}']


# ------------------------------------ Task 9.6 — graph explorer page


def test_graph_route_is_registered_and_linked_in_the_nav():
    app = _text("src/App.tsx")
    assert 'path="/graph"' in app
    assert "GraphPage" in app
    assert 'to="/graph"' in app
    assert "lazy(" in app  # shares the route-level split with the other pages


def test_graph_page_requests_the_graph_endpoints():
    page = _text("src/pages/GraphPage.tsx")
    for path in ("/api/v1/graph/stats", "/api/v1/graph/nodes", "/api/v1/graph/path"):
        assert path in page, path
    assert "/neighbours" in page  # the adjacency GET rides the node path
    # Rule 11 guard: graph counts and the domain vocabulary arrive from the
    # API — neither the build totals nor any label/relationship type is
    # typed into the page (the pickers read /graph/stats keys at runtime).
    for anchor in ("569223", "774529"):
        assert anchor not in page, f"hardcoded anchor {anchor!r} in GraphPage"
    from nexus.graph.model import NODE_LABELS, REL_TYPES

    for name in (*NODE_LABELS, *REL_TYPES):
        assert f'"{name}"' not in page, f"hardcoded {name!r} in GraphPage"


def test_graph_page_renders_overview_browse_detail_and_path():
    page = _text("src/pages/GraphPage.tsx")
    for token in (
        "Overview",
        "Browse",
        "Node detail",
        "Path finder",
        "row_count",
        "neighbours",
        "relationship",
        "direction",
        "max_depth",
        "propRows",
        "encodeId",
        "titleOf",
        "sortedCounts",
        "sortedKeys",
        "primaryLabel",
        "graphPath.length",
        "Find path",
        "Searching…",
        "Loading nodes…",
        "cellText",  # property rendering reuses the shared ask helper
        "formatInt",  # counts are grouped by the shared formatter
    ):
        assert token in page, token


def test_graph_page_handles_failure_states():
    page = _text("src/pages/GraphPage.tsx")
    # 400 guard detail, 401 token, 404 node/path, 422 bounds, 503 store down
    for token in ("ApiError", "400", "401", "404", "422", "503"):
        assert token in page, token
    # the server's own detail is rendered — never reproduced client-side
    assert "${error.message}" in page


def test_graph_page_states_the_honesty_contract():
    page = _text("src/pages/GraphPage.tsx")
    assert "advice only, a human decides" in page
    assert "never sends Cypher" in page  # no caller Cypher on this surface
    assert "nothing is hardcoded" in page  # counts read at request time
    assert "read-only" in page


def test_graph_helpers_are_shared_by_the_page():
    lib = _text("src/lib/graph.ts")
    page = _text("src/pages/GraphPage.tsx")
    for name in (
        "encodeId",
        "primaryLabel",
        "titleOf",
        "propRows",
        "sortedCounts",
        "sortedKeys",
    ):
        assert f"export function {name}" in lib, name
        assert name in page, name
    for constant in ("DEFAULT_LIMIT", "LIMIT_OPTIONS", "MAX_DEPTH"):
        assert f"export const {constant}" in lib, constant
        assert constant in page, constant


def test_graph_bounds_match_the_python_query_layer():
    """lib/graph.ts mirrors the query layer's bounds (ADR-050): the page's
    inputs are capped by the same numbers the server enforces, so the
    mirror cannot drift silently (the decisions class-map precedent)."""
    from nexus.graph import queries

    lib = _text("src/lib/graph.ts")
    depth = re.search(r"export const MAX_DEPTH = (\d+);", lib)
    assert depth is not None and int(depth.group(1)) == queries.MAX_DEPTH
    default = re.search(r"export const DEFAULT_LIMIT = (\d+);", lib)
    assert default is not None and int(default.group(1)) == queries.DEFAULT_LIMIT
    options = re.search(r"export const LIMIT_OPTIONS = \[([0-9, ]+)\];", lib)
    assert options is not None, "LIMIT_OPTIONS missing from lib/graph.ts"
    sizes = [int(piece) for piece in options.group(1).split(",")]
    assert max(sizes) <= queries.MAX_ROWS, "a page size exceeds the server cap"
    assert queries.DEFAULT_LIMIT in sizes, "the server default is not offered"


def test_built_bundle_contains_the_graph_contract():
    assets = list((FRONTEND / "dist" / "assets").glob("*.js"))
    if not assets:
        pytest.skip("frontend not built yet (npm run build)")
    bundle = "".join(path.read_text(encoding="utf-8") for path in assets)
    assert "/api/v1/graph/stats" in bundle
    assert "/api/v1/graph/path" in bundle
    assert any(path.name.startswith("GraphPage-") for path in assets), (
        "the graph page must ship as its own lazy chunk"
    )


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_graph_helpers_behave_as_documented_via_node(tmp_path: Path):
    """Cross-language check: execute lib/graph.ts with node's type stripping
    and pin id encoding (%23), the label fallback, deterministic property
    rows, the count orders and the mirrored bounds."""
    runner = tmp_path / "runner.mjs"
    runner.write_text(
        'import { pathToFileURL } from "node:url";\n'
        "const m = await import(pathToFileURL(process.argv[2]).href);\n"
        "process.stdout.write(JSON.stringify({\n"
        "  enc: [m.encodeId('a#b'), m.encodeId(12345)],\n"
        "  label: [m.primaryLabel(['Customer', 'X']), m.primaryLabel([])],\n"
        "  title: m.titleOf({id: 'o#1', labels: ['Order']}),\n"
        "  rows: m.propRows({b: 2, a: null, c: [1, 'x']}),\n"
        "  keys: m.sortedKeys({Zip: 1, Customer: 2}),\n"
        "  counts: m.sortedCounts({A: 3, B: 9, C: 9}),\n"
        "  bounds: [m.DEFAULT_LIMIT, m.MAX_DEPTH, m.LIMIT_OPTIONS],\n"
        "}));\n",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(
        [NODE, str(runner), str((FRONTEND / "src/lib/graph.ts").resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",  # node writes UTF-8; locale decoding is cp1252 here
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["enc"] == ["a%23b", "12345"]  # `#` must travel as %23 (ADR-049)
    assert got["label"] == ["Customer", "node"]
    assert got["title"] == "Order o#1"
    # properties render in key order; null stays null for cellText
    assert got["rows"] == [["a", None], ["b", 2], ["c", [1, "x"]]]
    assert got["keys"] == ["Customer", "Zip"]
    assert got["counts"] == [["B", 9], ["C", 9], ["A", 3]]
    assert got["bounds"] == [100, 6, [25, 100, 250, 500]]
