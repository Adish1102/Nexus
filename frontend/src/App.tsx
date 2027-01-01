import { lazy, Suspense } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import HomePage from "./pages/HomePage";
import NotFoundPage from "./pages/NotFoundPage";

// Task 7.9/7.10/7.11: the chart-heavy pages load on demand so the home route
// keeps the 7.8 payload (and the build stays under the 500 kB chunk
// warning) instead of shipping every library up front.
// Task 8.7: the ask page joins the same route-level split.
// Task 9.6: the graph explorer does too — it ships only when visited.
const DashboardPage = lazy(() => import("./pages/DashboardPage"));
const CustomersPage = lazy(() => import("./pages/CustomersPage"));
const DecisionCenterPage = lazy(() => import("./pages/DecisionCenterPage"));
const AskPage = lazy(() => import("./pages/AskPage"));
const GraphPage = lazy(() => import("./pages/GraphPage"));

/**
 * Application shell (Task 7.8, extended by 7.9): layout + router only.
 * Tasks 7.10 (customer intelligence) and 7.11 (decision center) add
 * their routes and nav links here.
 */
export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        <span className="app-brand">NEXUS</span>
        <span className="app-tagline">Enterprise Decision Intelligence</span>
        <nav className="app-nav">
          <NavLink to="/" end>
            Home
          </NavLink>
          <NavLink to="/dashboard">Dashboard</NavLink>
          <NavLink to="/customers">Customers</NavLink>
          <NavLink to="/decisions">Decisions</NavLink>
          <NavLink to="/ask">Ask</NavLink>
          <NavLink to="/graph">Graph</NavLink>
        </nav>
      </header>
      <main className="app-main">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route
            path="/dashboard"
            element={
              <Suspense fallback={<p>Loading dashboard…</p>}>
                <DashboardPage />
              </Suspense>
            }
          />
          <Route
            path="/customers"
            element={
              <Suspense fallback={<p>Loading customers…</p>}>
                <CustomersPage />
              </Suspense>
            }
          />
          <Route
            path="/decisions"
            element={
              <Suspense fallback={<p>Loading decisions…</p>}>
                <DecisionCenterPage />
              </Suspense>
            }
          />
          <Route
            path="/ask"
            element={
              <Suspense fallback={<p>Loading ask…</p>}>
                <AskPage />
              </Suspense>
            }
          />
          <Route
            path="/graph"
            element={
              <Suspense fallback={<p>Loading graph…</p>}>
                <GraphPage />
              </Suspense>
            }
          />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </main>
      <footer className="app-footer">
        Advice only — a human decides. <a href="/docs">API docs</a>
      </footer>
    </div>
  );
}
