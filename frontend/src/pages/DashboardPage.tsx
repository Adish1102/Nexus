import { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiGet, ApiError } from "../api/client";
import { formatBrl, formatInt, formatMonth, formatPct } from "../lib/format";

/**
 * Executive dashboard (Task 7.9): the KPI summary from
 * GET /api/v1/dashboard/overview plus the monthly revenue trend from
 * GET /api/v1/analytics/sales — every figure comes from the API at its
 * declared grain (nothing is computed or hardcoded here).
 */

interface Delivery {
  delivered_orders: number;
  late_orders: number;
  late_pct: number;
  avg_days: number;
  median_days: number;
  p90_days: number;
}

interface Csat {
  avg_review_score: number;
  scored_orders: number;
  latest_month: string;
  latest_month_avg_score: number;
  basis: string;
}

interface Overview {
  revenue_brl: number;
  orders: number;
  aov_brl: number | null;
  customers_with_orders: number;
  delivery: Delivery;
  csat: Csat;
  dataset_period: string;
}

interface SalesRow {
  month: string;
  n_orders: number;
  revenue: number;
  aov: number | null;
  mom_growth_pct: number | null;
  cumulative_revenue: number;
}

interface SalesPage {
  total: number;
  items: SalesRow[];
}

function describe(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) {
      return "Authentication required (401): no valid session token is present.";
    }
    if (error.status === 503) {
      return "Analytics warehouse unavailable (503): retry once it is back.";
    }
    return `Request failed (${error.status}): ${error.message}`;
  }
  return error instanceof Error ? error.message : String(error);
}

function Card(props: { title: string; value: string; sub?: string }) {
  return (
    <div className="card">
      <h2>{props.title}</h2>
      <p className="kpi-value">{props.value}</p>
      {props.sub !== undefined && <p className="kpi-sub">{props.sub}</p>}
    </div>
  );
}

export default function DashboardPage() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [trend, setTrend] = useState<{ month: string; revenue: number }[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      apiGet<Overview>("/api/v1/dashboard/overview"),
      apiGet<SalesPage>("/api/v1/analytics/sales?limit=1000"),
    ])
      .then(([ov, sales]) => {
        if (cancelled) return;
        setOverview(ov);
        setTrend(
          sales.items.map((row) => ({
            month: formatMonth(row.month),
            revenue: row.revenue,
          })),
        );
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(describe(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (error !== null) {
    return (
      <section>
        <h1>Executive dashboard</h1>
        <p className="error">{error}</p>
      </section>
    );
  }

  if (overview === null) {
    return (
      <section>
        <h1>Executive dashboard</h1>
        <p>Loading executive KPIs…</p>
      </section>
    );
  }

  const { delivery, csat } = overview;

  return (
    <section>
      <h1>Executive dashboard</h1>
      <p className="lede">
        Headline figures for the whole marketplace — advice only, a human decides.
      </p>
      <div className="cards">
        <Card
          title="Revenue"
          value={formatBrl(overview.revenue_brl)}
          sub={`dataset ${overview.dataset_period}`}
        />
        <Card
          title="Orders"
          value={formatInt(overview.orders)}
          sub={
            overview.aov_brl === null
              ? "AOV unavailable"
              : `AOV ${formatBrl(overview.aov_brl)}`
          }
        />
        <Card
          title="Customers with orders"
          value={formatInt(overview.customers_with_orders)}
          sub="distinct ordering customers"
        />
        <Card
          title="Late deliveries"
          value={formatPct(delivery.late_pct)}
          sub={`${formatInt(delivery.late_orders)} of ${formatInt(delivery.delivered_orders)} delivered · avg ${delivery.avg_days.toFixed(1)} d`}
        />
        <Card
          title="CSAT"
          value={`${csat.avg_review_score.toFixed(2)} / 5`}
          sub={`latest ${csat.latest_month}: ${csat.latest_month_avg_score.toFixed(2)} (${csat.basis})`}
        />
      </div>

      <div className="card chart-card">
        <h2>Monthly revenue trend</h2>
        <ResponsiveContainer width="100%" height={260}>
          <AreaChart data={trend} margin={{ top: 8, right: 16, bottom: 0, left: 8 }}>
            <defs>
              <linearGradient id="revenueFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#4f9cf9" stopOpacity={0.35} />
                <stop offset="95%" stopColor="#4f9cf9" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#e3e8f0" />
            <XAxis dataKey="month" tick={{ fontSize: 11 }} interval={3} />
            <YAxis
              tick={{ fontSize: 11 }}
              width={54}
              tickFormatter={(value: number) => `${Math.round(value / 1_000_000)}M`}
            />
            <Tooltip formatter={(value) => formatBrl(Number(value))} />
            <Area
              type="monotone"
              dataKey="revenue"
              stroke="#2b6cb0"
              strokeWidth={2}
              fill="url(#revenueFill)"
            />
          </AreaChart>
        </ResponsiveContainer>
        <p className="kpi-sub">
          order-item grain, {trend.length} months — hover a point for the exact BRL value.
        </p>
      </div>

      <p className="honesty">
        Each figure is reported at its declared grain — revenue (order-item), orders and
        delivery (order) — and is never summed across grains. CSAT: {csat.basis}.
      </p>
    </section>
  );
}
