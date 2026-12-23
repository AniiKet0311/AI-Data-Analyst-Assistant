
import { useCallback, useEffect, useMemo, useState } from "react";
import axios from "axios";
import ReactECharts from "echarts-for-react";
import {
  AlertTriangle,
  Activity,
  RefreshCw,
  Search,
  ShieldCheck,
  TrendingUp,
  XCircle,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000/api/anomaly/detect";

type Metric = "revenue" | "profit" | "quantity";

interface AnomalyRow {
  row_number: number;
  metric: Metric;
  column: string;
  value: number;
  type: "low" | "high";
  row_data: Record<string, unknown>;
}

interface AnomalyResponse {
  metric: Metric;
  column: string;
  method: string;
  multiplier: number;
  summary: {
    total_rows: number;
    valid_numeric_values: number;
    invalid_or_missing_values: number;
    anomalies_detected: number;
    low_anomalies: number;
    high_anomalies: number;
    anomaly_percentage: number;
    q1: number;
    q3: number;
    iqr: number;
    lower_bound: number;
    upper_bound: number;
  };
  anomalies: AnomalyRow[];
  returned_count: number;
  truncated: boolean;
  insight: string;
}

const formatNumber = (value: number) =>
  new Intl.NumberFormat("en-IN", {
    maximumFractionDigits: 2,
  }).format(value);

const formatMetric = (metric: Metric, value: number) => {
  if (metric === "revenue" || metric === "profit") {
    return `₹${formatNumber(value)}`;
  }
  return formatNumber(value);
};

const getOrderValue = (
  row: AnomalyRow,
  key: string,
): string => {
  const value = row.row_data[key];

  if (value === null || value === undefined || value === "") {
    return "—";
  }

  if (key.toLowerCase().includes("date")) {
    const date = new Date(String(value));
    if (!Number.isNaN(date.getTime())) {
      return date.toLocaleDateString("en-IN");
    }
  }

  return String(value);
};

export default function AnomalyDetection() {
  const [metric, setMetric] = useState<Metric>("revenue");
  const [multiplier, setMultiplier] = useState(1.5);
  const [data, setData] = useState<AnomalyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [anomalyType, setAnomalyType] = useState("all");

  const fetchAnomalies = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await axios.get<AnomalyResponse>(API_URL, {
        params: {
          metric,
          multiplier,
          limit: 500,
        },
      });

      setData(response.data);
    } catch (err: unknown) {
      setData(null);

      if (axios.isAxiosError(err)) {
        const detail = err.response?.data?.detail;
        setError(
          typeof detail === "string"
            ? detail
            : "Unable to load anomalies. Check that the backend is running and a dataset has been uploaded.",
        );
      } else {
        setError("An unexpected error occurred while loading anomalies.");
      }
    } finally {
      setLoading(false);
    }
  }, [metric, multiplier]);

  useEffect(() => {
    void fetchAnomalies();
  }, [fetchAnomalies]);

  const filteredAnomalies = useMemo(() => {
    if (!data) return [];

    const term = search.trim().toLowerCase();

    return data.anomalies.filter((row) => {
      const matchesType =
        anomalyType === "all" || row.type === anomalyType;

      const searchableText = [
        row.value,
        row.type,
        row.row_number,
        ...Object.values(row.row_data).map((value) =>
          String(value ?? ""),
        ),
      ]
        .join(" ")
        .toLowerCase();

      return matchesType && searchableText.includes(term);
    });
  }, [data, search, anomalyType]);

  const chartOption = useMemo(() => {
    if (!data) return {};

    const summary = data.summary;

    return {
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
      },
      legend: {
        bottom: 0,
        data: ["Low anomalies", "High anomalies", "Normal records"],
      },
      grid: {
        left: 18,
        right: 18,
        top: 25,
        bottom: 55,
        containLabel: true,
      },
      xAxis: {
        type: "category",
        data: ["Record analysis"],
        axisTick: { show: false },
      },
      yAxis: {
        type: "value",
        minInterval: 1,
      },
      series: [
        {
          name: "Low anomalies",
          type: "bar",
          stack: "records",
          data: [summary.low_anomalies],
          itemStyle: { color: "#EAB308", borderRadius: [0, 0, 0, 0] },
        },
        {
          name: "High anomalies",
          type: "bar",
          stack: "records",
          data: [summary.high_anomalies],
          itemStyle: { color: "#EF4444" },
        },
        {
          name: "Normal records",
          type: "bar",
          stack: "records",
          data: [
            Math.max(
              0,
              summary.valid_numeric_values -
                summary.anomalies_detected,
            ),
          ],
          itemStyle: { color: "#10B981", borderRadius: [4, 4, 0, 0] },
        },
      ],
    };
  }, [data]);

  const metricLabel =
    metric === "revenue"
      ? "Revenue"
      : metric === "profit"
        ? "Profit"
        : "Quantity";

  return (
    <div className="space-y-6 pb-8">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <div className="flex items-center gap-2">
            <Activity className="h-7 w-7 text-indigo-600" />
            <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
              Anomaly Detection
            </h1>
          </div>
          <p className="mt-2 text-sm text-gray-500 dark:text-gray-400">
            Identify unusual business transactions using statistical analysis.
          </p>
        </div>

        <button
          onClick={() => void fetchAnomalies()}
          disabled={loading}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <RefreshCw
            className={`h-4 w-4 ${loading ? "animate-spin" : ""}`}
          />
          Refresh analysis
        </button>
      </div>

      <section className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm dark:border-gray-700 dark:bg-gray-800">
        <div className="mb-4">
          <h2 className="font-semibold text-gray-900 dark:text-white">
            Analysis settings
          </h2>
          <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
            Select a metric and adjust how sensitive the IQR method should be.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          <div>
            <label
              htmlFor="metric"
              className="mb-2 block text-sm font-medium text-gray-700 dark:text-gray-300"
            >
              Business metric
            </label>
            <select
              id="metric"
              value={metric}
              onChange={(event) =>
                setMetric(event.target.value as Metric)
              }
              className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2.5 text-sm text-gray-900 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-200 dark:border-gray-600 dark:bg-gray-900 dark:text-white"
            >
              <option value="revenue">Revenue</option>
              <option value="profit">Profit</option>
              <option value="quantity">Quantity</option>
            </select>
          </div>

          <div>
            <div className="mb-2 flex items-center justify-between">
              <label
                htmlFor="multiplier"
                className="text-sm font-medium text-gray-700 dark:text-gray-300"
              >
                IQR sensitivity
              </label>
              <span className="rounded-md bg-indigo-50 px-2 py-1 text-sm font-semibold text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300">
                {multiplier.toFixed(1)}×
              </span>
            </div>
            <input
              id="multiplier"
              type="range"
              min="0.5"
              max="3"
              step="0.5"
              value={multiplier}
              onChange={(event) =>
                setMultiplier(Number(event.target.value))
              }
              className="w-full cursor-pointer accent-indigo-600"
            />
            <div className="mt-1 flex justify-between text-xs text-gray-500">
              <span>0.5× · More sensitive</span>
              <span>3.0× · Less sensitive</span>
            </div>
          </div>
        </div>
      </section>

      {loading && (
        <div className="rounded-xl border border-gray-200 bg-white p-10 text-center dark:border-gray-700 dark:bg-gray-800">
          <RefreshCw className="mx-auto h-8 w-8 animate-spin text-indigo-600" />
          <p className="mt-3 text-sm text-gray-600 dark:text-gray-300">
            Analyzing {metricLabel.toLowerCase()} data...
          </p>
        </div>
      )}

      {error && !loading && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-red-800 dark:border-red-900 dark:bg-red-950/30 dark:text-red-300"
        >
          <XCircle className="mt-0.5 h-5 w-5 shrink-0" />
          <div>
            <p className="font-semibold">Analysis could not be completed</p>
            <p className="mt-1 text-sm">{error}</p>
            <button
              onClick={() => void fetchAnomalies()}
              className="mt-3 text-sm font-semibold underline"
            >
              Try again
            </button>
          </div>
        </div>
      )}

      {data && !loading && !error && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              title="Records analyzed"
              value={formatNumber(data.summary.total_rows)}
              subtitle={`${formatNumber(data.summary.valid_numeric_values)} valid values`}
              icon={<Activity className="h-5 w-5" />}
              color="indigo"
            />
            <KpiCard
              title="Potential anomalies"
              value={formatNumber(data.summary.anomalies_detected)}
              subtitle={`${data.summary.anomaly_percentage}% of valid values`}
              icon={<AlertTriangle className="h-5 w-5" />}
              color="red"
            />
            <KpiCard
              title="High anomalies"
              value={formatNumber(data.summary.high_anomalies)}
              subtitle="Above the upper bound"
              icon={<TrendingUp className="h-5 w-5" />}
              color="orange"
            />
            <KpiCard
              title="Invalid or missing"
              value={formatNumber(data.summary.invalid_or_missing_values)}
              subtitle="Values excluded from IQR analysis"
              icon={<ShieldCheck className="h-5 w-5" />}
              color="green"
            />
          </div>

          <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
            <section className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm dark:border-gray-700 dark:bg-gray-800 xl:col-span-2">
              <h2 className="font-semibold text-gray-900 dark:text-white">
                Record distribution
              </h2>
              <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
                Flagged anomalies compared with other valid records.
              </p>
              <ReactECharts
                option={chartOption}
                style={{ height: 300, width: "100%" }}
                notMerge
                lazyUpdate
              />
            </section>

            <section className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm dark:border-gray-700 dark:bg-gray-800">
              <h2 className="font-semibold text-gray-900 dark:text-white">
                IQR thresholds
              </h2>
              <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
                {data.column} · Multiplier {data.multiplier}×
              </p>

              <div className="mt-5 space-y-4">
                <Threshold label="Q1" value={data.summary.q1} metric={metric} />
                <Threshold label="Q3" value={data.summary.q3} metric={metric} />
                <Threshold
                  label="IQR"
                  value={data.summary.iqr}
                  metric={metric}
                />
                <div className="border-t border-gray-200 pt-4 dark:border-gray-700">
                  <Threshold
                    label="Lower bound"
                    value={data.summary.lower_bound}
                    metric={metric}
                  />
                  <div className="mt-4">
                    <Threshold
                      label="Upper bound"
                      value={data.summary.upper_bound}
                      metric={metric}
                    />
                  </div>
                </div>
              </div>
            </section>
          </div>

          <section className="rounded-xl border border-indigo-100 bg-indigo-50 p-5 dark:border-indigo-900 dark:bg-indigo-950/30">
            <div className="flex items-start gap-3">
              <Activity className="mt-0.5 h-5 w-5 shrink-0 text-indigo-600 dark:text-indigo-400" />
              <div>
                <h2 className="font-semibold text-gray-900 dark:text-white">
                  Business insight
                </h2>
                <p className="mt-1 text-sm leading-6 text-gray-700 dark:text-gray-300">
                  {data.insight}
                </p>
                <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">
                  Statistical flags require business review; they do not
                  automatically indicate incorrect transactions.
                </p>
              </div>
            </div>
          </section>

          <section className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm dark:border-gray-700 dark:bg-gray-800">
            <div className="border-b border-gray-200 p-5 dark:border-gray-700">
              <div className="flex flex-col justify-between gap-3 md:flex-row md:items-center">
                <div>
                  <h2 className="font-semibold text-gray-900 dark:text-white">
                    Flagged transactions
                  </h2>
                  <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
                    {filteredAnomalies.length} displayed of{" "}
                    {data.summary.anomalies_detected} detected
                    {data.truncated ? " · Results limited by the API" : ""}
                  </p>
                </div>

                <div className="flex flex-col gap-2 sm:flex-row">
                  <div className="relative">
                    <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-400" />
                    <input
                      value={search}
                      onChange={(event) => setSearch(event.target.value)}
                      placeholder="Search transactions..."
                      aria-label="Search transactions"
                      className="w-full rounded-lg border border-gray-300 bg-white py-2 pl-9 pr-3 text-sm outline-none focus:border-indigo-500 sm:w-56 dark:border-gray-600 dark:bg-gray-900 dark:text-white"
                    />
                  </div>
                  <select
                    value={anomalyType}
                    onChange={(event) => setAnomalyType(event.target.value)}
                    aria-label="Filter anomaly type"
                    className="rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm dark:border-gray-600 dark:bg-gray-900 dark:text-white"
                  >
                    <option value="all">All types</option>
                    <option value="high">High anomalies</option>
                    <option value="low">Low anomalies</option>
                  </select>
                </div>
              </div>
            </div>

            {filteredAnomalies.length === 0 ? (
              <div className="p-10 text-center">
                <ShieldCheck className="mx-auto h-9 w-9 text-green-600" />
                <p className="mt-3 font-medium text-gray-900 dark:text-white">
                  {data.summary.anomalies_detected === 0
                    ? "No anomalies detected"
                    : "No matching transactions"}
                </p>
                <p className="mt-1 text-sm text-gray-500 dark:text-gray-400">
                  {data.summary.anomalies_detected === 0
                    ? "No values crossed the IQR thresholds for this metric."
                    : "Try changing your search or anomaly type filter."}
                </p>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-gray-200 text-left text-sm dark:divide-gray-700">
                  <thead className="bg-gray-50 text-xs uppercase text-gray-500 dark:bg-gray-900/50 dark:text-gray-400">
                    <tr>
                      <th className="px-5 py-3 font-medium">Order ID</th>
                      <th className="px-5 py-3 font-medium">Date</th>
                      <th className="px-5 py-3 font-medium">Product</th>
                      <th className="px-5 py-3 font-medium">Region</th>
                      <th className="px-5 py-3 text-right font-medium">
                        {metricLabel}
                      </th>
                      <th className="px-5 py-3 font-medium">Type</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-100 dark:divide-gray-700">
                    {filteredAnomalies.map((row) => (
                      <tr
                        key={`${row.row_number}-${row.value}`}
                        className="transition hover:bg-gray-50 dark:hover:bg-gray-700/30"
                      >
                        <td className="whitespace-nowrap px-5 py-3 font-medium text-gray-900 dark:text-white">
                          {getOrderValue(row, "Order ID")}
                        </td>
                        <td className="whitespace-nowrap px-5 py-3 text-gray-600 dark:text-gray-300">
                          {getOrderValue(row, "Order Date")}
                        </td>
                        <td className="px-5 py-3 text-gray-600 dark:text-gray-300">
                          {getOrderValue(row, "Product Name")}
                        </td>
                        <td className="px-5 py-3 text-gray-600 dark:text-gray-300">
                          {getOrderValue(row, "Region")}
                        </td>
                        <td className="whitespace-nowrap px-5 py-3 text-right font-semibold text-gray-900 dark:text-white">
                          {formatMetric(metric, row.value)}
                        </td>
                        <td className="whitespace-nowrap px-5 py-3">
                          <span
                            className={`inline-flex rounded-full px-2.5 py-1 text-xs font-semibold ${
                              row.type === "high"
                                ? "bg-red-100 text-red-700 dark:bg-red-950 dark:text-red-300"
                                : "bg-amber-100 text-amber-700 dark:bg-amber-950 dark:text-amber-300"
                            }`}
                          >
                            {row.type === "high" ? "High" : "Low"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

function KpiCard({
  title,
  value,
  subtitle,
  icon,
  color,
}: {
  title: string;
  value: string;
  subtitle: string;
  icon: React.ReactNode;
  color: "indigo" | "red" | "orange" | "green";
}) {
  const styles = {
    indigo: "bg-indigo-50 text-indigo-600 dark:bg-indigo-950 dark:text-indigo-300",
    red: "bg-red-50 text-red-600 dark:bg-red-950 dark:text-red-300",
    orange: "bg-orange-50 text-orange-600 dark:bg-orange-950 dark:text-orange-300",
    green: "bg-green-50 text-green-600 dark:bg-green-950 dark:text-green-300",
  };

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5 shadow-sm dark:border-gray-700 dark:bg-gray-800">
      <div className="flex items-center justify-between gap-3">
        <p className="text-sm text-gray-500 dark:text-gray-400">{title}</p>
        <div className={`rounded-lg p-2 ${styles[color]}`}>{icon}</div>
      </div>
      <p className="mt-3 text-2xl font-bold text-gray-900 dark:text-white">
        {value}
      </p>
      <p className="mt-1 text-xs text-gray-500 dark:text-gray-400">
        {subtitle}
      </p>
    </div>
  );
}

function Threshold({
  label,
  value,
  metric,
}: {
  label: string;
  value: number;
  metric: Metric;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-sm text-gray-500 dark:text-gray-400">
        {label}
      </span>
      <span className="text-sm font-semibold text-gray-900 dark:text-white">
        {formatMetric(metric, value)}
      </span>
    </div>
  );
}
