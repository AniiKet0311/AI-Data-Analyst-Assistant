
import { useCallback, useEffect, useState } from 'react'
import axios from 'axios'
import ReactECharts from 'echarts-for-react'
import {
  AlertCircle,
  BarChart3,
  CalendarDays,
  Database,
  Package,
  PieChart,
  RefreshCw,
  TrendingUp,
} from 'lucide-react'

interface RevenueItem {
  region: string
  revenue: number
}

interface ProductItem {
  product: string
  revenue: number
}

interface RevenueTrendItem {
  date: string
  revenue: number
}

interface AnalyticsResponse {
  filename: string
  rows: number
  columns: number
  total_revenue: number | null
  total_orders: number
  average_order_value: number | null
  revenue_available: boolean
  revenue_method: string
  revenue_by_region: RevenueItem[]
  top_products: ProductItem[]
  revenue_trend: RevenueTrendItem[]
  applied_filters?: {
    start_date: string | null
    end_date: string | null
    region: string | null
    product: string | null
  }
}

const API_URL = 'http://127.0.0.1:8000'

const numberFormatter = new Intl.NumberFormat('en-IN', {
  maximumFractionDigits: 2,
})

function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return 'N/A'
  }

  return numberFormatter.format(value)
}

function formatMonth(value: string): string {
  const parts = value.split('-')

  if (parts.length !== 2) return value

  const year = Number(parts[0])
  const month = Number(parts[1])

  if (!year || month < 1 || month > 12) return value

  return new Date(year, month - 1, 1).toLocaleDateString('en-IN', {
    month: 'short',
    year: '2-digit',
  })
}

function formatTooltip(value: number): string {
  return numberFormatter.format(value)
}

export default function Analytics() {
  const [data, setData] = useState<AnalyticsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadAnalytics = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const response = await axios.get<AnalyticsResponse>(
        `${API_URL}/api/datasets/analytics`,
      )

      setData(response.data)
    } catch (err: unknown) {
      setData(null)

      if (axios.isAxiosError(err)) {
        const detail = err.response?.data?.detail

        setError(
          typeof detail === 'string'
            ? detail
            : 'Unable to connect to the backend. Check that FastAPI is running and a dataset has been uploaded.',
        )
      } else {
        setError('An unexpected error occurred while loading analytics.')
      }
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadAnalytics()
  }, [loadAnalytics])

  const regions = data?.revenue_by_region ?? []
  const products = data?.top_products ?? []
  const trends = data?.revenue_trend ?? []

  const totalRegionalRevenue = regions.reduce(
    (total, item) => total + item.revenue,
    0,
  )

  const highestRevenueRegion = regions.length
    ? regions.reduce((highest, item) =>
        item.revenue > highest.revenue ? item : highest,
      )
    : null

  const highestRevenueProduct = products.length
    ? products.reduce((highest, item) =>
        item.revenue > highest.revenue ? item : highest,
      )
    : null

  const latestMonth = trends.length ? trends[trends.length - 1] : null

  const previousMonth =
    trends.length > 1 ? trends[trends.length - 2] : null

  const monthlyChange =
    latestMonth && previousMonth && previousMonth.revenue !== 0
      ? ((latestMonth.revenue - previousMonth.revenue) /
          Math.abs(previousMonth.revenue)) *
        100
      : null

  // -----------------------------------------------------
  // REVENUE BY REGION
  // -----------------------------------------------------

  const regionOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params: Array<{ name: string; value: number }>) => {
        const item = params[0]

        return item
          ? `<strong>${item.name}</strong><br/>Revenue: ${formatTooltip(Number(item.value))}`
          : ''
      },
    },
    grid: {
      left: 20,
      right: 25,
      bottom: 45,
      top: 25,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: regions.map((item) => item.region),
      axisLabel: {
        interval: 0,
        rotate: regions.length > 4 ? 20 : 0,
      },
      axisTick: { alignWithLabel: true },
    },
    yAxis: {
      type: 'value',
      name: 'Revenue',
      axisLabel: {
        formatter: (value: number) => numberFormatter.format(value),
      },
      splitLine: { lineStyle: { type: 'dashed', color: '#e2e8f0' } },
    },
    series: [
      {
        name: 'Revenue',
        type: 'bar',
        data: regions.map((item) => item.revenue),
        barMaxWidth: 52,
        itemStyle: {
          color: '#6366f1',
          borderRadius: [6, 6, 0, 0],
        },
        emphasis: { focus: 'series' },
      },
    ],
  }

  // -----------------------------------------------------
  // TOP PRODUCTS
  // -----------------------------------------------------

  const productOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params: Array<{ name: string; value: number }>) => {
        const item = params[0]

        return item
          ? `<strong>${item.name}</strong><br/>Revenue: ${formatTooltip(Number(item.value))}`
          : ''
      },
    },
    grid: {
      left: 20,
      right: 25,
      bottom: 95,
      top: 25,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: products.map((item) => item.product),
      axisLabel: {
        rotate: 35,
        interval: 0,
        width: 95,
        overflow: 'truncate',
      },
    },
    yAxis: {
      type: 'value',
      name: 'Revenue',
      axisLabel: {
        formatter: (value: number) => numberFormatter.format(value),
      },
      splitLine: { lineStyle: { type: 'dashed', color: '#e2e8f0' } },
    },
    series: [
      {
        name: 'Revenue',
        type: 'bar',
        data: products.map((item) => item.revenue),
        barMaxWidth: 38,
        itemStyle: {
          color: '#0d9488',
          borderRadius: [6, 6, 0, 0],
        },
        emphasis: { focus: 'series' },
      },
    ],
  }

  // -----------------------------------------------------
  // MONTHLY REVENUE TREND
  // -----------------------------------------------------

  const trendOption = {
    animationDuration: 800,
    tooltip: {
      trigger: 'axis',
      formatter: (
        params: Array<{
          axisValue: string
          value: number
        }>,
      ) => {
        const item = params[0]

        return item
          ? `<strong>${formatMonth(item.axisValue)}</strong><br/>Revenue: ${formatTooltip(Number(item.value))}`
          : ''
      },
    },
    grid: {
      left: 20,
      right: 25,
      bottom: 55,
      top: 30,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: trends.map((item) => item.date),
      axisLabel: {
        interval: trends.length > 12 ? 1 : 0,
        formatter: (value: string) => formatMonth(value),
      },
      axisLine: { lineStyle: { color: '#cbd5e1' } },
    },
    yAxis: {
      type: 'value',
      name: 'Revenue',
      axisLabel: {
        formatter: (value: number) => numberFormatter.format(value),
      },
      splitLine: { lineStyle: { type: 'dashed', color: '#e2e8f0' } },
    },
    dataZoom:
      trends.length > 18
        ? [
            {
              type: 'inside',
              start: 0,
              end: 100,
            },
          ]
        : [],
    series: [
      {
        name: 'Monthly Revenue',
        type: 'line',
        data: trends.map((item) => item.revenue),
        smooth: true,
        symbol: 'circle',
        symbolSize: 7,
        lineStyle: { width: 3, color: '#6366f1' },
        itemStyle: { color: '#6366f1' },
        areaStyle: { color: 'rgba(99, 102, 241, 0.12)' },
        emphasis: { focus: 'series' },
      },
    ],
  }

  // -----------------------------------------------------
  // REGIONAL REVENUE CONTRIBUTION
  // -----------------------------------------------------

  const contributionOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'item',
      formatter: (params: {
        name: string
        value: number
        percent: number
      }) =>
        `<strong>${params.name}</strong><br/>Revenue: ${formatTooltip(params.value)}<br/>Share: ${params.percent.toFixed(1)}%`,
    },
    legend: {
      bottom: 0,
      left: 'center',
      type: 'scroll',
    },
    series: [
      {
        name: 'Regional Contribution',
        type: 'pie',
        radius: ['42%', '70%'],
        center: ['50%', '43%'],
        avoidLabelOverlap: true,
        itemStyle: {
          borderRadius: 6,
          borderColor: '#ffffff',
          borderWidth: 3,
        },
        label: {
          show: true,
          formatter: '{b}\n{d}%',
          fontSize: 11,
        },
        emphasis: {
          label: {
            show: true,
            fontSize: 14,
            fontWeight: 'bold',
          },
        },
        data: regions.map((item) => ({
          name: item.region,
          value: item.revenue,
        })),
      },
    ],
  }

  const metrics = [
    {
      label: 'Total Revenue',
      value: formatNumber(data?.total_revenue),
      icon: TrendingUp,
      description: 'Calculated from available sales data',
    },
    {
      label: 'Total Orders',
      value: data ? formatNumber(data.total_orders) : '—',
      icon: Database,
      description: 'Unique order IDs when available; otherwise row count',
    },
    {
      label: 'Average Order Value',
      value: formatNumber(data?.average_order_value),
      icon: BarChart3,
      description: 'Total revenue divided by total orders',
    },
    {
      label: 'Dataset Rows',
      value: data ? formatNumber(data.rows) : '—',
      icon: Database,
      description: `${data?.columns ?? 0} columns in the dataset`,
    },
  ]

  return (
    <section className="space-y-6">
      {/* PAGE HEADER */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="text-sm text-slate-500">Workspace</p>
          <h1 className="mt-1 text-2xl font-bold text-slate-900">
            Analytics
          </h1>
          <p className="mt-2 text-sm text-slate-500">
            Explore revenue trends, regional contribution, orders, and product
            performance.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadAnalytics()}
          disabled={loading}
          className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshCw
            size={16}
            className={loading ? 'animate-spin' : ''}
          />
          Refresh
        </button>
      </div>

      {/* DATASET INFORMATION */}
      {data && (
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-600">
          <Database size={18} className="text-indigo-600" />
          <span>
            Current dataset: <strong>{data.filename}</strong>
          </span>
          <span className="text-slate-400">|</span>
          <span>{formatNumber(data.rows)} rows</span>
          <span className="text-slate-400">|</span>
          <span>{formatNumber(data.columns)} columns</span>
        </div>
      )}

      {/* ERROR MESSAGE */}
      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800"
        >
          <AlertCircle size={19} className="mt-0.5 shrink-0" />
          <div>
            <p className="font-semibold">Analytics not available</p>
            <p className="mt-1">{error}</p>
            <p className="mt-2">
              Open the Data Overview page, upload a dataset if needed, and
              return here to refresh.
            </p>
          </div>
        </div>
      )}

      {/* INITIAL LOADING */}
      {loading && !data && !error && (
        <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center text-slate-500">
          <RefreshCw size={24} className="mx-auto mb-3 animate-spin" />
          Loading analytics...
        </div>
      )}

      {data && (
        <>
          {!data.revenue_available && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
              Revenue could not be calculated. Add a revenue or sales column,
              or provide both quantity and unit-price columns. Order counts
              and dataset size are still available.
            </div>
          )}

          {data.revenue_available && (
            <p className="text-xs text-slate-500">
              Revenue method: {data.revenue_method}. Values use the dataset's
              units; no currency is assumed.
            </p>
          )}

          {/* KPI CARDS */}
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {metrics.map((metric) => {
              const Icon = metric.icon

              return (
                <article
                  key={metric.label}
                  className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition hover:-translate-y-0.5 hover:shadow-md"
                >
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-sm font-medium text-slate-500">
                      {metric.label}
                    </p>
                    <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                      <Icon size={19} />
                    </div>
                  </div>

                  <p className="mt-4 break-words text-2xl font-bold text-slate-900">
                    {metric.value}
                  </p>

                  <p className="mt-2 text-xs leading-5 text-slate-500">
                    {metric.description}
                  </p>
                </article>
              )
            })}
          </div>

          {/* QUICK BUSINESS INSIGHTS */}
          {data.revenue_available && (
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              <article className="rounded-2xl border border-slate-200 bg-white p-5">
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <TrendingUp size={17} className="text-emerald-600" />
                  Highest Revenue Region
                </div>
                <p className="mt-3 text-lg font-bold text-slate-900">
                  {highestRevenueRegion?.region ?? 'Not available'}
                </p>
                <p className="mt-1 text-sm text-slate-500">
                  Revenue: {formatNumber(highestRevenueRegion?.revenue)}
                </p>
                {highestRevenueRegion && totalRegionalRevenue > 0 && (
                  <p className="mt-2 text-xs text-slate-500">
                    {(
                      (highestRevenueRegion.revenue / totalRegionalRevenue) *
                      100
                    ).toFixed(1)}
                    % of regional revenue
                  </p>
                )}
              </article>

              <article className="rounded-2xl border border-slate-200 bg-white p-5">
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Package size={17} className="text-teal-600" />
                  Leading Product
                </div>
                <p className="mt-3 break-words text-lg font-bold text-slate-900">
                  {highestRevenueProduct?.product ?? 'Not available'}
                </p>
                <p className="mt-1 text-sm text-slate-500">
                  Revenue: {formatNumber(highestRevenueProduct?.revenue)}
                </p>
              </article>

              <article className="rounded-2xl border border-slate-200 bg-white p-5">
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <CalendarDays size={17} className="text-indigo-600" />
                  Latest Monthly Revenue
                </div>
                <p className="mt-3 text-lg font-bold text-slate-900">
                  {latestMonth ? formatNumber(latestMonth.revenue) : 'N/A'}
                </p>
                <p className="mt-1 text-sm text-slate-500">
                  {latestMonth ? formatMonth(latestMonth.date) : 'No date trend'}
                </p>
                {monthlyChange !== null && (
                  <p
                    className={`mt-2 text-xs font-semibold ${
                      monthlyChange >= 0
                        ? 'text-emerald-700'
                        : 'text-rose-700'
                    }`}
                  >
                    {monthlyChange >= 0 ? '+' : ''}
                    {monthlyChange.toFixed(1)}% compared with previous month
                  </p>
                )}
              </article>
            </div>
          )}

          {/* MONTHLY REVENUE TREND */}
          <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="font-semibold text-slate-900">
                  Monthly Revenue Trend
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Track revenue changes over time. Hover over a point to see
                  its value.
                </p>
              </div>
              <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                <TrendingUp size={20} />
              </div>
            </div>

            {data.revenue_available && trends.length > 0 ? (
              <ReactECharts
                option={trendOption}
                style={{ height: 360, width: '100%' }}
                notMerge
                lazyUpdate
                opts={{ renderer: 'canvas' }}
              />
            ) : (
              <div className="flex h-72 items-center justify-center px-4 text-center text-sm text-slate-500">
                {!data.revenue_available
                  ? 'Revenue data is required for this chart.'
                  : 'No recognized date column or valid monthly revenue data was found.'}
              </div>
            )}
          </article>

          {/* REGION CHARTS */}
          <div className="grid gap-6 xl:grid-cols-2">
            <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h2 className="font-semibold text-slate-900">
                    Revenue by Region
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    Compare revenue generated by each region.
                  </p>
                </div>
                <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                  <BarChart3 size={20} />
                </div>
              </div>

              {data.revenue_available && regions.length > 0 ? (
                <ReactECharts
                  option={regionOption}
                  style={{ height: 320, width: '100%' }}
                  notMerge
                  lazyUpdate
                />
              ) : (
                <div className="flex h-72 items-center justify-center text-center text-sm text-slate-500">
                  {data.revenue_available
                    ? 'No recognized region column was found in this dataset.'
                    : 'Revenue data is required for this chart.'}
                </div>
              )}
            </article>

            <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h2 className="font-semibold text-slate-900">
                    Regional Revenue Contribution
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    Understand each region's share of regional revenue.
                  </p>
                </div>
                <div className="rounded-xl bg-violet-50 p-2 text-violet-600">
                  <PieChart size={20} />
                </div>
              </div>

              {data.revenue_available &&
              regions.length > 0 &&
              totalRegionalRevenue > 0 ? (
                <ReactECharts
                  option={contributionOption}
                  style={{ height: 320, width: '100%' }}
                  notMerge
                  lazyUpdate
                />
              ) : (
                <div className="flex h-72 items-center justify-center text-center text-sm text-slate-500">
                  {data.revenue_available
                    ? 'Regional revenue contribution is unavailable for this dataset.'
                    : 'Revenue data is required for this chart.'}
                </div>
              )}
            </article>
          </div>

          {/* TOP PRODUCTS */}
          <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="font-semibold text-slate-900">
                  Top Products by Revenue
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Compare the highest-revenue products returned by the API.
                </p>
              </div>
              <div className="rounded-xl bg-teal-50 p-2 text-teal-700">
                <Package size={20} />
              </div>
            </div>

            {data.revenue_available && products.length > 0 ? (
              <ReactECharts
                option={productOption}
                style={{ height: 370, width: '100%' }}
                notMerge
                lazyUpdate
              />
            ) : (
              <div className="flex h-72 items-center justify-center text-center text-sm text-slate-500">
                {data.revenue_available
                  ? 'No recognized product column was found in this dataset.'
                  : 'Revenue data is required for this chart.'}
              </div>
            )}
          </article>

          {/* TOP PRODUCT SUMMARY */}
          {data.revenue_available && products.length > 0 && (
            <article className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
              <div className="border-b border-slate-100 px-6 py-4">
                <h2 className="font-semibold text-slate-900">
                  Product Revenue Breakdown
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Revenue ranking for the products returned by the API.
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-6 py-3 font-semibold">Rank</th>
                      <th className="px-6 py-3 font-semibold">Product</th>
                      <th className="px-6 py-3 text-right font-semibold">
                        Revenue
                      </th>
                      <th className="px-6 py-3 text-right font-semibold">
                        Share of Total
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {products.map((item, index) => (
                      <tr
                        key={item.product}
                        className="transition hover:bg-slate-50"
                      >
                        <td className="px-6 py-3 font-medium text-slate-500">
                          {index + 1}
                        </td>
                        <td className="px-6 py-3 font-medium text-slate-900">
                          {item.product}
                        </td>
                        <td className="px-6 py-3 text-right font-semibold text-slate-900">
                          {formatNumber(item.revenue)}
                        </td>
                        <td className="px-6 py-3 text-right text-slate-600">
                          {data.total_revenue !== null &&
                          data.total_revenue > 0
                            ? `${((item.revenue / data.total_revenue) * 100).toFixed(2)}%`
                            : 'N/A'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          )}
        </>
      )}
    </section>
  )
}
