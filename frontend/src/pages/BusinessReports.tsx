
import { useCallback, useEffect, useMemo, useState } from 'react'
import axios from 'axios'
import ReactECharts from 'echarts-for-react'
import {
  AlertCircle,
  BarChart3,
  CalendarDays,
  CheckCircle2,
  Database,
  FileBarChart,
  FileSpreadsheet,
  FileText,
  Lightbulb,
  Package,
  RefreshCw,
  TrendingUp,
} from 'lucide-react'

interface PerformanceItem {
  region?: string
  product?: string
  value: number | null
}

interface RevenueTrendItem {
  month: string
  revenue: number | null
}

interface ProfitTrendItem {
  month: string
  profit: number | null
}

interface AppliedFilters {
  start_date: string | null
  end_date: string | null
  region: string | null
  product: string | null
}

interface BusinessReport {
  filename: string | null
  generated_at: string
  rows: number
  columns: number
  total_revenue: number | null
  total_profit: number | null
  total_orders: number
  average_order_value: number | null
  profit_margin: number | null
  total_quantity: number | null
  revenue_available: boolean
  profit_available: boolean
  quantity_available: boolean
  revenue_method: string | null
  profit_column: string | null
  revenue_by_region: PerformanceItem[]
  profit_by_region: PerformanceItem[]
  revenue_by_product: PerformanceItem[]
  profit_by_product: PerformanceItem[]
  quantity_by_product: PerformanceItem[]
  revenue_trend: RevenueTrendItem[]
  profit_trend: ProfitTrendItem[]
  insights: string[]
  recommendations: string[]
  applied_filters: AppliedFilters
}

interface FilterOptions {
  filename: string | null
  date_column: string | null
  region_column: string | null
  product_column: string | null
  regions: string[]
  products: string[]
  date_min: string | null
  date_max: string | null
}

interface ReportFilters {
  start_date: string
  end_date: string
  region: string
  product: string
}

type ExportFormat = 'pdf' | 'excel'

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
    year: 'numeric',
  })
}

function formatDateTime(value: string): string {
  const parsed = new Date(value)

  if (Number.isNaN(parsed.getTime())) return value

  return parsed.toLocaleString('en-IN', {
    dateStyle: 'medium',
    timeStyle: 'short',
  })
}

function getErrorMessage(error: unknown, fallback: string): string {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail

    if (typeof detail === 'string') return detail

    if (error.response?.status === 404) {
      return 'No dataset is currently available. Upload a CSV or Excel file from Data Overview first.'
    }

    if (error.response?.status === 400) {
      return 'The selected filters could not produce a report. Check the date range and filter selections.'
    }
  }

  return fallback
}

function mergeTrendMonths(
  revenue: RevenueTrendItem[],
  profit: ProfitTrendItem[],
) {
  const months = Array.from(
    new Set([
      ...revenue.map((item) => item.month),
      ...profit.map((item) => item.month),
    ]),
  ).sort()

  const revenueMap = new Map(
    revenue.map((item) => [item.month, item.revenue]),
  )

  const profitMap = new Map(
    profit.map((item) => [item.month, item.profit]),
  )

  return {
    months,
    revenue: months.map((month) => revenueMap.get(month) ?? null),
    profit: months.map((month) => profitMap.get(month) ?? null),
  }
}

export default function BusinessReports() {
  const [report, setReport] = useState<BusinessReport | null>(null)
  const [filterOptions, setFilterOptions] = useState<FilterOptions | null>(null)
  const [filters, setFilters] = useState<ReportFilters>({
    start_date: '',
    end_date: '',
    region: '',
    product: '',
  })

  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [exporting, setExporting] = useState<ExportFormat | null>(null)

  const requestParams = useMemo(
    () => ({
      ...(filters.start_date && { start_date: filters.start_date }),
      ...(filters.end_date && { end_date: filters.end_date }),
      ...(filters.region && { region: filters.region }),
      ...(filters.product && { product: filters.product }),
    }),
    [filters],
  )

  const loadFilterOptions = useCallback(async () => {
    try {
      const response = await axios.get<FilterOptions>(
        `${API_URL}/api/datasets/filters`,
      )

      setFilterOptions(response.data)
    } catch {
      setFilterOptions(null)
    }
  }, [])

  const loadReport = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const response = await axios.get<BusinessReport>(
        `${API_URL}/api/reports/summary`,
        { params: requestParams },
      )

      setReport(response.data)
    } catch (err: unknown) {
      setReport(null)
      setError(
        getErrorMessage(
          err,
          'Unable to generate the business report. Check that the backend is running.',
        ),
      )
    } finally {
      setLoading(false)
    }
  }, [requestParams])

  useEffect(() => {
    void loadFilterOptions()
  }, [loadFilterOptions])

  useEffect(() => {
    void loadReport()
  }, [loadReport])

  const updateFilter = (key: keyof ReportFilters, value: string) => {
    setFilters((current) => ({
      ...current,
      [key]: value,
    }))
  }

  const resetFilters = () => {
    setFilters({
      start_date: '',
      end_date: '',
      region: '',
      product: '',
    })
  }

  const exportReport = async (format: ExportFormat) => {
    setExporting(format)
    setError('')

    try {
      const response = await axios.get(
        `${API_URL}/api/reports/export/${format}`,
        {
          params: requestParams,
          responseType: 'blob',
        },
      )

      const mimeType =
        format === 'pdf'
          ? 'application/pdf'
          : 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'

      const blob = new Blob([response.data], { type: mimeType })
      const downloadUrl = window.URL.createObjectURL(blob)
      const link = document.createElement('a')

      link.href = downloadUrl
      link.download =
        format === 'pdf'
          ? 'InsightAI_Business_Report.pdf'
          : 'InsightAI_Business_Report.xlsx'

      document.body.appendChild(link)
      link.click()
      link.remove()

      window.URL.revokeObjectURL(downloadUrl)
    } catch {
      setError(
        `Unable to export the ${format.toUpperCase()} report. Please try again.`,
      )
    } finally {
      setExporting(null)
    }
  }

  const trendData = useMemo(
    () =>
      mergeTrendMonths(
        report?.revenue_trend ?? [],
        report?.profit_trend ?? [],
      ),
    [report],
  )

  const revenueTrendOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
    },
    legend: {
      top: 0,
      right: 10,
    },
    grid: {
      left: 25,
      right: 25,
      bottom: 55,
      top: 45,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: trendData.months,
      axisLabel: {
        interval: trendData.months.length > 12 ? 1 : 0,
        formatter: (value: string) => formatMonth(value),
      },
    },
    yAxis: {
      type: 'value',
      axisLabel: {
        formatter: (value: number) => numberFormatter.format(value),
      },
      splitLine: {
        lineStyle: { type: 'dashed', color: '#e2e8f0' },
      },
    },
    dataZoom:
      trendData.months.length > 18
        ? [{ type: 'inside', start: 0, end: 100 }]
        : [],
    series: [
      ...(report?.revenue_available
        ? [
            {
              name: 'Revenue',
              type: 'line',
              smooth: true,
              connectNulls: false,
              data: trendData.revenue,
              symbolSize: 7,
              lineStyle: { width: 3, color: '#6366f1' },
              itemStyle: { color: '#6366f1' },
              areaStyle: { color: 'rgba(99, 102, 241, 0.10)' },
            },
          ]
        : []),
      ...(report?.profit_available
        ? [
            {
              name: 'Profit',
              type: 'line',
              smooth: true,
              connectNulls: false,
              data: trendData.profit,
              symbolSize: 7,
              lineStyle: { width: 3, color: '#0d9488' },
              itemStyle: { color: '#0d9488' },
            },
          ]
        : []),
    ],
  }

  const regionChartOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
    },
    grid: {
      left: 25,
      right: 25,
      bottom: 65,
      top: 25,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: (report?.revenue_by_region ?? []).map(
        (item) => item.region ?? 'Unknown',
      ),
      axisLabel: {
        interval: 0,
        rotate: (report?.revenue_by_region.length ?? 0) > 4 ? 25 : 0,
      },
    },
    yAxis: {
      type: 'value',
      axisLabel: {
        formatter: (value: number) => numberFormatter.format(value),
      },
      splitLine: {
        lineStyle: { type: 'dashed', color: '#e2e8f0' },
      },
    },
    series: [
      {
        name: 'Revenue',
        type: 'bar',
        data: (report?.revenue_by_region ?? []).map(
          (item) => item.value ?? 0,
        ),
        barMaxWidth: 48,
        itemStyle: {
          color: '#6366f1',
          borderRadius: [6, 6, 0, 0],
        },
      },
    ],
  }

  const productChartOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
    },
    grid: {
      left: 25,
      right: 25,
      bottom: 100,
      top: 25,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: (report?.revenue_by_product ?? []).map(
        (item) => item.product ?? 'Unknown',
      ),
      axisLabel: {
        interval: 0,
        rotate: 35,
        width: 100,
        overflow: 'truncate',
      },
    },
    yAxis: {
      type: 'value',
      axisLabel: {
        formatter: (value: number) => numberFormatter.format(value),
      },
      splitLine: {
        lineStyle: { type: 'dashed', color: '#e2e8f0' },
      },
    },
    series: [
      {
        name: 'Revenue',
        type: 'bar',
        data: (report?.revenue_by_product ?? []).map(
          (item) => item.value ?? 0,
        ),
        barMaxWidth: 38,
        itemStyle: {
          color: '#0d9488',
          borderRadius: [6, 6, 0, 0],
        },
      },
    ],
  }

  const metrics = [
    {
      label: 'Total Revenue',
      value: formatNumber(report?.total_revenue),
      description: 'Revenue generated in the selected period',
      icon: TrendingUp,
      color: 'bg-indigo-50 text-indigo-600',
    },
    {
      label: 'Total Profit',
      value: formatNumber(report?.total_profit),
      description: 'Profit calculated from available data',
      icon: BarChart3,
      color: 'bg-emerald-50 text-emerald-600',
    },
    {
      label: 'Total Orders',
      value: report ? formatNumber(report.total_orders) : 'N/A',
      description: 'Unique orders or available dataset rows',
      icon: Database,
      color: 'bg-sky-50 text-sky-600',
    },
    {
      label: 'Profit Margin',
      value:
        report?.profit_margin !== null &&
        report?.profit_margin !== undefined
          ? `${formatNumber(report.profit_margin)}%`
          : 'N/A',
      description: 'Profit as a percentage of revenue',
      icon: TrendingUp,
      color: 'bg-violet-50 text-violet-600',
    },
    {
      label: 'Average Order Value',
      value: formatNumber(report?.average_order_value),
      description: 'Average revenue per order',
      icon: FileBarChart,
      color: 'bg-amber-50 text-amber-600',
    },
    {
      label: 'Total Quantity',
      value: formatNumber(report?.total_quantity),
      description: 'Total units sold when quantity is available',
      icon: Package,
      color: 'bg-teal-50 text-teal-600',
    },
  ]

  const hasRegionData =
    (report?.revenue_by_region.length ?? 0) > 0 ||
    (report?.profit_by_region.length ?? 0) > 0

  const hasProductData =
    (report?.revenue_by_product.length ?? 0) > 0 ||
    (report?.profit_by_product.length ?? 0) > 0 ||
    (report?.quantity_by_product.length ?? 0) > 0

  const regionRows = useMemo(() => {
    const names = new Set([
      ...(report?.revenue_by_region ?? []).map(
        (item) => item.region ?? 'Unknown',
      ),
      ...(report?.profit_by_region ?? []).map(
        (item) => item.region ?? 'Unknown',
      ),
    ])

    const revenueMap = new Map(
      (report?.revenue_by_region ?? []).map((item) => [
        item.region ?? 'Unknown',
        item.value,
      ]),
    )

    const profitMap = new Map(
      (report?.profit_by_region ?? []).map((item) => [
        item.region ?? 'Unknown',
        item.value,
      ]),
    )

    return Array.from(names).map((name) => ({
      name,
      revenue: revenueMap.get(name) ?? null,
      profit: profitMap.get(name) ?? null,
    }))
  }, [report])

  const productRows = useMemo(() => {
    const names = new Set([
      ...(report?.revenue_by_product ?? []).map(
        (item) => item.product ?? 'Unknown',
      ),
      ...(report?.profit_by_product ?? []).map(
        (item) => item.product ?? 'Unknown',
      ),
      ...(report?.quantity_by_product ?? []).map(
        (item) => item.product ?? 'Unknown',
      ),
    ])

    const revenueMap = new Map(
      (report?.revenue_by_product ?? []).map((item) => [
        item.product ?? 'Unknown',
        item.value,
      ]),
    )

    const profitMap = new Map(
      (report?.profit_by_product ?? []).map((item) => [
        item.product ?? 'Unknown',
        item.value,
      ]),
    )

    const quantityMap = new Map(
      (report?.quantity_by_product ?? []).map((item) => [
        item.product ?? 'Unknown',
        item.value,
      ]),
    )

    return Array.from(names).map((name) => ({
      name,
      revenue: revenueMap.get(name) ?? null,
      profit: profitMap.get(name) ?? null,
      quantity: quantityMap.get(name) ?? null,
    }))
  }, [report])

  return (
    <section className="space-y-6">
      {/* PAGE HEADER */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="text-sm text-slate-500">Workspace</p>
          <h1 className="mt-1 text-2xl font-bold text-slate-900">
            Business Reports
          </h1>
          <p className="mt-2 text-sm text-slate-500">
            Generate business performance summaries, discover insights, and
            export professional reports.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadReport()}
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
      {report && (
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm text-slate-600">
          <Database size={18} className="text-indigo-600" />
          <span>
            Current dataset: <strong>{report.filename ?? 'Uploaded dataset'}</strong>
          </span>
          <span className="text-slate-400">|</span>
          <span>{formatNumber(report.rows)} rows</span>
          <span className="text-slate-400">|</span>
          <span>{formatNumber(report.columns)} columns</span>
          <span className="text-slate-400">|</span>
          <span>Generated: {formatDateTime(report.generated_at)}</span>
        </div>
      )}

      {/* FILTERS */}
      <article className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-semibold text-slate-900">Report Filters</h2>
            <p className="mt-1 text-sm text-slate-500">
              Select a date range, region, or product to refine the report.
            </p>
          </div>
          <CalendarDays size={21} className="text-indigo-600" />
        </div>

        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-600">
              Start Date
            </span>
            <input
              type="date"
              value={filters.start_date}
              min={filterOptions?.date_min ?? undefined}
              max={filters.end_date || filterOptions?.date_max || undefined}
              onChange={(event) =>
                updateFilter('start_date', event.target.value)
              }
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-700 outline-none transition focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
            />
          </label>

          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-600">
              End Date
            </span>
            <input
              type="date"
              value={filters.end_date}
              min={filters.start_date || filterOptions?.date_min || undefined}
              max={filterOptions?.date_max ?? undefined}
              onChange={(event) =>
                updateFilter('end_date', event.target.value)
              }
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-700 outline-none transition focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
            />
          </label>

          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-600">
              Region
            </span>
            <select
              value={filters.region}
              onChange={(event) => updateFilter('region', event.target.value)}
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-700 outline-none transition focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
            >
              <option value="">All Regions</option>
              {(filterOptions?.regions ?? []).map((region) => (
                <option key={region} value={region}>
                  {region}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-600">
              Product
            </span>
            <select
              value={filters.product}
              onChange={(event) => updateFilter('product', event.target.value)}
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-700 outline-none transition focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
            >
              <option value="">All Products</option>
              {(filterOptions?.products ?? []).map((product) => (
                <option key={product} value={product}>
                  {product}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => void loadReport()}
            disabled={loading}
            className="flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <FileBarChart size={16} />
            Apply Filters
          </button>

          <button
            type="button"
            onClick={resetFilters}
            disabled={loading}
            className="rounded-xl border border-slate-200 bg-white px-5 py-2.5 text-sm font-semibold text-slate-600 transition hover:bg-slate-50 disabled:opacity-50"
          >
            Reset Filters
          </button>

          <p className="text-xs text-slate-500">
            Changes are applied when you select Apply Filters.
          </p>
        </div>
      </article>

      {/* ERROR MESSAGE */}
      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800"
        >
          <AlertCircle size={19} className="mt-0.5 shrink-0" />
          <div>
            <p className="font-semibold">Report not available</p>
            <p className="mt-1">{error}</p>
            <p className="mt-2">
              Open Data Overview to upload a dataset, then return here and
              refresh the report.
            </p>
          </div>
        </div>
      )}

      {/* INITIAL LOADING */}
      {loading && !report && !error && (
        <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center text-slate-500">
          <RefreshCw size={25} className="mx-auto mb-3 animate-spin" />
          Generating your business report...
        </div>
      )}

      {report && (
        <>
          {/* DATA AVAILABILITY */}
          {(!report.revenue_available || !report.profit_available) && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
              <p className="font-semibold">Some business metrics are unavailable</p>
              <p className="mt-1">
                {!report.revenue_available &&
                  'Revenue could not be calculated from the available columns. '}
                {!report.profit_available &&
                  'Profit data is not available in this dataset. '}
                Other recognized metrics are still shown where possible.
              </p>
            </div>
          )}

          {/* KPI CARDS */}
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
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
                    <div className={`rounded-xl p-2 ${metric.color}`}>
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

          <p className="text-xs text-slate-500">
            Revenue method: {report.revenue_method ?? 'Not available'}.
            Values retain the units used in the uploaded dataset; no currency
            is assumed.
          </p>

          {/* REVENUE AND PROFIT TREND */}
          <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="font-semibold text-slate-900">
                  Monthly Business Performance
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Compare revenue and profit trends over time.
                </p>
              </div>
              <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                <TrendingUp size={20} />
              </div>
            </div>

            {trendData.months.length > 0 &&
            (report.revenue_available || report.profit_available) ? (
              <ReactECharts
                option={revenueTrendOption}
                style={{ height: 360, width: '100%' }}
                notMerge
                lazyUpdate
              />
            ) : (
              <div className="flex h-72 items-center justify-center px-4 text-center text-sm text-slate-500">
                No valid date-based revenue or profit trend is available.
              </div>
            )}
          </article>

          {/* REGIONAL AND PRODUCT CHARTS */}
          <div className="grid gap-6 xl:grid-cols-2">
            <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="mb-3 flex items-start justify-between gap-3">
                <div>
                  <h2 className="font-semibold text-slate-900">
                    Revenue by Region
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    Compare revenue generated across regions.
                  </p>
                </div>
                <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                  <BarChart3 size={20} />
                </div>
              </div>

              {report.revenue_available &&
              report.revenue_by_region.length > 0 ? (
                <ReactECharts
                  option={regionChartOption}
                  style={{ height: 320, width: '100%' }}
                  notMerge
                  lazyUpdate
                />
              ) : (
                <div className="flex h-72 items-center justify-center text-center text-sm text-slate-500">
                  Regional revenue data is not available.
                </div>
              )}
            </article>

            <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="mb-3 flex items-start justify-between gap-3">
                <div>
                  <h2 className="font-semibold text-slate-900">
                    Top Products by Revenue
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    Compare the highest-revenue products.
                  </p>
                </div>
                <div className="rounded-xl bg-teal-50 p-2 text-teal-700">
                  <Package size={20} />
                </div>
              </div>

              {report.revenue_available &&
              report.revenue_by_product.length > 0 ? (
                <ReactECharts
                  option={productChartOption}
                  style={{ height: 320, width: '100%' }}
                  notMerge
                  lazyUpdate
                />
              ) : (
                <div className="flex h-72 items-center justify-center text-center text-sm text-slate-500">
                  Product revenue data is not available.
                </div>
              )}
            </article>
          </div>

          {/* REGIONAL PERFORMANCE TABLE */}
          {hasRegionData && (
            <article className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
              <div className="border-b border-slate-100 px-6 py-4">
                <h2 className="font-semibold text-slate-900">
                  Regional Performance
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Revenue and profit breakdown for each region.
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-6 py-3 font-semibold">Region</th>
                      <th className="px-6 py-3 text-right font-semibold">
                        Revenue
                      </th>
                      <th className="px-6 py-3 text-right font-semibold">
                        Profit
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {regionRows.map((item) => (
                      <tr
                        key={item.name}
                        className="transition hover:bg-slate-50"
                      >
                        <td className="px-6 py-3 font-medium text-slate-900">
                          {item.name}
                        </td>
                        <td className="px-6 py-3 text-right font-medium text-slate-700">
                          {formatNumber(item.revenue)}
                        </td>
                        <td className="px-6 py-3 text-right font-medium text-slate-700">
                          {formatNumber(item.profit)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          )}

          {/* PRODUCT PERFORMANCE TABLE */}
          {hasProductData && (
            <article className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
              <div className="border-b border-slate-100 px-6 py-4">
                <h2 className="font-semibold text-slate-900">
                  Product Performance
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Revenue, profit, and quantity breakdown for the top products.
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
                    <tr>
                      <th className="px-6 py-3 font-semibold">Product</th>
                      <th className="px-6 py-3 text-right font-semibold">
                        Revenue
                      </th>
                      <th className="px-6 py-3 text-right font-semibold">
                        Profit
                      </th>
                      <th className="px-6 py-3 text-right font-semibold">
                        Quantity
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {productRows.map((item) => (
                      <tr
                        key={item.name}
                        className="transition hover:bg-slate-50"
                      >
                        <td className="px-6 py-3 font-medium text-slate-900">
                          {item.name}
                        </td>
                        <td className="px-6 py-3 text-right text-slate-700">
                          {formatNumber(item.revenue)}
                        </td>
                        <td className="px-6 py-3 text-right text-slate-700">
                          {formatNumber(item.profit)}
                        </td>
                        <td className="px-6 py-3 text-right text-slate-700">
                          {formatNumber(item.quantity)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          )}

          {/* BUSINESS INSIGHTS */}
          <div className="grid gap-6 xl:grid-cols-2">
            <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="mb-4 flex items-center gap-3">
                <div className="rounded-xl bg-sky-50 p-2 text-sky-700">
                  <Lightbulb size={20} />
                </div>
                <div>
                  <h2 className="font-semibold text-slate-900">
                    Key Business Insights
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    Findings generated from the selected dataset.
                  </p>
                </div>
              </div>

              {report.insights.length > 0 ? (
                <ul className="space-y-3">
                  {report.insights.map((insight, index) => (
                    <li
                      key={`${index}-${insight}`}
                      className="flex items-start gap-3 rounded-xl bg-slate-50 p-3 text-sm leading-6 text-slate-700"
                    >
                      <CheckCircle2
                        size={18}
                        className="mt-1 shrink-0 text-emerald-600"
                      />
                      <span>{insight}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-slate-500">
                  No business insights are available.
                </p>
              )}
            </article>

            <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
              <div className="mb-4 flex items-center gap-3">
                <div className="rounded-xl bg-amber-50 p-2 text-amber-700">
                  <Lightbulb size={20} />
                </div>
                <div>
                  <h2 className="font-semibold text-slate-900">
                    Recommendations
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    Suggested actions based on business performance.
                  </p>
                </div>
              </div>

              {report.recommendations.length > 0 ? (
                <ul className="space-y-3">
                  {report.recommendations.map((recommendation, index) => (
                    <li
                      key={`${index}-${recommendation}`}
                      className="flex items-start gap-3 rounded-xl bg-slate-50 p-3 text-sm leading-6 text-slate-700"
                    >
                      <TrendingUp
                        size={18}
                        className="mt-1 shrink-0 text-indigo-600"
                      />
                      <span>{recommendation}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-slate-500">
                  No recommendations are available.
                </p>
              )}
            </article>
          </div>

          {/* EXPORT REPORT */}
          <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="font-semibold text-slate-900">
                  Export Business Report
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Download the report using the currently applied filters.
                </p>
              </div>

              <div className="flex flex-wrap gap-3">
                <button
                  type="button"
                  onClick={() => void exportReport('pdf')}
                  disabled={exporting !== null || loading}
                  className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm font-semibold text-rose-700 transition hover:bg-rose-100 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {exporting === 'pdf' ? (
                    <RefreshCw size={17} className="animate-spin" />
                  ) : (
                    <FileText size={17} />
                  )}
                  {exporting === 'pdf' ? 'Preparing PDF...' : 'Export PDF'}
                </button>

                <button
                  type="button"
                  onClick={() => void exportReport('excel')}
                  disabled={exporting !== null || loading}
                  className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm font-semibold text-emerald-700 transition hover:bg-emerald-100 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {exporting === 'excel' ? (
                    <RefreshCw size={17} className="animate-spin" />
                  ) : (
                    <FileSpreadsheet size={17} />
                  )}
                  {exporting === 'excel'
                    ? 'Preparing Excel...'
                    : 'Export Excel'}
                </button>
              </div>
            </div>
          </article>
        </>
      )}
    </section>
  )
}
