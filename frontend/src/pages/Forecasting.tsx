import { useCallback, useEffect, useState } from 'react'
import axios from 'axios'
import ReactECharts from 'echarts-for-react'
import {
  AlertCircle,
  CalendarDays,
  ChartNoAxesCombined,
  CheckCircle2,
  Database,
  Download,
  RefreshCw,
  SlidersHorizontal,
  Target,
  TrendingUp,
  Wallet,
} from 'lucide-react'

const API_URL = 'http://127.0.0.1:8000'

type MissingDatePolicy =
  | 'auto'
  | 'interpolate'
  | 'zero'
  | 'forward_fill'

type ForecastMode = 'dataset_end' | 'current_date'
type Aggregation = 'sum' | 'mean' | 'max'

interface HistoryPoint {
  date: string
  value?: number
  revenue?: number
}

interface ForecastPoint {
  date: string
  predicted_value?: number
  predicted_revenue?: number
}

interface ModelComparison {
  linear_trend_mae: number | null
  recent_average_mae: number | null
  validation_windows: number
  validation_days: number
}

interface DataQuality {
  calendar_days: number
  days_with_transactions?: number
  days_without_transactions: number
  missing_date_percentage: number
  warning: string | null
  available_date_columns?: string[]
  available_metric_columns?: string[]
}

interface ForecastResponse {
  filename: string
  date_column: string
  metric_column?: string
  metric_label?: string
  metric_method?: string
  revenue_method?: string
  metric_unit?: string
  metric_aggregation?: Aggregation

  start_date?: string
  end_date?: string
  historical_days: number
  transaction_days?: number
  missing_calendar_days?: number
  forecast_periods: number

  forecast_mode?: ForecastMode
  forecast_origin_date?: string
  forecast_gap_days?: number
  model_forecast_horizon?: number
  forecast_mode_warning?: string | null

  actual_recorded_total?: number | null
  model_input_total?: number | null
  model_input_average_daily?: number | null

  historical_total?: number | null
  historical_average_daily?: number | null
  forecast_total?: number | null
  forecast_average_daily?: number | null

  historical_total_revenue?: number | null
  historical_average_daily_revenue?: number | null
  forecast_total_revenue?: number | null
  forecast_average_daily_revenue?: number | null

  growth_percent: number | null
  model: string
  validation_mae?: number | null
  model_comparison?: ModelComparison

  history: HistoryPoint[]
  forecast: ForecastPoint[]

  missing_date_policy?: MissingDatePolicy
  requested_missing_date_policy?: MissingDatePolicy
  policy_selection_reason?: string
  missing_date_assumption?: string
  data_quality?: DataQuality

  available_date_columns?: string[]
  available_metric_columns?: string[]
}

function formatNumber(value: number): string {
  return new Intl.NumberFormat('en-IN', {
    maximumFractionDigits: 2,
  }).format(value)
}

function formatDate(value: string): string {
  const date = new Date(`${value}T00:00:00`)

  if (Number.isNaN(date.getTime())) return value

  return date.toLocaleDateString('en-IN', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  })
}

function normalizeName(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '')
}

function getMetricName(data: ForecastResponse): string {
  return data.metric_label || data.metric_column || 'Value'
}

function getMetricUnit(data: ForecastResponse): string {
  const name = getMetricName(data)
  const normalized = normalizeName(name)
  const originalUnit = (data.metric_unit || '').trim()
  const unit = originalUnit.toLowerCase()

  const isPriceMetric =
    normalized.includes('unitprice') ||
    normalized.includes('sellingprice') ||
    normalized.includes('unitcost') ||
    normalized === 'price'

  if (
    name.includes('$') ||
    normalized.includes('usd') ||
    unit === 'usd' ||
    unit === '$'
  ) {
    return isPriceMetric ? 'USD / unit' : 'USD'
  }

  if (
    name.includes('₹') ||
    normalized.includes('inr') ||
    unit === 'inr' ||
    unit === '₹'
  ) {
    return isPriceMetric ? 'INR / unit' : 'INR'
  }

  if (name.includes('€') || unit === 'eur') {
    return isPriceMetric ? 'EUR / unit' : 'EUR'
  }

  if (name.includes('£') || unit === 'gbp') {
    return isPriceMetric ? 'GBP / unit' : 'GBP'
  }

  if (
    name.includes('%') ||
    normalized.includes('percentage') ||
    normalized.includes('percent') ||
    unit === '%'
  ) {
    return '%'
  }

  if (normalized.includes('kwh') || unit === 'kwh') return 'kWh'
  if (normalized.includes('kw') || unit === 'kw') return 'kW'

  if (normalized.includes('quantity') || normalized === 'qty') {
    return 'units'
  }

  if (normalized.includes('discount')) return '%'

  if (unit && unit !== 'value') {
    if (unit === 'currency units' && isPriceMetric) {
      return 'currency units / unit'
    }

    return originalUnit
  }

  if (isPriceMetric) return 'currency units / unit'

  if (
    /revenue|sales|profit|salary|amount|cost|income/.test(normalized)
  ) {
    return 'currency units'
  }

  return ''
}

function formatMetric(
  value: number,
  data: ForecastResponse,
): string {
  const unit = getMetricUnit(data)

  if (unit.startsWith('INR')) {
    const formatted = new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'INR',
      maximumFractionDigits: 2,
    }).format(value)

    return unit === 'INR / unit' ? `${formatted} / unit` : formatted
  }

  if (unit.startsWith('USD')) {
    const formatted = new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      maximumFractionDigits: 2,
    }).format(value)

    return unit === 'USD / unit' ? `${formatted} / unit` : formatted
  }

  if (unit.startsWith('EUR')) {
    const formatted = new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'EUR',
      maximumFractionDigits: 2,
    }).format(value)

    return unit === 'EUR / unit' ? `${formatted} / unit` : formatted
  }

  if (unit.startsWith('GBP')) {
    const formatted = new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'GBP',
      maximumFractionDigits: 2,
    }).format(value)

    return unit === 'GBP / unit' ? `${formatted} / unit` : formatted
  }

  return `${formatNumber(value)}${unit ? ` ${unit}` : ''}`
}

function getHistoryValue(item: HistoryPoint): number {
  return item.value ?? item.revenue ?? 0
}

function getForecastValue(item: ForecastPoint): number {
  return item.predicted_value ?? item.predicted_revenue ?? 0
}

function getHistoricalTotal(
  data: ForecastResponse,
): number | null {
  return (
    data.actual_recorded_total ??
    data.historical_total ??
    data.historical_total_revenue ??
    null
  )
}

function getHistoricalAverage(
  data: ForecastResponse,
): number | null {
  return (
    data.model_input_average_daily ??
    data.historical_average_daily ??
    data.historical_average_daily_revenue ??
    null
  )
}

function getForecastTotal(data: ForecastResponse): number | null {
  return data.forecast_total ?? data.forecast_total_revenue ?? null
}

function getForecastAverage(
  data: ForecastResponse,
): number | null {
  return (
    data.forecast_average_daily ??
    data.forecast_average_daily_revenue ??
    null
  )
}

function getAggregation(data: ForecastResponse): Aggregation {
  if (
    data.metric_aggregation === 'sum' ||
    data.metric_aggregation === 'mean' ||
    data.metric_aggregation === 'max'
  ) {
    return data.metric_aggregation
  }

  const name = normalizeName(getMetricName(data))

  if (
    /average|avg|mean|percentage|percent|discount|temperature|humidity/.test(
      name,
    ) ||
    name === 'rate' ||
    name.endsWith('rate') ||
    name.endsWith('margin') ||
    name.endsWith('ratio')
  ) {
    return 'mean'
  }

  if (/peak|maximum|maxvalue|highest/.test(name)) {
    return 'max'
  }

  return 'sum'
}

function getDateColumns(
  data: ForecastResponse | null,
): string[] {
  return Array.from(
    new Set([
      ...(data?.available_date_columns ?? []),
      ...(data?.data_quality?.available_date_columns ?? []),
      ...(data?.date_column ? [data.date_column] : []),
    ]),
  )
}

function getMetricColumns(
  data: ForecastResponse | null,
): string[] {
  return Array.from(
    new Set([
      ...(data?.available_metric_columns ?? []),
      ...(data?.data_quality?.available_metric_columns ?? []),
      ...(data?.metric_column ? [data.metric_column] : []),
    ]),
  )
}

function getHistoricalCardTitle(data: ForecastResponse): string {
  const aggregation = getAggregation(data)
  const name = getMetricName(data)

  if (aggregation === 'sum') {
    return `Actual Recorded Total · ${name}`
  }

  if (aggregation === 'max') {
    return `Average of Daily Maximums · ${name}`
  }

  return `Historical Daily Average · ${name}`
}

function getForecastCardTitle(data: ForecastResponse): string {
  const aggregation = getAggregation(data)
  const name = getMetricName(data)

  if (aggregation === 'sum') {
    return `Forecast Total · ${name}`
  }

  if (aggregation === 'max') {
    return `Average of Daily Maximum Forecasts · ${name}`
  }

  return `Forecast Average · ${name}`
}

function csvCell(value: unknown): string {
  if (value === null || value === undefined) return ''

  let text = String(value)

  // Reduce spreadsheet formula-injection risk for text fields.
  if (typeof value === 'string' && /^[\s]*[=+\-@]/.test(text)) {
    text = `'${text}`
  }

  return `"${text.replace(/"/g, '""')}"`
}

function downloadForecastCsv(data: ForecastResponse): void {
  const aggregation = getAggregation(data)
  const metricName = getMetricName(data)
  const metricUnit = getMetricUnit(data)

  const summaryRows: unknown[][] = [
    ['InsightAI Forecast Report'],
    ['Dataset', data.filename],
    ['Date Column', data.date_column],
    ['Metric', metricName],
    ['Unit', metricUnit || 'Not identified'],
    ['Aggregation', aggregation],
    ['Forecast Mode', data.forecast_mode || 'dataset_end'],
    ['Forecast Origin Date', data.forecast_origin_date || ''],
    ['Forecast Gap Days', data.forecast_gap_days ?? ''],
    ['Model Forecast Horizon', data.model_forecast_horizon ?? ''],
    ['Forecast Mode Warning', data.forecast_mode_warning || ''],
    [
      'Missing Date Policy',
      data.missing_date_policy || 'auto',
    ],
    ['Requested Missing Date Policy', data.requested_missing_date_policy || ''],
    ['Missing Date Assumption', data.missing_date_assumption || ''],
    ['Forecast Model', data.model],
    ['Forecast Period (Days)', data.forecast_periods],
    ['Historical Start Date', data.start_date || ''],
    ['Historical End Date', data.end_date || ''],
    ['Forecast Start Date', data.forecast[0]?.date || ''],
    ['Actual Recorded Total', getHistoricalTotal(data)],
    ['Historical Daily Average', getHistoricalAverage(data)],
    ['Processed Historical Total', data.model_input_total],
    [
      'Forecast Total',
      aggregation === 'sum' ? getForecastTotal(data) : '',
    ],
    ['Forecast Daily Average', getForecastAverage(data)],
    ['Forecast Change (%)', data.growth_percent],
    ['Selected Model Validation MAE', data.validation_mae],
    [
      'Linear Trend Validation MAE',
      data.model_comparison?.linear_trend_mae,
    ],
    [
      'Recent Average Validation MAE',
      data.model_comparison?.recent_average_mae,
    ],
    ['Validation Windows', data.model_comparison?.validation_windows],
    ['Validation Days', data.model_comparison?.validation_days],
    ['Calendar Days', data.data_quality?.calendar_days],
    [
      'Days Without Observations',
      data.data_quality?.days_without_transactions,
    ],
    [
      'Missing Dates (%)',
      data.data_quality?.missing_date_percentage,
    ],
    [],
    ['Forecast Details'],
    [
      'Date',
      'Metric',
      'Predicted Value',
      'Unit',
      'Aggregation',
      'Forecast Model',
      'Forecast Mode',
      'Date Column',
      'Missing Date Policy',
    ],
    ...data.forecast.map((item) => [
      item.date,
      metricName,
      getForecastValue(item),
      metricUnit,
      aggregation,
      data.model,
      data.forecast_mode || 'dataset_end',
      data.date_column,
      data.missing_date_policy || 'auto',
    ]),
  ]

  const csvContent =
    '\uFEFF' +
    summaryRows
      .map((row) => row.map(csvCell).join(','))
      .join('\r\n')

  const blob = new Blob([csvContent], {
    type: 'text/csv;charset=utf-8;',
  })

  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')

  const safeMetricName = metricName
    .replace(/[^a-z0-9_-]+/gi, '_')
    .replace(/^_+|_+$/g, '')

  link.href = url
  link.download =
    `InsightAI_Forecast_${safeMetricName || 'Results'}_` +
    `${data.forecast_periods}days.csv`

  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export default function Forecasting() {
  const [periods, setPeriods] = useState(7)
  const [data, setData] = useState<ForecastResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [selectedDateColumn, setSelectedDateColumn] = useState('')
  const [selectedMetric, setSelectedMetric] = useState('')
  const [missingDatePolicy, setMissingDatePolicy] =
    useState<MissingDatePolicy>('auto')
  const [forecastMode, setForecastMode] =
    useState<ForecastMode>('dataset_end')

  const loadForecast = useCallback(
    async (
      selectedPeriods = periods,
      dateColumn = selectedDateColumn || data?.date_column || '',
      metric = selectedMetric || data?.metric_column || '',
      policy = missingDatePolicy,
      mode = forecastMode,
    ) => {
      setLoading(true)
      setError('')

      try {
        const params: Record<string, string | number> = {
          periods: selectedPeriods,
          missing_date_policy: policy,
          forecast_mode: mode,
        }

        if (dateColumn) params.date_column = dateColumn
        if (metric) params.metric = metric

        const response = await axios.get<ForecastResponse>(
          `${API_URL}/api/forecasting`,
          { params },
        )

        setData(response.data)
        setSelectedDateColumn(
          response.data.date_column || dateColumn,
        )
        setSelectedMetric(
          response.data.metric_column || metric,
        )
        setForecastMode(
          response.data.forecast_mode || mode,
        )
        setMissingDatePolicy(
          response.data.requested_missing_date_policy ||
            response.data.missing_date_policy ||
            policy,
        )
      } catch (err: unknown) {
        let message =
          'Unable to load forecast. Please try again.'

        if (axios.isAxiosError(err)) {
          const detail = err.response?.data?.detail

          message =
            typeof detail === 'string'
              ? detail
              : Array.isArray(detail)
                ? detail
                    .map(
                      (item: { msg?: string }) =>
                        item.msg || 'Invalid request',
                    )
                    .join(', ')
                : 'Could not connect to the backend. Check that FastAPI is running and a dataset is uploaded.'
        }

        setError(message)
      } finally {
        setLoading(false)
      }
    },
    [
      periods,
      selectedDateColumn,
      selectedMetric,
      missingDatePolicy,
      forecastMode,
      data,
    ],
  )

  useEffect(() => {
    void loadForecast(7, '', '', 'auto', 'dataset_end')
    // Load once when the page mounts.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const metricName = data ? getMetricName(data) : 'Value'
  const metricUnit = data ? getMetricUnit(data) : ''
  const aggregation = data ? getAggregation(data) : 'sum'
  const dateColumns = getDateColumns(data)
  const metricColumns = getMetricColumns(data)

  const chartDates = [
    ...(data?.history.map((item) => item.date) ?? []),
    ...(data?.forecast.map((item) => item.date) ?? []),
  ]

  const historyValues = [
    ...(data?.history.map(getHistoryValue) ?? []),
    ...Array(data?.forecast.length ?? 0).fill(null),
  ]

  const forecastValues = [
    ...Array(data?.history.length ?? 0).fill(null),
    ...(data?.forecast.map(getForecastValue) ?? []),
  ]

  const chartOption = {
    tooltip: {
      trigger: 'axis',
      valueFormatter: (value: number | null) =>
        value == null || !data ? '-' : formatMetric(value, data),
    },
    legend: {
      data: ['Historical (processed)', 'Forecast'],
      bottom: 0,
    },
    grid: {
      left: 20,
      right: 24,
      top: 30,
      bottom: 65,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: chartDates.map(formatDate),
      axisLabel: { rotate: 35 },
    },
    yAxis: {
      type: 'value',
      axisLabel: {
        formatter: (value: number) => {
          const compact = new Intl.NumberFormat('en-IN', {
            notation: 'compact',
            maximumFractionDigits: 1,
          }).format(value)

          if (metricUnit.startsWith('INR')) return `₹${compact}`
          if (metricUnit.startsWith('USD')) return `$${compact}`
          if (metricUnit.startsWith('EUR')) return `€${compact}`
          if (metricUnit.startsWith('GBP')) return `£${compact}`

          return metricUnit ? `${compact} ${metricUnit}` : compact
        },
      },
    },
    series: [
      {
        name: 'Historical (processed)',
        type: 'line',
        smooth: true,
        connectNulls: false,
        data: historyValues,
      },
      {
        name: 'Forecast',
        type: 'line',
        smooth: true,
        connectNulls: false,
        lineStyle: { type: 'dashed', width: 3 },
        data: forecastValues,
      },
    ],
  }

  const historicalDisplayValue = data
    ? aggregation === 'sum'
      ? getHistoricalTotal(data)
      : getHistoricalAverage(data)
    : null

  const forecastDisplayValue = data
    ? aggregation === 'sum'
      ? getForecastTotal(data)
      : getForecastAverage(data)
    : null

  const cards = [
    {
      title: data ? getHistoricalCardTitle(data) : 'Historical Metric',
      value:
        data && historicalDisplayValue != null
          ? formatMetric(historicalDisplayValue, data)
          : 'N/A',
      subtitle: data
        ? aggregation === 'sum'
          ? 'Sum of recorded values before missing-date filling'
          : aggregation === 'max'
            ? 'Average of daily maximum values after date handling'
            : 'Average daily value after applying the selected policy'
        : '—',
      icon: Wallet,
    },
    {
      title: data ? getForecastCardTitle(data) : 'Forecast',
      value:
        data && forecastDisplayValue != null
          ? formatMetric(forecastDisplayValue, data)
          : 'N/A',
      subtitle: data
        ? aggregation === 'sum'
          ? `Sum of the next ${data.forecast_periods} daily predictions`
          : aggregation === 'max'
            ? `Average of the next ${data.forecast_periods} daily maximum predictions`
            : `Average of the next ${data.forecast_periods} daily predictions`
        : '—',
      icon: TrendingUp,
    },
    {
      title:
        aggregation === 'max'
          ? 'Average Daily Maximum Forecast'
          : 'Average Daily Forecast',
      value:
        data && getForecastAverage(data) != null
          ? formatMetric(getForecastAverage(data)!, data)
          : 'N/A',
      subtitle: `Predicted daily average · ${metricName}`,
      icon: ChartNoAxesCombined,
    },
    {
      title: 'Forecast Change',
      value:
        data?.growth_percent == null
          ? 'N/A'
          : `${data.growth_percent > 0 ? '+' : ''}${formatNumber(data.growth_percent)}%`,
      subtitle: 'Forecast vs processed historical daily average',
      icon: CalendarDays,
    },
  ]

  const selectedModelIsLinear =
    data?.model.toLowerCase().includes('linear') ?? false

  const datasetEndIsPast = (() => {
    if (!data?.end_date) return false

    const endDate = new Date(`${data.end_date}T00:00:00`)
    const today = new Date()
    today.setHours(0, 0, 0, 0)

    return endDate < today
  })()

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="text-sm text-slate-500">Workspace</p>
          <h1 className="mt-1 text-2xl font-bold text-slate-900">
            Forecasting &amp; Prediction
          </h1>
          <p className="mt-2 text-sm text-slate-500">
            Explore historical data, evaluate model performance, and
            estimate future values for different business metrics.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={periods}
            onChange={(event) => {
              const selected = Number(event.target.value)
              setPeriods(selected)
              void loadForecast(selected)
            }}
            className="rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm"
            disabled={loading}
            aria-label="Forecast period"
          >
            <option value={7}>Next 7 days</option>
            <option value={14}>Next 14 days</option>
            <option value={30}>Next 30 days</option>
          </select>

          <button
            onClick={() => void loadForecast()}
            disabled={loading}
            className="flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <RefreshCw
              size={16}
              className={loading ? 'animate-spin' : ''}
            />
            Refresh
          </button>

          {data && (
            <button
              onClick={() => downloadForecastCsv(data)}
              disabled={loading || data.forecast.length === 0}
              className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <Download size={16} />
              Download CSV
            </button>
          )}
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center gap-2">
          <SlidersHorizontal size={20} className="text-indigo-600" />
          <h2 className="font-semibold text-slate-900">
            Forecast Configuration
          </h2>
        </div>

        <p className="mt-1 text-sm text-slate-500">
          Select the forecast starting point, date column, metric, and
          how missing dates should be handled.
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-700">
              Forecast starting point
            </span>
            <select
              value={forecastMode}
              onChange={(event) => {
                const value = event.target.value as ForecastMode
                setForecastMode(value)
                void loadForecast(
                  periods,
                  selectedDateColumn || data?.date_column || '',
                  selectedMetric || data?.metric_column || '',
                  missingDatePolicy,
                  value,
                )
              }}
              disabled={loading}
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm disabled:bg-slate-50"
            >
              <option value="dataset_end">
                After last dataset date
              </option>
              <option value="current_date">
                After today's date
              </option>
            </select>
          </label>

          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-700">
              Date column
            </span>
            <select
              value={selectedDateColumn || data?.date_column || ''}
              onChange={(event) => {
                const value = event.target.value
                setSelectedDateColumn(value)
                void loadForecast(
                  periods,
                  value,
                  selectedMetric || data?.metric_column || '',
                )
              }}
              disabled={loading || dateColumns.length === 0}
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm disabled:bg-slate-50"
            >
              {dateColumns.length === 0 && (
                <option value="">No date columns found</option>
              )}
              {dateColumns.map((column) => (
                <option key={column} value={column}>
                  {column}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-700">
              Metric to forecast
            </span>
            <select
              value={selectedMetric || data?.metric_column || ''}
              onChange={(event) => {
                const value = event.target.value
                setSelectedMetric(value)
                void loadForecast(
                  periods,
                  selectedDateColumn || data?.date_column || '',
                  value,
                )
              }}
              disabled={loading || metricColumns.length === 0}
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm disabled:bg-slate-50"
            >
              {metricColumns.length === 0 && (
                <option value="">No numeric metrics found</option>
              )}
              {metricColumns.map((column) => (
                <option key={column} value={column}>
                  {column}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-1.5 block text-sm font-medium text-slate-700">
              Missing-date handling
            </span>
            <select
              value={missingDatePolicy}
              onChange={(event) => {
                const value = event.target.value as MissingDatePolicy
                setMissingDatePolicy(value)
                void loadForecast(
                  periods,
                  selectedDateColumn || data?.date_column || '',
                  selectedMetric || data?.metric_column || '',
                  value,
                )
              }}
              disabled={loading}
              className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm disabled:bg-slate-50"
            >
              <option value="auto">Automatic selection</option>
              <option value="interpolate">Interpolate missing values</option>
              <option value="zero">Treat missing dates as zero</option>
              <option value="forward_fill">Carry forward previous value</option>
            </select>
          </label>
        </div>

        {data && (
          <p className="mt-3 text-xs text-slate-500">
            Current metric: <strong>{metricName}</strong>
            {metricUnit ? ` · Unit: ${metricUnit}` : ' · Unit not identified'}
            {' · Aggregation: '}
            <strong>{aggregation}</strong>
            {data.metric_method ? ` · Calculation: ${data.metric_method}` : ''}
          </p>
        )}
      </div>

      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <AlertCircle size={20} className="mt-0.5 shrink-0" />
          <div>
            <p className="font-semibold">Forecast unavailable</p>
            <p className="mt-1">{error}</p>
            <p className="mt-2">
              Check that the backend is running and the uploaded dataset
              contains a valid date column and numeric metric.
            </p>
          </div>
        </div>
      )}

      {loading && (
        <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-500">
          Calculating forecast...
        </div>
      )}

      {data && !loading && (
        <>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-start gap-3">
              <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                <Database size={21} />
              </div>
              <div className="min-w-0 flex-1">
                <h2 className="font-semibold text-slate-900">
                  Dataset Information
                </h2>
                <p className="mt-1 break-words text-sm text-slate-500">
                  {data.filename}
                </p>

                <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <div>
                    <p className="text-xs text-slate-500">Date column</p>
                    <p className="mt-1 font-medium text-slate-800">
                      {data.date_column}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">Historical period</p>
                    <p className="mt-1 font-medium text-slate-800">
                      {data.start_date ? formatDate(data.start_date) : '—'}
                      {' – '}
                      {data.end_date ? formatDate(data.end_date) : '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">
                      Days with observations
                    </p>
                    <p className="mt-1 font-medium text-slate-800">
                      {formatNumber(
                        data.transaction_days ??
                          data.data_quality?.days_with_transactions ??
                          0,
                      )}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">
                      Forecast starts
                    </p>
                    <p className="mt-1 font-medium text-slate-800">
                      {data.forecast[0]
                        ? formatDate(data.forecast[0].date)
                        : '—'}
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {forecastMode === 'dataset_end' && datasetEndIsPast && (
            <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950">
              <AlertCircle size={21} className="mt-0.5 shrink-0" />
              <div>
                <p className="font-semibold">Historical dataset detected</p>
                <p className="mt-1 leading-6">
                  Your data ends on{' '}
                  <strong>{formatDate(data.end_date!)}</strong>. These
                  predictions start immediately after the last date in your
                  dataset, not today. Upload newer data for a more relevant
                  current forecast.
                </p>
              </div>
            </div>
          )}

          {data.forecast_mode_warning && (
            <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950">
              <AlertCircle size={21} className="mt-0.5 shrink-0" />
              <div>
                <p className="font-semibold">Forecast reliability warning</p>
                <p className="mt-1 leading-6">
                  {data.forecast_mode_warning}
                </p>

                {data.forecast_gap_days !== undefined && (
                  <p className="mt-2">
                    Unobserved gap:{' '}
                    <strong>{data.forecast_gap_days} days</strong>
                  </p>
                )}

                {data.forecast_origin_date && (
                  <p className="mt-1">
                    Forecast origin:{' '}
                    <strong>{formatDate(data.forecast_origin_date)}</strong>
                  </p>
                )}
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {cards.map((card) => {
              const Icon = card.icon

              return (
                <div
                  key={card.title}
                  className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
                >
                  <div className="flex items-center justify-between gap-3">
                    <p className="text-sm text-slate-500">{card.title}</p>
                    <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                      <Icon size={20} />
                    </div>
                  </div>
                  <p className="mt-4 break-words text-2xl font-bold text-slate-900">
                    {card.value}
                  </p>
                  <p className="mt-2 text-xs text-slate-500">
                    {card.subtitle}
                  </p>
                </div>
              )
            })}
          </div>

          {aggregation === 'sum' && data.model_input_total != null && (
            <div className="rounded-xl border border-blue-200 bg-blue-50 p-4 text-sm leading-6 text-blue-900">
              <p className="font-semibold">
                Historical values used by the model
              </p>
              <p className="mt-1">
                Processed historical total:{' '}
                <strong>
                  {formatMetric(data.model_input_total, data)}
                </strong>
              </p>
              <p className="mt-1">
                Actual recorded total:{' '}
                <strong>
                  {getHistoricalTotal(data) == null
                    ? 'N/A'
                    : formatMetric(getHistoricalTotal(data)!, data)}
                </strong>
              </p>
              <p className="mt-2">
                The processed total can change when you select a different
                missing-date policy. The actual recorded total represents
                values recorded in the uploaded data and should remain stable
                when only that policy changes.
              </p>
            </div>
          )}

          {aggregation !== 'sum' && (
            <div className="rounded-xl border border-blue-200 bg-blue-50 p-4 text-sm leading-6 text-blue-900">
              <strong>Metric interpretation:</strong>{' '}
              {aggregation === 'mean'
                ? 'This metric uses daily averages.'
                : 'This metric uses daily maximum values.'}{' '}
              The forecast card shows the average of the forecasted daily
              values rather than adding together values that are not
              additive.
            </div>
          )}

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-5">
              <h2 className="text-lg font-semibold text-slate-900">
                Historical vs Forecast · {metricName}
              </h2>
              <p className="mt-1 text-sm text-slate-500">
                Solid line: historical daily values after missing-date
                handling. Dashed line: forecast values. The historical chart
                may include estimated values for dates without recorded
                observations.
              </p>
            </div>
            <ReactECharts
              option={chartOption}
              style={{ height: 380, width: '100%' }}
              notMerge
              lazyUpdate
            />
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-start gap-3">
              <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                <Target size={21} />
              </div>
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  Forecast Model Evaluation
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Lower Mean Absolute Error (MAE) indicates smaller average
                  prediction errors on the validation data.
                </p>
              </div>
            </div>

            {data.model_comparison ? (
              <>
                <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2">
                  {[
                    {
                      title: 'Linear Trend',
                      value: data.model_comparison.linear_trend_mae,
                      selected: selectedModelIsLinear,
                    },
                    {
                      title: 'Recent Average',
                      value: data.model_comparison.recent_average_mae,
                      selected: !selectedModelIsLinear,
                    },
                  ].map((model) => (
                    <div
                      key={model.title}
                      className={`rounded-xl border p-4 ${
                        model.selected
                          ? 'border-indigo-200 bg-indigo-50'
                          : 'border-slate-200 bg-slate-50'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="font-semibold text-slate-900">
                          {model.title}
                        </p>
                        {model.selected && (
                          <span className="rounded-full bg-white px-2.5 py-1 text-xs font-semibold text-indigo-700">
                            Selected model
                          </span>
                        )}
                      </div>
                      <p className="mt-3 text-2xl font-bold text-slate-900">
                        {model.value == null
                          ? 'N/A'
                          : formatMetric(model.value, data)}
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        Validation MAE
                      </p>
                    </div>
                  ))}
                </div>

                <div className="mt-4 flex items-start gap-2 rounded-xl bg-slate-50 p-4 text-sm text-slate-700">
                  <CheckCircle2
                    size={19}
                    className="mt-0.5 shrink-0 text-indigo-600"
                  />
                  <p className="leading-6">
                    The selected model is <strong>{data.model}</strong>. It
                    was compared using{' '}
                    <strong>
                      {data.model_comparison.validation_windows}
                    </strong>{' '}
                    validation windows covering{' '}
                    <strong>
                      {data.model_comparison.validation_days}
                    </strong>{' '}
                    validation days.
                    {data.validation_mae != null && (
                      <>
                        {' '}The selected model&apos;s validation MAE is{' '}
                        <strong>
                          {formatMetric(data.validation_mae, data)}
                        </strong>.
                      </>
                    )}
                  </p>
                </div>
              </>
            ) : (
              <p className="mt-4 text-sm text-slate-500">
                Model comparison details are not available from the backend.
              </p>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex items-start gap-3">
              <div className="rounded-xl bg-amber-50 p-2 text-amber-700">
                <AlertCircle size={21} />
              </div>
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  Data Quality Check
                </h2>
                <p className="mt-1 text-sm text-slate-500">
                  Review dates without recorded observations before
                  interpreting the forecast.
                </p>
              </div>
            </div>

            {data.data_quality ? (
              <>
                <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-3">
                  {[
                    {
                      title: 'Calendar days',
                      value: data.data_quality.calendar_days,
                    },
                    {
                      title: 'Days without observations',
                      value: data.data_quality.days_without_transactions,
                    },
                    {
                      title: 'Missing dates (%)',
                      value: data.data_quality.missing_date_percentage,
                      percent: true,
                    },
                  ].map((item) => (
                    <div
                      key={item.title}
                      className="rounded-xl bg-slate-50 p-4"
                    >
                      <p className="text-sm text-slate-500">
                        {item.title}
                      </p>
                      <p className="mt-2 text-2xl font-bold text-slate-900">
                        {formatNumber(item.value)}
                        {'percent' in item && item.percent ? '%' : ''}
                      </p>
                    </div>
                  ))}
                </div>

                <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50 p-4">
                  <p className="text-sm font-semibold text-amber-950">
                    Missing-date assumption
                  </p>
                  <p className="mt-1 text-sm leading-6 text-amber-900">
                    {data.data_quality.warning ||
                      data.missing_date_assumption ||
                      `Missing dates are handled using the "${data.missing_date_policy || missingDatePolicy}" policy. Missing dates do not necessarily mean the actual value was zero.`}
                  </p>
                  {data.policy_selection_reason && (
                    <p className="mt-2 text-sm leading-6 text-amber-900">
                      {data.policy_selection_reason}
                    </p>
                  )}
                  <p className="mt-2 text-xs leading-5 text-amber-900">
                    The actual recorded total is calculated from uploaded
                    metric values. The historical chart and model inputs may
                    use estimated values for dates without recorded
                    observations.
                  </p>
                </div>
              </>
            ) : (
              <p className="mt-4 text-sm text-slate-500">
                Detailed data quality information is not available from the
                backend.
              </p>
            )}
          </div>

          <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
            <div className="border-b border-slate-200 p-5">
              <h2 className="text-lg font-semibold text-slate-900">
                Forecast Details
              </h2>
              <p className="mt-1 text-sm text-slate-500">
                {data.filename} · {data.model} · Date column:{' '}
                {data.date_column}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Mode:{' '}
                {data.forecast_mode === 'current_date'
                  ? 'After today’s date'
                  : 'After the last dataset date'}
                {' · Forecast begins '}
                {data.forecast[0]
                  ? formatDate(data.forecast[0].date)
                  : '—'}
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-slate-50 text-slate-500">
                  <tr>
                    <th className="px-5 py-3 font-medium">Date</th>
                    <th className="px-5 py-3 text-right font-medium">
                      Predicted {metricName}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {data.forecast.map((item) => (
                    <tr key={item.date} className="border-t border-slate-100">
                      <td className="px-5 py-3 text-slate-700">
                        {formatDate(item.date)}
                      </td>
                      <td className="px-5 py-3 text-right font-medium text-slate-900">
                        {formatMetric(getForecastValue(item), data)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="border-t border-slate-200 bg-slate-50 p-4 text-xs leading-5 text-slate-500">
              Forecast model: {data.model}.{' '}
              {data.metric_method || data.revenue_method || ''}{' '}
              Forecasts are estimates based on historical data, not guaranteed
              results. Accuracy can be affected by missing dates, long gaps,
              unusual patterns, and changes in business conditions.
            </div>
          </div>
        </>
      )}
    </section>
  )
}