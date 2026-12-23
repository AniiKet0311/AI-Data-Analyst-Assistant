
import { useCallback, useEffect, useState } from 'react'
import axios from 'axios'
import ReactECharts from 'echarts-for-react'
import { Link, Navigate, Route, Routes } from 'react-router-dom'
import {
  AlertCircle,
  ArrowRight,
  BarChart3,
  BrainCircuit,
  Database,
  FileBarChart,
  Lightbulb,
  RefreshCw,
  TrendingDown,
  TrendingUp,
  Upload,
  Trophy,
  Target,
  MapPin,
  Package,
  ShieldCheck,
  CircleDollarSign,
} from 'lucide-react'

import MainLayout from './layouts/MainLayout'
import DataOverview from './pages/DataOverview'
import Analytics from './pages/Analytics'
import AIAssistant from './pages/AIAssistant'
import Forecasting from './pages/Forecasting'
import BusinessReports from './pages/BusinessReports'
import AnomalyDetection from './pages/AnomalyDetection'

// ---------------------------------------------------------
// TYPES
// ---------------------------------------------------------

interface AnalyticsResponse {
  filename: string
  rows: number
  columns: number
  total_revenue: number | null
  total_profit: number | null
  profit_available: boolean
  profit_column: string | null
  total_orders: number
  average_order_value: number | null
  revenue_available: boolean
  revenue_method: string
  revenue_by_region: { region: string; revenue: number }[]
  profit_by_region: { region: string; profit: number }[]
  top_products: { product: string; revenue: number }[]
  revenue_trend: { date: string; revenue: number }[]
  profit_trend: { date: string; profit: number }[]
  applied_filters?: {
    start_date: string | null
    end_date: string | null
    region: string | null
    product: string | null
  }
}

interface DatasetFilterOptions {
  filename: string
  date_column: string | null
  region_column: string | null
  product_column: string | null
  regions: string[]
  products: string[]
  date_min: string | null
  date_max: string | null
}

interface DashboardFilters {
  start_date: string
  end_date: string
  region: string
  product: string
}

interface BusinessInsight {
  title: string
  description: string
  icon: typeof TrendingUp
  color: string
}

interface BusinessRecommendation {
  title: string
  description: string
  action: string
  priority: 'High' | 'Medium' | 'Low'
  icon: typeof TrendingUp
}

const API_URL = 'http://127.0.0.1:8000'

const EMPTY_FILTERS: DashboardFilters = {
  start_date: '',
  end_date: '',
  region: '',
  product: '',
}

// ---------------------------------------------------------
// FORMATTING
// ---------------------------------------------------------

function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return 'N/A'
  }

  return value.toLocaleString('en-IN', {
    maximumFractionDigits: 2,
  })
}

function formatRevenue(value: number): string {
  return value.toLocaleString('en-IN', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })
}

// ---------------------------------------------------------
// BUSINESS INSIGHTS
// ---------------------------------------------------------

function getBusinessInsights(data: AnalyticsResponse): BusinessInsight[] {
  const insights: BusinessInsight[] = []

  const validRegions = data.revenue_by_region.filter(
    (item) => item.region && Number.isFinite(item.revenue),
  )

  const validProducts = data.top_products.filter(
    (item) => item.product && Number.isFinite(item.revenue),
  )

  const totalRevenue = data.total_revenue

  if (data.revenue_available && validRegions.length > 0) {
    const sortedRegions = [...validRegions].sort(
      (a, b) => b.revenue - a.revenue,
    )

    const highestRegion = sortedRegions[0]
    const lowestRegion = sortedRegions[sortedRegions.length - 1]

    if (highestRegion) {
      const share =
        totalRevenue !== null && totalRevenue > 0
          ? (highestRegion.revenue / totalRevenue) * 100
          : null

      insights.push({
        title: 'Top Revenue Region',
        description:
          `${highestRegion.region} generated ${formatRevenue(highestRegion.revenue)}` +
          (share !== null
            ? `, contributing ${share.toFixed(2)}% of total revenue.`
            : ' in revenue.'),
        icon: TrendingUp,
        color: 'bg-emerald-50 text-emerald-600',
      })
    }

    if (lowestRegion && validRegions.length > 1) {
      insights.push({
        title: 'Lowest Revenue Region',
        description:
          `${lowestRegion.region} recorded ${formatRevenue(lowestRegion.revenue)} in revenue. ` +
          'Consider reviewing its sales performance and business context.',
        icon: TrendingDown,
        color: 'bg-amber-50 text-amber-600',
      })
    }

    if (highestRegion && lowestRegion && validRegions.length > 1) {
      const gap = highestRegion.revenue - lowestRegion.revenue
      const gapPercentage =
        highestRegion.revenue !== 0
          ? (gap / Math.abs(highestRegion.revenue)) * 100
          : null

      insights.push({
        title: 'Regional Revenue Gap',
        description:
          `The difference between ${highestRegion.region} and ${lowestRegion.region} is ` +
          `${formatRevenue(gap)}` +
          (gapPercentage !== null
            ? ` (${gapPercentage.toFixed(2)}% of the top region's revenue).`
            : '.'),
        icon: BarChart3,
        color: 'bg-indigo-50 text-indigo-600',
      })
    }

    if (totalRevenue !== null && totalRevenue > 0) {
      const regionalTotal = validRegions.reduce(
        (sum, item) => sum + item.revenue,
        0,
      )

      const coverage = (regionalTotal / totalRevenue) * 100

      insights.push({
        title: 'Regional Revenue Coverage',
        description:
          `The regions listed account for ${coverage.toFixed(2)}% of total dataset revenue. ` +
          'Use this comparison to check how completely regional sales are represented.',
        icon: Database,
        color: 'bg-sky-50 text-sky-600',
      })
    }
  }

  if (data.revenue_available && validProducts.length > 0) {
    const topProduct = [...validProducts].sort(
      (a, b) => b.revenue - a.revenue,
    )[0]

    if (topProduct) {
      const share =
        totalRevenue !== null && totalRevenue > 0
          ? (topProduct.revenue / totalRevenue) * 100
          : null

      insights.push({
        title: 'Top Revenue Product',
        description:
          `${topProduct.product} is the highest-revenue product in the available product results, ` +
          `with ${formatRevenue(topProduct.revenue)}` +
          (share !== null
            ? ` (${share.toFixed(2)}% of total revenue).`
            : '.'),
        icon: Trophy,
        color: 'bg-violet-50 text-violet-600',
      })
    }
  }

  if (data.profit_available && data.total_profit !== null) {
    const margin =
      data.total_revenue !== null && data.total_revenue > 0
        ? (data.total_profit / data.total_revenue) * 100
        : null

    insights.push({
      title: 'Reported Profit',
      description:
        `Total reported profit is ${formatRevenue(data.total_profit)}.` +
        (margin !== null
          ? ` The profit-to-revenue ratio is ${margin.toFixed(2)}%.`
          : ''),
      icon: CircleDollarSign,
      color: 'bg-emerald-50 text-emerald-600',
    })
  }

  if (insights.length === 0) {
    insights.push({
      title: 'More Data Needed',
      description: data.revenue_available
        ? 'Revenue is available, but there are not enough regional or product details to generate these comparisons.'
        : 'This dataset has no recognized revenue metric. Upload sales data with a revenue column, or compatible quantity and unit-price columns, to generate revenue insights.',
      icon: Lightbulb,
      color: 'bg-indigo-50 text-indigo-600',
    })
  }

  return insights
}

// ---------------------------------------------------------
// BUSINESS RECOMMENDATIONS
// ---------------------------------------------------------

function getBusinessRecommendations(
  data: AnalyticsResponse,
): BusinessRecommendation[] {
  const recommendations: BusinessRecommendation[] = []

  const regions = data.revenue_by_region
    .filter((item) => item.region && Number.isFinite(item.revenue))
    .sort((a, b) => b.revenue - a.revenue)

  const products = data.top_products
    .filter((item) => item.product && Number.isFinite(item.revenue))
    .sort((a, b) => b.revenue - a.revenue)

  if (!data.revenue_available || data.total_revenue === null) {
    return [
      {
        title: 'Improve Dataset Compatibility',
        description:
          'The current dataset does not contain a recognized revenue metric. Sales-based recommendations cannot be calculated reliably yet.',
        action:
          'Upload sales data containing a revenue column, or compatible quantity and unit-price columns.',
        priority: 'High',
        icon: Database,
      },
    ]
  }

  if (data.total_revenue <= 0) {
    return [
      {
        title: 'Review Revenue Values',
        description:
          'Total revenue is zero or negative. Standard revenue comparisons may not provide useful business recommendations.',
        action:
          'Check the revenue column, refunds, missing values, and negative transactions before interpreting results.',
        priority: 'High',
        icon: ShieldCheck,
      },
    ]
  }

  if (regions.length >= 2) {
    const topRegion = regions[0]
    const lowestRegion = regions[regions.length - 1]

    if (topRegion && lowestRegion) {
      const gap = topRegion.revenue - lowestRegion.revenue
      const gapPercentage =
        topRegion.revenue > 0 ? (gap / topRegion.revenue) * 100 : 0

      recommendations.push({
        title:
          gapPercentage >= 20
            ? 'Investigate Regional Performance'
            : 'Maintain Regional Balance',
        description:
          `${topRegion.region} has the highest revenue, while ${lowestRegion.region} has the lowest. ` +
          `The difference is ${formatRevenue(gap)}, or ${gapPercentage.toFixed(1)}% of the top region's revenue.`,
        action:
          'Compare regional demand, product availability, marketing activity, pricing, and customer feedback before deciding where to invest.',
        priority: gapPercentage >= 20 ? 'High' : 'Low',
        icon: MapPin,
      })
    }
  }

  if (products.length > 0) {
    const topProduct = products[0]

    if (topProduct) {
      const topProductShare =
        (topProduct.revenue / data.total_revenue) * 100

      recommendations.push({
        title: 'Review Your Leading Products',
        description:
          `${topProduct.product} leads the available product results with ${formatRevenue(topProduct.revenue)} in revenue, approximately ${topProductShare.toFixed(1)}% of total dataset revenue.`,
        action:
          'Check its profit margin, stock availability, return rate, and customer demand before increasing inventory or marketing spend.',
        priority: 'Medium',
        icon: Package,
      })

      const topFiveRevenue = products
        .slice(0, 5)
        .reduce((sum, item) => sum + item.revenue, 0)

      const topFiveShare =
        (topFiveRevenue / data.total_revenue) * 100

      if (topFiveShare >= 40) {
        recommendations.push({
          title: 'Monitor Product Concentration',
          description:
            `The five leading products in the available results account for approximately ${topFiveShare.toFixed(1)}% of total revenue.`,
          action:
            'Protect the availability of strong performers while evaluating other products with potential for profitable growth.',
          priority: 'Medium',
          icon: Target,
        })
      }
    }
  }

  if (
    data.average_order_value !== null &&
    Number.isFinite(data.average_order_value) &&
    data.average_order_value > 0
  ) {
    recommendations.push({
      title: 'Explore Average Order Value',
      description:
        `The current average order value is ${formatRevenue(data.average_order_value)}.`,
      action:
        'Evaluate relevant product bundles, complementary products, and delivery thresholds. Test changes against a baseline to measure whether they improve order value and profitability.',
      priority: 'Low',
      icon: CircleDollarSign,
    })
  }

  if (recommendations.length === 0) {
    recommendations.push({
      title: 'Build a Stronger Business Baseline',
      description:
        'The current results do not provide enough regional or product detail for specific comparisons.',
      action:
        'Check whether product names, region values, and sales metrics are populated correctly in the uploaded dataset.',
      priority: 'Low',
      icon: Lightbulb,
    })
  }

  return recommendations.slice(0, 5)
}

// ---------------------------------------------------------
// DASHBOARD
// ---------------------------------------------------------

function Dashboard() {
  const [data, setData] = useState<AnalyticsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const [filterOptions, setFilterOptions] =
    useState<DatasetFilterOptions | null>(null)

  const [draftFilters, setDraftFilters] =
    useState<DashboardFilters>({ ...EMPTY_FILTERS })

  const [appliedFilters, setAppliedFilters] =
    useState<DashboardFilters>({ ...EMPTY_FILTERS })

  const [filterLoading, setFilterLoading] = useState(false)

  const loadDashboard = useCallback(
    async (filters: DashboardFilters = EMPTY_FILTERS) => {
      setLoading(true)
      setError('')

      try {
        const params: Record<string, string> = {}

        if (filters.start_date) params.start_date = filters.start_date
        if (filters.end_date) params.end_date = filters.end_date
        if (filters.region) params.region = filters.region
        if (filters.product) params.product = filters.product

        const response = await axios.get<AnalyticsResponse>(
          `${API_URL}/api/datasets/analytics`,
          { params },
        )

        setData(response.data)
      } catch (err: unknown) {
        setData(null)

        if (axios.isAxiosError(err)) {
          const detail = err.response?.data?.detail

          setError(
            typeof detail === 'string'
              ? detail
              : 'Could not load analytics. Check that the backend is running and a dataset has been uploaded.',
          )
        } else {
          setError('An unexpected error occurred while loading the dashboard.')
        }
      } finally {
        setLoading(false)
      }
    },
    [],
  )

  const loadFilterOptions = useCallback(async () => {
    try {
      const response = await axios.get<DatasetFilterOptions>(
        `${API_URL}/api/datasets/filters`,
      )

      const options = response.data
      setFilterOptions(options)

      const initialFilters: DashboardFilters = {
        start_date: options.date_min ?? '',
        end_date: options.date_max ?? '',
        region: '',
        product: '',
      }

      setDraftFilters(initialFilters)
      setAppliedFilters(initialFilters)

      await loadDashboard(initialFilters)
    } catch {
      setFilterOptions(null)
      setError(
        'Could not load dataset filter options. Check that the backend is running and a dataset has been uploaded.',
      )
      setLoading(false)
    }
  }, [loadDashboard])

  useEffect(() => {
    void loadFilterOptions()
  }, [loadFilterOptions])

  const applyFilters = async () => {
    if (
      draftFilters.start_date &&
      draftFilters.end_date &&
      draftFilters.start_date > draftFilters.end_date
    ) {
      setError('The start date must be on or before the end date.')
      return
    }

    setFilterLoading(true)

    try {
      await loadDashboard(draftFilters)
      setAppliedFilters({ ...draftFilters })
    } finally {
      setFilterLoading(false)
    }
  }

  const clearFilters = async () => {
    const fullRangeFilters: DashboardFilters = {
      start_date: filterOptions?.date_min ?? '',
      end_date: filterOptions?.date_max ?? '',
      region: '',
      product: '',
    }

    setDraftFilters(fullRangeFilters)
    setAppliedFilters(fullRangeFilters)
    setFilterLoading(true)

    try {
      await loadDashboard(fullRangeFilters)
    } finally {
      setFilterLoading(false)
    }
  }

  const refreshDashboard = async () => {
    await loadFilterOptions()
  }

  const regions = (data?.revenue_by_region ?? [])
    .filter((item) => item.region && Number.isFinite(item.revenue))
    .sort((a, b) => b.revenue - a.revenue)

  const topProducts = (data?.top_products ?? [])
    .filter((item) => item.product && Number.isFinite(item.revenue))
    .sort((a, b) => b.revenue - a.revenue)
    .slice(0, 10)

  // FIX: Remove invalid dates and revenue values before plotting.
  const revenueTrend = [...(data?.revenue_trend ?? [])]
    .filter(
      (item) =>
        typeof item.date === 'string' &&
        item.date.length > 0 &&
        Number.isFinite(item.revenue),
    )
    .sort((a, b) => a.date.localeCompare(b.date))

  // FIX: Remove invalid dates and profit values before plotting.
  const profitTrend = [...(data?.profit_trend ?? [])]
    .filter(
      (item) =>
        typeof item.date === 'string' &&
        item.date.length > 0 &&
        Number.isFinite(item.profit),
    )
    .sort((a, b) => a.date.localeCompare(b.date))

  // FIX: Use the actual valid regional profit results.
  const profitRegions = [...(data?.profit_by_region ?? [])]
    .filter(
      (item) =>
        typeof item.region === 'string' &&
        item.region.length > 0 &&
        Number.isFinite(item.profit),
    )
    .sort((a, b) => b.profit - a.profit)

  // ---------------------------------------------------------
  // REVENUE BY REGION CHART
  // ---------------------------------------------------------

  const revenueOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (
        params: Array<{ name: string; value: number; marker: string }>,
      ) => {
        const point = params[0]
        if (!point) return ''

        return [
          `<strong>${point.name}</strong>`,
          `${point.marker} Revenue: ${formatRevenue(point.value)}`,
        ].join('<br/>')
      },
    },
    grid: {
      left: 20,
      right: 25,
      bottom: 35,
      top: 25,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      data: regions.map((item) => item.region),
      axisLabel: {
        color: '#64748b',
        interval: 0,
        hideOverlap: true,
      },
      axisLine: { lineStyle: { color: '#cbd5e1' } },
      axisTick: { show: false },
    },
    yAxis: {
      type: 'value',
      min: 0,
      axisLabel: {
        color: '#64748b',
        formatter: (value: number) =>
          value.toLocaleString('en-IN', { maximumFractionDigits: 0 }),
      },
      splitLine: {
        lineStyle: { color: '#e2e8f0', type: 'dashed' },
      },
    },
    series: [
      {
        name: 'Revenue',
        type: 'bar',
        data: regions.map((item) => item.revenue),
        barMaxWidth: 48,
        showBackground: true,
        backgroundStyle: {
          color: '#f1f5f9',
          borderRadius: [6, 6, 0, 0],
        },
        itemStyle: {
          color: '#6366f1',
          borderRadius: [6, 6, 0, 0],
        },
        emphasis: { itemStyle: { color: '#4f46e5' } },
        label: {
          show: regions.length <= 6,
          position: 'top',
          color: '#475569',
          formatter: (params: { value: number }) =>
            Number(params.value).toLocaleString('en-IN', {
              maximumFractionDigits: 0,
            }),
        },
      },
    ],
  }

  // ---------------------------------------------------------
  // TOP PRODUCTS CHART
  // ---------------------------------------------------------

  const productsOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (
        params: Array<{ name: string; value: number; marker: string }>,
      ) => {
        const point = params[0]
        if (!point) return ''

        return [
          `<strong>${point.name}</strong>`,
          `${point.marker} Revenue: ${formatRevenue(point.value)}`,
        ].join('<br/>')
      },
    },
    grid: {
      left: 12,
      right: 55,
      top: 12,
      bottom: 12,
      containLabel: true,
    },
    xAxis: {
      type: 'value',
      min: 0,
      axisLabel: {
        color: '#64748b',
        formatter: (value: number) =>
          value.toLocaleString('en-IN', { maximumFractionDigits: 0 }),
      },
      splitLine: {
        lineStyle: { color: '#e2e8f0', type: 'dashed' },
      },
    },
    yAxis: {
      type: 'category',
      inverse: true,
      data: topProducts.map((item) => item.product),
      axisLabel: {
        color: '#475569',
        width: 150,
        overflow: 'truncate',
      },
      axisLine: { show: false },
      axisTick: { show: false },
    },
    series: [
      {
        name: 'Revenue',
        type: 'bar',
        data: topProducts.map((item) => item.revenue),
        barMaxWidth: 24,
        showBackground: true,
        backgroundStyle: {
          color: '#f1f5f9',
          borderRadius: 5,
        },
        itemStyle: {
          color: '#818cf8',
          borderRadius: [0, 5, 5, 0],
        },
        emphasis: { itemStyle: { color: '#4f46e5' } },
        label: {
          show: topProducts.length <= 10,
          position: 'right',
          color: '#475569',
          formatter: (params: { value: number }) =>
            Number(params.value).toLocaleString('en-IN', {
              maximumFractionDigits: 0,
            }),
        },
      },
    ],
  }

  // ---------------------------------------------------------
  // REVENUE TREND CHART
  // ---------------------------------------------------------

  const revenueTrendOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      formatter: (
        params: Array<{ name: string; value: number; marker: string }>,
      ) => {
        const point = params[0]
        if (!point) return ''

        return [
          `<strong>${point.name}</strong>`,
          `${point.marker} Revenue: ${formatRevenue(point.value)}`,
        ].join('<br/>')
      },
    },
    grid: {
      left: 20,
      right: 25,
      top: 25,
      bottom: 45,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: revenueTrend.map((item) => item.date),
      axisLabel: {
        color: '#64748b',
        rotate: 30,
        hideOverlap: true,
      },
      axisLine: { lineStyle: { color: '#cbd5e1' } },
      axisTick: { show: false },
    },
    yAxis: {
      type: 'value',
      min: 0,
      axisLabel: {
        color: '#64748b',
        formatter: (value: number) =>
          value.toLocaleString('en-IN', { maximumFractionDigits: 0 }),
      },
      splitLine: {
        lineStyle: { color: '#e2e8f0', type: 'dashed' },
      },
    },
    series: [
      {
        name: 'Revenue',
        type: 'line',
        smooth: true,
        data: revenueTrend.map((item) => item.revenue),
        symbol: 'circle',
        symbolSize: 7,
        lineStyle: { width: 3, color: '#6366f1' },
        itemStyle: { color: '#6366f1' },
        areaStyle: { color: 'rgba(99, 102, 241, 0.12)' },
      },
    ],
  }

  // ---------------------------------------------------------
  // PROFIT TREND CHART
  // ---------------------------------------------------------

  const profitTrendOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      formatter: (
        params: Array<{ name: string; value: number; marker: string }>,
      ) => {
        const point = params[0]
        if (!point) return ''

        return [
          `<strong>${point.name}</strong>`,
          `${point.marker} Profit: ${formatRevenue(point.value)}`,
        ].join('<br/>')
      },
    },
    grid: {
      left: 20,
      right: 25,
      top: 25,
      bottom: 45,
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: profitTrend.map((item) => item.date),
      axisLabel: {
        color: '#64748b',
        rotate: 30,
        hideOverlap: true,
      },
      axisLine: { lineStyle: { color: '#cbd5e1' } },
      axisTick: { show: false },
    },
    yAxis: {
      type: 'value',
      axisLabel: {
        color: '#64748b',
        formatter: (value: number) =>
          value.toLocaleString('en-IN', { maximumFractionDigits: 0 }),
      },
      splitLine: {
        lineStyle: { color: '#e2e8f0', type: 'dashed' },
      },
    },
    series: [
      {
        name: 'Profit',
        type: 'line',
        smooth: true,
        data: profitTrend.map((item) => item.profit),
        symbol: 'circle',
        symbolSize: 7,
        lineStyle: { width: 3, color: '#059669' },
        itemStyle: { color: '#059669' },
        areaStyle: { color: 'rgba(5, 150, 105, 0.12)' },
      },
    ],
  }

  // ---------------------------------------------------------
  // PROFIT BY REGION CHART
  // ---------------------------------------------------------

  const profitRegionOption = {
    animationDuration: 700,
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (
        params: Array<{ name: string; value: number; marker: string }>,
      ) => {
        const point = params[0]
        if (!point) return ''

        return [
          `<strong>${point.name}</strong>`,
          `${point.marker} Profit: ${formatRevenue(point.value)}`,
        ].join('<br/>')
      },
    },
    grid: {
      left: 15,
      right: 55,
      top: 15,
      bottom: 15,
      containLabel: true,
    },
    xAxis: {
      type: 'value',
      axisLabel: {
        color: '#64748b',
        formatter: (value: number) =>
          value.toLocaleString('en-IN', { maximumFractionDigits: 0 }),
      },
      splitLine: {
        lineStyle: { color: '#e2e8f0', type: 'dashed' },
      },
    },
    yAxis: {
      type: 'category',
      inverse: true,
      data: profitRegions.map((item) => item.region),
      axisLabel: { color: '#475569' },
      axisLine: { show: false },
      axisTick: { show: false },
    },
    series: [
      {
        name: 'Profit',
        type: 'bar',
        data: profitRegions.map((item) => item.profit),
        barMaxWidth: 28,
        itemStyle: {
          color: '#10b981',
          borderRadius: [0, 5, 5, 0],
        },
        label: {
          show: profitRegions.length <= 6,
          position: 'right',
          color: '#475569',
          formatter: (params: { value: number }) =>
            Number(params.value).toLocaleString('en-IN', {
              maximumFractionDigits: 0,
            }),
        },
      },
    ],
  }

  // ---------------------------------------------------------
  // KPI METRICS
  // ---------------------------------------------------------

  const metrics = [
    {
      label: 'Total Revenue',
      value: data?.revenue_available
        ? formatNumber(data.total_revenue)
        : 'N/A',
      icon: TrendingUp,
      description: data?.revenue_available
        ? 'Calculated from the current results'
        : 'No compatible revenue metric found',
    },
    {
      label: 'Total Profit',
      value: data?.profit_available
        ? formatNumber(data.total_profit)
        : 'N/A',
      icon: CircleDollarSign,
      description: data?.profit_available
        ? `Using ${data.profit_column ?? 'the detected profit column'}`
        : 'No compatible profit column found',
    },
    {
      label: 'Total Orders',
      value: data ? formatNumber(data.total_orders) : '—',
      icon: Database,
      description: 'Orders identified in the filtered results',
    },
    {
      label: 'Average Order Value',
      value: data?.revenue_available
        ? formatNumber(data.average_order_value)
        : 'N/A',
      icon: BarChart3,
      description: 'Revenue divided by order count',
    },
    {
      label: 'Dataset Rows',
      value: data ? formatNumber(data.rows) : '—',
      icon: FileBarChart,
      description: 'Records matching the current filters',
    },
  ]

  const businessInsights = data ? getBusinessInsights(data) : []
  const recommendations = data ? getBusinessRecommendations(data) : []

  return (
    <section className="space-y-7">
      {/* DASHBOARD HEADER */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">
            Business Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Monitor your business performance and discover data-driven insights.
          </p>
          {data && (
            <p className="mt-2 text-xs text-slate-500">
              Dataset: {data.filename}
            </p>
          )}
        </div>

        <button
          type="button"
          onClick={() => void refreshDashboard()}
          disabled={loading || filterLoading}
          className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshCw size={16} className={loading ? 'animate-spin' : ''} />
          {loading ? 'Refreshing...' : 'Refresh'}
        </button>
      </div>

      {/* DATASET FILTERS */}
      <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-start gap-3">
          <div className="rounded-xl bg-indigo-50 p-2.5 text-indigo-600">
            <Target size={22} />
          </div>
          <div>
            <h2 className="font-semibold text-slate-900">Filter Your Data</h2>
            <p className="mt-1 text-sm text-slate-500">
              Select a date range, region, or product to update your dashboard.
            </p>
          </div>
        </div>

        {!filterOptions && !error && (
          <p className="mt-4 text-sm text-slate-500">
            Loading filter options...
          </p>
        )}

        {filterOptions && (
          <>
            <div className="mt-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">
                  Start date
                </span>
                <input
                  type="date"
                  value={draftFilters.start_date}
                  min={filterOptions.date_min ?? undefined}
                  max={
                    draftFilters.end_date ||
                    filterOptions.date_max ||
                    undefined
                  }
                  disabled={!filterOptions.date_column}
                  onChange={(event) =>
                    setDraftFilters((previous) => ({
                      ...previous,
                      start_date: event.target.value,
                    }))
                  }
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100"
                />
                <span className="mt-1 block text-xs text-slate-400">
                  Earliest available: {filterOptions.date_min ?? 'Not detected'}
                </span>
              </label>

              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">
                  End date
                </span>
                <input
                  type="date"
                  value={draftFilters.end_date}
                  min={
                    draftFilters.start_date ||
                    filterOptions.date_min ||
                    undefined
                  }
                  max={filterOptions.date_max ?? undefined}
                  disabled={!filterOptions.date_column}
                  onChange={(event) =>
                    setDraftFilters((previous) => ({
                      ...previous,
                      end_date: event.target.value,
                    }))
                  }
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100"
                />
                <span className="mt-1 block text-xs text-slate-400">
                  Latest available: {filterOptions.date_max ?? 'Not detected'}
                </span>
              </label>

              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">
                  Region
                </span>
                <select
                  value={draftFilters.region}
                  disabled={!filterOptions.region_column}
                  onChange={(event) =>
                    setDraftFilters((previous) => ({
                      ...previous,
                      region: event.target.value,
                    }))
                  }
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100"
                >
                  <option value="">All regions</option>
                  {filterOptions.regions.map((region) => (
                    <option key={region} value={region}>
                      {region}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="mb-1.5 block text-sm font-medium text-slate-700">
                  Product
                </span>
                <select
                  value={draftFilters.product}
                  disabled={!filterOptions.product_column}
                  onChange={(event) =>
                    setDraftFilters((previous) => ({
                      ...previous,
                      product: event.target.value,
                    }))
                  }
                  className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 disabled:bg-slate-100"
                >
                  <option value="">All products</option>
                  {filterOptions.products.map((product) => (
                    <option key={product} value={product}>
                      {product}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="mt-5 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => void applyFilters()}
                disabled={loading || filterLoading}
                className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Target size={16} />
                {filterLoading ? 'Applying...' : 'Apply Filters'}
              </button>

              <button
                type="button"
                onClick={() => void clearFilters()}
                disabled={loading || filterLoading}
                className="rounded-xl border border-slate-200 bg-white px-5 py-2.5 text-sm font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Clear Filters
              </button>

              <span className="text-xs text-slate-500">
                {data ? `${formatNumber(data.rows)} matching rows` : ''}
              </span>
            </div>

            {(appliedFilters.start_date ||
              appliedFilters.end_date ||
              appliedFilters.region ||
              appliedFilters.product) && (
              <div className="mt-4 flex flex-wrap gap-2 border-t border-slate-100 pt-4">
                <span className="mr-1 self-center text-xs font-medium text-slate-500">
                  Applied:
                </span>

                {appliedFilters.start_date && (
                  <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs text-indigo-700">
                    From: {appliedFilters.start_date}
                  </span>
                )}

                {appliedFilters.end_date && (
                  <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs text-indigo-700">
                    To: {appliedFilters.end_date}
                  </span>
                )}

                {appliedFilters.region && (
                  <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs text-indigo-700">
                    Region: {appliedFilters.region}
                  </span>
                )}

                {appliedFilters.product && (
                  <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs text-indigo-700">
                    Product: {appliedFilters.product}
                  </span>
                )}
              </div>
            )}
          </>
        )}
      </article>

      {/* ERROR MESSAGE */}
      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800"
        >
          <AlertCircle size={20} className="mt-0.5 shrink-0" />
          <div>
            <p className="font-semibold">Unable to load dashboard data</p>
            <p className="mt-1">{error}</p>
            <Link
              to="/data-overview"
              className="mt-2 inline-flex items-center gap-1 font-semibold underline"
            >
              Upload a dataset <ArrowRight size={14} />
            </Link>
          </div>
        </div>
      )}

      {/* KPI CARDS */}
      <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-5">
        {metrics.map((metric) => {
          const Icon = metric.icon

          return (
            <article
              key={metric.label}
              className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm transition hover:-translate-y-0.5 hover:shadow-md"
            >
              <div className="flex items-center justify-between gap-3">
                <p className="text-sm font-medium text-slate-500">
                  {metric.label}
                </p>
                <div className="rounded-xl bg-indigo-50 p-2 text-indigo-600">
                  <Icon size={19} />
                </div>
              </div>
              <p className="mt-4 break-words text-2xl font-bold text-slate-900">
                {loading && !data ? 'Loading...' : metric.value}
              </p>
              <p className="mt-2 text-xs text-slate-400">
                {metric.description}
              </p>
            </article>
          )
        })}
      </div>

      {/* REGIONAL CHART AND QUICK LINKS */}
      <div className="grid gap-6 xl:grid-cols-3">
        <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm xl:col-span-2">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="font-semibold text-slate-900">
                Revenue by Region
              </h2>
              <p className="mt-1 text-sm text-slate-500">
                Compare revenue generated across business regions.
              </p>
            </div>
            {data?.revenue_available && regions.length > 0 && (
              <span className="rounded-full bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700">
                {regions.length} regions
              </span>
            )}
          </div>

          {loading && !data ? (
            <div className="mt-5 flex h-72 items-center justify-center gap-3 text-sm text-slate-500">
              <RefreshCw size={18} className="animate-spin" />
              Loading regional revenue...
            </div>
          ) : data?.revenue_available && regions.length > 0 ? (
            <>
              <ReactECharts
                option={revenueOption}
                style={{ height: 320, width: '100%' }}
                notMerge
                lazyUpdate
              />
              <p className="text-xs text-slate-400">
                Revenue values are calculated from the current filtered results.
              </p>
            </>
          ) : (
            <div className="mt-5 flex h-72 flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 text-center">
              <BarChart3 size={35} className="text-indigo-400" />
              <p className="mt-3 font-medium text-slate-800">
                {data && !data.revenue_available
                  ? 'Revenue data not found'
                  : data && regions.length === 0
                    ? 'Regional data not found'
                    : 'No revenue chart available'}
              </p>
              <p className="mt-1 max-w-md text-sm text-slate-500">
                {data && !data.revenue_available
                  ? 'This dataset does not have a recognized revenue metric.'
                  : 'A revenue metric and a compatible region column are needed for this comparison.'}
              </p>
              <Link
                to="/data-overview"
                className="mt-4 inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700"
              >
                <Upload size={16} />
                Check Dataset
              </Link>
            </div>
          )}
        </article>

        <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="font-semibold text-slate-900">Get Started</h2>
          <p className="mt-2 text-sm leading-6 text-slate-500">
            Explore your business data and turn it into useful insights.
          </p>

          <div className="mt-5 space-y-4">
            <Link
              to="/data-overview"
              className="flex items-center gap-3 rounded-xl border border-slate-200 p-3 transition hover:border-indigo-200 hover:bg-slate-50"
            >
              <Upload size={20} className="text-indigo-600" />
              <span className="flex-1 text-sm font-medium">Upload Dataset</span>
              <ArrowRight size={16} />
            </Link>

            <Link
              to="/analytics"
              className="flex items-center gap-3 rounded-xl border border-slate-200 p-3 transition hover:border-indigo-200 hover:bg-slate-50"
            >
              <BarChart3 size={20} className="text-indigo-600" />
              <span className="flex-1 text-sm font-medium">View Analytics</span>
              <ArrowRight size={16} />
            </Link>

            <Link
              to="/ai-assistant"
              className="flex items-center gap-3 rounded-xl border border-slate-200 p-3 transition hover:border-indigo-200 hover:bg-slate-50"
            >
              <BrainCircuit size={20} className="text-indigo-600" />
              <span className="flex-1 text-sm font-medium">Ask AI Assistant</span>
              <ArrowRight size={16} />
            </Link>

            <Link
              to="/forecasting"
              className="flex items-center gap-3 rounded-xl border border-slate-200 p-3 transition hover:border-indigo-200 hover:bg-slate-50"
            >
              <TrendingUp size={20} className="text-indigo-600" />
              <span className="flex-1 text-sm font-medium">View Forecasts</span>
              <ArrowRight size={16} />
            </Link>

            <Link
              to="/business-reports"
              className="flex items-center gap-3 rounded-xl border border-slate-200 p-3 transition hover:border-indigo-200 hover:bg-slate-50"
            >
              <FileBarChart size={20} className="text-indigo-600" />
              <span className="flex-1 text-sm font-medium">Business Reports</span>
              <ArrowRight size={16} />
            </Link>
          </div>
        </article>
      </div>

      {/* REVENUE AND PROFIT TRENDS */}
      <div className="grid gap-6 xl:grid-cols-2">
        <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div>
            <h2 className="font-semibold text-slate-900">Revenue Trend</h2>
            <p className="mt-1 text-sm text-slate-500">
              Track revenue over time for the current filtered dataset.
            </p>
          </div>

          {/* FIX: Use valid trend data instead of only revenue_available. */}
          {data && revenueTrend.length > 0 ? (
            <>
              <ReactECharts
                option={revenueTrendOption}
                style={{ height: 320, width: '100%' }}
                notMerge
                lazyUpdate
              />
              <p className="text-xs text-slate-400">
                Based on dates and revenue values returned by the backend.
              </p>
            </>
          ) : (
            <div className="mt-5 flex h-72 items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 text-center text-sm text-slate-500">
              Revenue trend data is not available for the current selection.
            </div>
          )}
        </article>

        <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div>
            <h2 className="font-semibold text-slate-900">Profit Trend</h2>
            <p className="mt-1 text-sm text-slate-500">
              Monitor how reported profit changes over time.
            </p>
          </div>

          {/* FIX: Use valid trend data instead of only profit_available. */}
          {data && profitTrend.length > 0 ? (
            <>
              <ReactECharts
                option={profitTrendOption}
                style={{ height: 320, width: '100%' }}
                notMerge
                lazyUpdate
              />
              <p className="text-xs text-slate-400">
                Using detected profit column: {data.profit_column ?? 'Profit'}.
              </p>
            </>
          ) : (
            <div className="mt-5 flex h-72 items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 text-center text-sm text-slate-500">
              Profit trend data is not available for the current selection.
            </div>
          )}
        </article>
      </div>

      {/* PROFIT BY REGION */}
      <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div>
          <h2 className="font-semibold text-slate-900">Profit by Region</h2>
          <p className="mt-1 text-sm text-slate-500">
            Compare reported profit across regions.
          </p>
        </div>

        {/* FIX: Render when valid regional profit data exists. */}
        {data && profitRegions.length > 0 ? (
          <ReactECharts
            option={profitRegionOption}
            style={{
              height: Math.max(240, profitRegions.length * 55 + 50),
              width: '100%',
            }}
            notMerge
            lazyUpdate
          />
        ) : (
          <div className="mt-5 flex min-h-48 items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 text-center text-sm text-slate-500">
            Profit-by-region data is not available for the current selection.
          </div>
        )}
      </article>

      {/* TOP PRODUCTS CHART */}
      <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="font-semibold text-slate-900">
              Top Products by Revenue
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Compare the highest-revenue products in the current results.
            </p>
          </div>
          {data?.revenue_available && topProducts.length > 0 && (
            <span className="rounded-full bg-violet-50 px-3 py-1 text-xs font-medium text-violet-700">
              Top {topProducts.length} products
            </span>
          )}
        </div>

        {loading && !data ? (
          <div className="flex h-80 items-center justify-center gap-3 text-sm text-slate-500">
            <RefreshCw size={18} className="animate-spin" />
            Loading product revenue...
          </div>
        ) : data?.revenue_available && topProducts.length > 0 ? (
          <>
            <ReactECharts
              option={productsOption}
              style={{
                height: Math.max(300, topProducts.length * 42 + 50),
                width: '100%',
              }}
              notMerge
              lazyUpdate
            />
            <p className="text-xs text-slate-400">
              Showing up to 10 products returned by the backend, ranked by revenue.
              Hover over a bar to view its exact value.
            </p>
          </>
        ) : (
          <div className="mt-5 flex min-h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 px-5 text-center">
            <Trophy size={35} className="text-indigo-400" />
            <p className="mt-3 font-medium text-slate-800">
              {data && !data.revenue_available
                ? 'Product revenue is unavailable'
                : 'No product revenue results found'}
            </p>
            <p className="mt-1 max-w-md text-sm text-slate-500">
              Upload a dataset with product names and a recognized revenue metric
              to compare product sales.
            </p>
          </div>
        )}
      </article>

      {/* BUSINESS SNAPSHOT */}
      {data && (
        <>
          <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-start gap-3">
              <div className="rounded-xl bg-indigo-50 p-2.5 text-indigo-600">
                <Lightbulb size={22} />
              </div>
              <div>
                <h2 className="font-semibold text-slate-900">
                  Business Snapshot
                </h2>
                <p className="mt-1 text-sm leading-6 text-slate-500">
                  Key observations automatically calculated from your uploaded data.
                </p>
              </div>
            </div>

            <div className="mt-5 rounded-xl bg-slate-50 p-4">
              <p className="text-sm leading-6 text-slate-700">
                Your current results contain{' '}
                <strong>{formatNumber(data.rows)}</strong> rows and{' '}
                <strong>{formatNumber(data.columns)}</strong> columns.{' '}
                {data.revenue_available
                  ? `Total revenue is ${formatNumber(data.total_revenue)}, with an average order value of ${formatNumber(data.average_order_value)}.`
                  : 'Revenue could not be calculated because compatible sales columns were not found.'}{' '}
                {data.profit_available
                  ? `Total reported profit is ${formatNumber(data.total_profit)}.`
                  : 'Profit analysis is unavailable because no compatible profit column was found.'}
              </p>
            </div>

            <div className="mt-5 grid gap-4 md:grid-cols-2">
              {businessInsights.map((insight, index) => {
                const Icon = insight.icon

                return (
                  <div
                    key={`${insight.title}-${index}`}
                    className="flex items-start gap-3 rounded-xl border border-slate-200 p-4 transition hover:border-indigo-200 hover:shadow-sm"
                  >
                    <div className={`shrink-0 rounded-xl p-2 ${insight.color}`}>
                      <Icon size={19} />
                    </div>
                    <div className="min-w-0">
                      <h3 className="text-sm font-semibold text-slate-900">
                        {insight.title}
                      </h3>
                      <p className="mt-1 text-sm leading-6 text-slate-600">
                        {insight.description}
                      </p>
                    </div>
                  </div>
                )
              })}
            </div>

            <div className="mt-5 flex items-start gap-2 border-t border-slate-100 pt-4 text-xs leading-5 text-slate-400">
              <BrainCircuit size={15} className="mt-0.5 shrink-0" />
              <p>
                These are rule-based observations calculated from the available
                dataset, not AI-generated conclusions. Revenue patterns alone
                do not explain the causes of business performance.
              </p>
            </div>
          </article>

          {/* BUSINESS RECOMMENDATIONS */}
          <article className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="flex items-start gap-3">
                <div className="rounded-xl bg-emerald-50 p-2.5 text-emerald-600">
                  <Target size={22} />
                </div>
                <div>
                  <h2 className="font-semibold text-slate-900">
                    Business Recommendations
                  </h2>
                  <p className="mt-1 text-sm leading-6 text-slate-500">
                    Suggested actions based on the patterns detected in your dataset.
                  </p>
                </div>
              </div>

              <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
                {recommendations.length} recommendations
              </span>
            </div>

            <div className="mt-5 space-y-4">
              {recommendations.map((recommendation, index) => {
                const Icon = recommendation.icon

                const priorityStyles = {
                  High: 'bg-rose-50 text-rose-700',
                  Medium: 'bg-amber-50 text-amber-700',
                  Low: 'bg-slate-100 text-slate-600',
                }

                return (
                  <div
                    key={`${recommendation.title}-${index}`}
                    className="rounded-xl border border-slate-200 p-4 transition hover:border-indigo-200 hover:shadow-sm"
                  >
                    <div className="flex items-start gap-3">
                      <div className="shrink-0 rounded-xl bg-indigo-50 p-2.5 text-indigo-600">
                        <Icon size={20} />
                      </div>

                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h3 className="font-semibold text-slate-900">
                            {recommendation.title}
                          </h3>
                          <span
                            className={`rounded-full px-2.5 py-1 text-xs font-semibold ${priorityStyles[recommendation.priority]}`}
                          >
                            {recommendation.priority} priority
                          </span>
                        </div>

                        <p className="mt-2 text-sm leading-6 text-slate-600">
                          {recommendation.description}
                        </p>

                        <div className="mt-3 rounded-lg bg-slate-50 p-3">
                          <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                            Recommended action
                          </p>
                          <p className="mt-1 text-sm leading-6 text-slate-700">
                            {recommendation.action}
                          </p>
                        </div>
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>

            <div className="mt-5 flex items-start gap-2 border-t border-slate-100 pt-4 text-xs leading-5 text-slate-400">
              <BrainCircuit size={15} className="mt-0.5 shrink-0" />
              <p>
                Recommendations are generated using predefined rules and the
                current analytics response. Priority is a guidance label, not
                a machine-learning prediction. Validate suggestions against
                costs, profit margins, and business context before acting.
              </p>
            </div>
          </article>
        </>
      )}
    </section>
  )
}

// ---------------------------------------------------------
// APPLICATION ROUTES
// Keep BrowserRouter in the existing root entry point.
// ---------------------------------------------------------

export default function App() {
  return (
    <Routes>
      <Route element={<MainLayout />}>
        <Route index element={<Dashboard />} />
        <Route path="data-overview" element={<DataOverview />} />
        <Route path="analytics" element={<Analytics />} />
        <Route path="ai-assistant" element={<AIAssistant />} />
        <Route path="forecasting" element={<Forecasting />} />
        <Route path="business-reports" element={<BusinessReports />} />
<Route
  path="anomaly-detection"
  element={<AnomalyDetection />}
/>
<Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}