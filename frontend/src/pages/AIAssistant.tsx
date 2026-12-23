

import { useEffect, useRef, useState, type FormEvent } from 'react'
import axios from 'axios'
import ReactECharts from 'echarts-for-react'
import type { EChartsOption } from 'echarts'
import {
  Bot,
  CheckCircle2,
  Database,
  Lightbulb,
  LoaderCircle,
  MessageSquare,
  Send,
  Sparkles,
  Trash2,
  User,
  BarChart3,
} from 'lucide-react'

interface Recommendation {
  title: string
  action: string
  priority: 'High' | 'Medium' | 'Low'
  evidence: string
}

interface Message {
  role: 'user' | 'assistant'
  text: string
  question?: string
  data?: Record<string, unknown>[]
  insight?: string
  rows_analyzed?: number
  recommendations?: Recommendation[]
  recommendation_insight?: string
  ai_enhanced?: boolean
}


interface Recommendation {
  title: string
  action: string
  priority: 'High' | 'Medium' | 'Low'
  evidence: string
}

interface AskResponse {
  question: string
  resolved_question?: string
  answer: string
  data?: Record<string, unknown>[]
  insight?: string
  rows_analyzed?: number
  recommendations?: Recommendation[]
  recommendation_insight?: string
  ai_enhanced?: boolean
}


interface AskRequest {
  question: string
  history: {
    role: 'user' | 'assistant'
    text: string
  }[]
}

interface AutoChartProps {
  data: Record<string, unknown>[]
  question: string
}

type ChartType = 'bar' | 'line' | 'pie'

const API_URL = 'http://127.0.0.1:8000'

const suggestions = [
  {
    label: 'Summarize my dataset',
    question: 'Tell me something about this dataset.',
  },
  {
    label: 'Total revenue',
    question: 'What is the total revenue?',
  },
  {
    label: 'Top region',
    question: 'Which region has the highest revenue?',
  },
  {
    label: 'Top product',
    question: 'Which product has the highest revenue?',
  },
  {
    label: 'Total profit',
    question: 'What is the total profit?',
  },
  {
    label: 'Monthly revenue trends',
    question: 'Show monthly revenue trends.',
  },
  {
    label: 'Monthly profit trends',
    question: 'Show monthly profit trends.',
  },
  {
    label: 'Missing values',
    question: 'How many missing values are there?',
  },
]

function formatValue(value: unknown): string {
  if (value === null || value === undefined) return '—'

  if (typeof value === 'number') {
    return value.toLocaleString('en-IN', {
      maximumFractionDigits: 2,
    })
  }

  if (typeof value === 'boolean') {
    return value ? 'Yes' : 'No'
  }

  if (typeof value === 'object') {
    return JSON.stringify(value)
  }

  return String(value)
}

function FormattedText({ text }: { text: string }) {
  const parts = text.split(/(\*\*.*?\*\*)/g)

  return (
    <>
      {parts.map((part, index) => {
        if (part.startsWith('**') && part.endsWith('**')) {
          return (
            <strong key={index} className="font-semibold">
              {part.slice(2, -2)}
            </strong>
          )
        }

        return <span key={index}>{part}</span>
      })}
    </>
  )
}

function isTimeTrend(question: string, labelColumn: string): boolean {
  const q = question.toLowerCase()
  const label = labelColumn.toLowerCase().trim()

  const trendQuestion =
    /\b(trend|trends|over time|time series|monthly|month-wise|daily|day-wise|weekly|week-wise|yearly|annual|annually)\b/i.test(
      q,
    )

  const timeColumn =
    /\b(date|datetime|timestamp|month|year|week|period|time)\b/i.test(label)

  return trendQuestion || timeColumn
}

function AutoChart({ data, question }: AutoChartProps) {
  const [chartType, setChartType] = useState<ChartType>('bar')

  if (!data || data.length < 2) return null

  const columns = Array.from(
    new Set(data.flatMap((row) => Object.keys(row))),
  )

  if (columns.length < 2) return null

  const normalizedColumns = columns.map((column) =>
    column.toLowerCase().trim(),
  )

  // Avoid charting simple metric/value overview results.
  if (
    normalizedColumns.includes('metric') &&
    normalizedColumns.includes('value')
  ) {
    return null
  }

  const numericColumns = columns.filter((column) => {
    const values = data
      .map((row) => row[column])
      .filter(
        (value) => value !== null && value !== undefined && value !== '',
      )

    return (
      values.length >= 2 &&
      values.every(
        (value) =>
          typeof value === 'number' ||
          (typeof value === 'string' &&
            value.trim() !== '' &&
            Number.isFinite(Number(value))),
      )
    )
  })

  const labelColumn = columns.find((column) => {
    const normalized = column.toLowerCase().trim()

    return (
      !numericColumns.includes(column) &&
      normalized !== 'metric' &&
      normalized !== 'value' &&
      normalized !== 'count'
    )
  })

  if (!labelColumn || numericColumns.length === 0) return null

  const q = question.toLowerCase()
  const timeBased = isTimeTrend(q, labelColumn)

  const metricPreferences = q.includes('profit')
    ? ['profit']
    : q.includes('quantity') || q.includes('units sold')
      ? ['quantity', 'qty']
      : q.includes('revenue') || q.includes('sales') || q.includes('turnover')
        ? ['total revenue', 'revenue', 'sales', 'amount']
        : ['total revenue', 'revenue', 'profit', 'quantity', 'sales']

  const valueColumn =
    numericColumns.find((column) =>
      metricPreferences.some((term) =>
        column.toLowerCase().includes(term),
      ),
    ) ?? numericColumns[0]

  const categories = data.map((row) => formatValue(row[labelColumn]))

  const values = data.map((row) => {
    const value = row[valueColumn]
    return typeof value === 'number' ? value : Number(value)
  })

  if (values.some((value) => !Number.isFinite(value))) return null

  const chartColors = [
    '#6366f1',
    '#0ea5e9',
    '#10b981',
    '#f59e0b',
    '#ec4899',
    '#8b5cf6',
    '#14b8a6',
    '#f97316',
    '#64748b',
    '#84cc16',
  ]

  // Time trends start with a line chart. Other analyses start with a bar chart.
  const defaultChartType: ChartType = timeBased ? 'line' : 'bar'

  // Reset to the appropriate default when a new question/data result arrives.
  useEffect(() => {
    setChartType(defaultChartType)
  }, [defaultChartType, question, data])

  const effectiveChartType = chartType

  const option: EChartsOption =
    effectiveChartType === 'pie'
      ? {
          animationDuration: 500,
          color: chartColors,
          tooltip: {
            trigger: 'item',
            formatter: (params: unknown) => {
              const item = params as {
                name?: string
                value?: number
                percent?: number
              }

              return `${item.name ?? ''}<br/>${valueColumn}: ${formatValue(
                item.value,
              )} (${formatValue(item.percent)}%)`
            },
          },
          legend: {
            bottom: 0,
            type: 'scroll',
            textStyle: { color: '#64748b' },
          },
          series: [
            {
              name: valueColumn,
              type: 'pie',
              radius: ['35%', '65%'],
              center: ['50%', '43%'],
              avoidLabelOverlap: true,
              itemStyle: {
                borderRadius: 5,
                borderColor: '#ffffff',
                borderWidth: 2,
              },
              label: {
                formatter: '{b}: {d}%',
                color: '#475569',
              },
              data: categories.map((category, index) => ({
                name: category,
                value: values[index],
              })),
            },
          ],
        }
      : {
          animationDuration: 500,
          color: [chartColors[0]],
          tooltip: {
            trigger: 'axis',
            axisPointer: {
              type: effectiveChartType === 'line' ? 'line' : 'shadow',
            },
            valueFormatter: (value) => formatValue(value),
          },
          grid: {
            left: 20,
            right: 20,
            top: 25,
            bottom: categories.length > 5 ? 75 : 45,
            containLabel: true,
          },
          xAxis: {
            type: 'category',
            data: categories,
            axisLabel: {
              interval: categories.length > 24 ? 'auto' : 0,
              rotate: categories.length > 5 ? 30 : 0,
              color: '#64748b',
              fontSize: 11,
            },
            axisLine: {
              lineStyle: { color: '#e2e8f0' },
            },
          },
          yAxis: {
            type: 'value',
            axisLabel: {
              color: '#64748b',
              formatter: (value: number) => {
                const abs = Math.abs(value)

                if (abs >= 1_000_000) {
                  return `${(value / 1_000_000).toFixed(1)}M`
                }

                if (abs >= 1_000) {
                  return `${(value / 1_000).toFixed(1)}K`
                }

                return String(value)
              },
            },
            splitLine: {
              lineStyle: { color: '#f1f5f9' },
            },
          },
          series: [
            {
              name: valueColumn,
              type: effectiveChartType,
              data: values,
              smooth: effectiveChartType === 'line',
              showSymbol: effectiveChartType === 'line',
              symbolSize: 7,
              barMaxWidth: 48,
              itemStyle: {
                borderRadius:
                  effectiveChartType === 'bar' ? [5, 5, 0, 0] : 0,
              },
              areaStyle:
                effectiveChartType === 'line'
                  ? { opacity: 0.08 }
                  : undefined,
            },
          ],
        }

  return (
    <div className="mt-4 overflow-hidden rounded-xl border border-slate-200 bg-white">
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-200 px-4 py-3">
        <BarChart3 size={17} className="text-indigo-600" />

        <span className="text-sm font-semibold text-slate-800">
          Visual analysis
        </span>

        <div className="ml-auto flex items-center gap-1 rounded-lg bg-slate-100 p-1">
          {(['bar', 'line', 'pie'] as const).map((type) => (
            <button
              key={type}
              type="button"
              onClick={() => setChartType(type)}
              aria-pressed={effectiveChartType === type}
              className={`rounded-md px-3 py-1.5 text-xs font-medium capitalize transition ${
                effectiveChartType === type
                  ? 'bg-white text-indigo-700 shadow-sm'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              {type}
            </button>
          ))}
        </div>
      </div>

      <div className="px-2 py-3 sm:px-4">
        <p className="px-2 text-sm font-medium text-slate-700">
          {valueColumn} by {labelColumn}
        </p>

        <ReactECharts
          option={option}
          notMerge
          lazyUpdate
          style={{
            height:
              effectiveChartType === 'pie'
                ? 340
                : categories.length > 8
                  ? 340
                  : 290,
            width: '100%',
          }}
          opts={{ renderer: 'canvas' }}
        />
      </div>

      <p className="px-4 pb-3 text-xs text-slate-400">
        {timeBased
          ? 'Line chart selected for time-based trends. You can switch chart types at any time.'
          : 'Change the chart type to explore the same analysis results.'}
      </p>
    </div>
  )
}

function ResultTable({ data }: { data: Record<string, unknown>[] }) {
  if (!data.length) return null

  const columns = Array.from(
    new Set(data.flatMap((row) => Object.keys(row))),
  )

  if (!columns.length) return null

  return (
    <div className="mt-4 overflow-hidden rounded-xl border border-slate-200">
      <div className="flex items-center gap-2 border-b border-slate-200 bg-slate-50 px-4 py-3">
        <Database size={16} className="text-indigo-600" />
        <span className="text-sm font-semibold text-slate-800">
          Analysis results
        </span>
        <span className="ml-auto rounded-full bg-white px-2 py-1 text-xs text-slate-500">
          {data.length} {data.length === 1 ? 'result' : 'results'}
        </span>
      </div>

      <div className="max-w-full overflow-x-auto">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="bg-white">
              {columns.map((column) => (
                <th
                  key={column}
                  className="whitespace-nowrap border-b border-slate-200 px-4 py-3 font-semibold text-slate-600"
                >
                  {column}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {data.map((row, rowIndex) => (
              <tr
                key={rowIndex}
                className="transition-colors hover:bg-indigo-50/50"
              >
                {columns.map((column) => (
                  <td
                    key={column}
                    className="whitespace-nowrap border-b border-slate-100 px-4 py-3 text-slate-700 last:border-b-0"
                  >
                    {formatValue(row[column])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default function AIAssistant() {
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: 'smooth',
      block: 'end',
    })
  }, [messages, loading])

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const userQuestion = question.trim()

    if (!userQuestion || loading) return

    setError('')
    setQuestion('')
    setLoading(true)

    const history: AskRequest['history'] = messages.map((message) => ({
      role: message.role,
      text: message.text,
    }))

    setMessages((previous) => [
      ...previous,
      { role: 'user', text: userQuestion },
    ])

    try {
      const payload: AskRequest = {
        question: userQuestion,
        history,
      }

      const response = await axios.post<AskResponse>(
        `${API_URL}/api/assistant/ask`,
        payload,
        { timeout: 60000 },
      )

      const result = response.data

      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          text: result.answer || 'The analysis completed without an answer.',
          question: result.resolved_question || userQuestion,
          data: result.data,
          insight: result.insight,
          rows_analyzed: result.rows_analyzed,
          recommendations: result.recommendations,
          recommendation_insight: result.recommendation_insight,
          ai_enhanced: result.ai_enhanced,
        },
      ])
    } catch (err: unknown) {
      let errorMessage =
        'Unable to get an answer. Please check your connection and try again.'

      if (axios.isAxiosError(err)) {
        if (err.response) {
          const detail = err.response.data?.detail

          errorMessage =
            typeof detail === 'string'
              ? detail
              : `The server returned an error (${err.response.status}). Please try again.`
        } else if (err.code === 'ECONNABORTED') {
          errorMessage =
            'The request took too long. Please try asking again.'
        } else {
          errorMessage =
            'Could not connect to the backend. Make sure FastAPI is running at http://127.0.0.1:8000.'
        }
      }

      setError(errorMessage)

      setMessages((previous) => [
        ...previous,
        {
          role: 'assistant',
          text: errorMessage,
        },
      ])
    } finally {
      setLoading(false)
      textareaRef.current?.focus()
    }
  }

  function clearChat() {
    if (loading) return

    setMessages([])
    setError('')
    setQuestion('')
    textareaRef.current?.focus()
  }

  return (
    <section className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
        <div>
          <div className="mb-2 flex items-center gap-2 text-sm text-slate-500">
            <span>Workspace</span>
            <span>/</span>
            <span className="text-indigo-600">AI Assistant</span>
          </div>

          <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
            AI Business Assistant
          </h1>

          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
            Explore your business data, discover insights, and ask follow-up
            questions in natural language.
          </p>
        </div>

        <button
          type="button"
          onClick={clearChat}
          disabled={loading || messages.length === 0}
          className="inline-flex items-center justify-center gap-2 self-start rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-600 transition hover:border-red-200 hover:bg-red-50 hover:text-red-600 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Trash2 size={16} />
          Clear chat
        </button>
      </div>

      <div className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        <div className="flex items-center gap-3 border-b border-slate-200 bg-white px-4 py-4 sm:px-6">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-indigo-100 text-indigo-600">
            <Sparkles size={25} />
          </div>

          <div className="min-w-0 flex-1">
            <h2 className="font-semibold text-slate-900">
              Ask about your business data
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              AI-powered analysis of your uploaded dataset
            </p>
          </div>

          <div className="hidden items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1.5 sm:flex">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            <span className="text-xs font-medium text-emerald-700">
              Assistant ready
            </span>
          </div>
        </div>

        <div className="min-h-[400px] space-y-6 bg-slate-50/80 p-4 sm:min-h-[480px] sm:p-6">
          {messages.length === 0 && (
            <div className="mx-auto flex max-w-2xl flex-col items-center py-8 text-center sm:py-12">
              <div className="flex h-16 w-16 items-center justify-center rounded-3xl bg-indigo-100 text-indigo-600">
                <Bot size={34} />
              </div>

              <h3 className="mt-5 text-xl font-semibold text-slate-900">
                What would you like to discover?
              </h3>

              <p className="mt-2 max-w-md text-sm leading-6 text-slate-500">
                Ask questions about revenue, profit, products, regions, and
                your dataset. You can also ask follow-up questions.
              </p>

              <div className="mt-7 w-full text-left">
                <p className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  <MessageSquare size={14} />
                  Try asking
                </p>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {suggestions.map((suggestion) => (
                    <button
                      key={suggestion.label}
                      type="button"
                      onClick={() => {
                        setQuestion(suggestion.question)
                        textareaRef.current?.focus()
                      }}
                      className="group flex items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-sm text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50/60"
                    >
                      <span>{suggestion.label}</span>
                      <Send
                        size={15}
                        className="shrink-0 text-slate-400 transition group-hover:translate-x-0.5 group-hover:text-indigo-600"
                      />
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          
{messages.map((message, index) => {
  const isUser = message.role === 'user'

  return (
    <div
      key={`${index}-${message.role}`}
      className={`flex items-start gap-3 ${
        isUser ? 'justify-end' : 'justify-start'
      }`}
    >
      {!isUser && (
        <div className="mt-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-100 text-indigo-600">
          <Bot size={20} />
        </div>
      )}

      <div
        className={`min-w-0 max-w-[92%] sm:max-w-[85%] ${
          isUser ? 'flex flex-col items-end' : ''
        }`}
      >
        <p
          className={`mb-1.5 text-xs font-medium ${
            isUser ? 'text-slate-500' : 'text-indigo-700'
          }`}
        >
          {isUser ? (
  'You'
) : (
  <span className="flex items-center gap-2">
    Business Assistant

    {typeof message.ai_enhanced === 'boolean' && (
      <span
        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
          message.ai_enhanced
            ? 'bg-indigo-100 text-indigo-700'
            : 'bg-slate-100 text-slate-600'
        }`}
      >
        {message.ai_enhanced
          ? 'AI Enhanced'
          : 'Deterministic Analysis'}
      </span>
    )}
  </span>
)}
        </p>

        <div
          className={`min-w-0 rounded-2xl px-4 py-3 text-sm leading-6 ${
            isUser
              ? 'rounded-tr-md bg-indigo-600 text-white shadow-sm'
              : 'rounded-tl-md border border-slate-200 bg-white text-slate-700 shadow-sm'
          }`}
        >
          {/* Assistant or user message */}
          <div className="whitespace-pre-wrap break-words">
            <FormattedText text={message.text} />
          </div>

          {/* Charts and result table */}
          {!isUser && message.data && message.data.length > 0 && (
            <>
              <AutoChart
                data={message.data}
                question={message.question || message.text}
              />
              <ResultTable data={message.data} />
            </>
          )}

          {/* Business recommendation cards */}
          {!isUser &&
            message.recommendations &&
            message.recommendations.length > 0 && (
              <div className="mt-5 w-full min-w-0">
                <div className="mb-3 flex items-center gap-2">
                  <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-100 text-indigo-700">
                    <Lightbulb size={18} />
                  </div>

                  <div className="min-w-0">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Recommended Actions
                    </h3>
                    <p className="text-xs text-slate-500">
                      {message.recommendations.length} recommendations based
                      on your dataset
                    </p>
                  </div>
                </div>

                <div className="space-y-3">
                  {message.recommendations.map(
                    (recommendation, recommendationIndex) => {
                      const priority =
                        recommendation.priority?.toLowerCase()

                      const priorityClasses =
                        priority === 'high'
                          ? 'border-red-200 bg-red-50 text-red-700'
                          : priority === 'low'
                            ? 'border-slate-200 bg-slate-100 text-slate-600'
                            : 'border-amber-200 bg-amber-50 text-amber-700'

                      return (
                        <div
                          key={`${recommendation.title}-${recommendationIndex}`}
                          className="min-w-0 rounded-xl border border-slate-200 bg-white p-3 shadow-sm transition-shadow hover:shadow-md sm:p-4"
                        >
                          {/* Title and priority */}
                          <div className="flex flex-wrap items-start justify-between gap-2">
                            <h4 className="min-w-0 flex-1 text-sm font-semibold leading-5 text-slate-900">
                              {recommendation.title}
                            </h4>

                            <span
                              className={`shrink-0 rounded-full border px-2.5 py-1 text-xs font-semibold ${priorityClasses}`}
                            >
                              {recommendation.priority} Priority
                            </span>
                          </div>

                          {/* Recommended action */}
                          <div className="mt-3">
                            <div className="flex items-center gap-2">
                              <CheckCircle2
                                size={15}
                                className="shrink-0 text-indigo-600"
                              />
                              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                                Suggested Action
                              </p>
                            </div>

                            <p className="mt-1 break-words text-sm leading-5 text-slate-700">
                              {recommendation.action}
                            </p>
                          </div>

                          {/* Supporting evidence */}
                          <div className="mt-3 rounded-lg bg-indigo-50 p-3">
                            <p className="text-xs font-semibold text-indigo-800">
                              Supporting Evidence
                            </p>
                            <p className="mt-1 break-words text-sm leading-5 text-indigo-900">
                              {recommendation.evidence}
                            </p>
                          </div>
                        </div>
                      )
                    },
                  )}
                </div>

                {/* Recommendation summary */}
                {message.recommendation_insight && (
                  <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-3">
                    <p className="text-xs leading-5 text-slate-600">
                      {message.recommendation_insight}
                    </p>
                  </div>
                )}
              </div>
            )}

          {/* General business insight */}
          {!isUser && message.insight && (
            <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50 p-3">
              <div className="flex items-start gap-2">
                <Lightbulb
                  size={17}
                  className="mt-0.5 shrink-0 text-amber-600"
                />

                <div>
                  <p className="text-xs font-semibold text-amber-900">
                    Business Insight
                  </p>
                  <p className="mt-1 break-words text-sm leading-5 text-amber-900">
                    {message.insight}
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* Rows analyzed */}
          {!isUser && typeof message.rows_analyzed === 'number' && (
            <div className="mt-4 flex items-center gap-2 border-t border-slate-100 pt-3 text-xs text-slate-400">
              <CheckCircle2
                size={14}
                className="text-emerald-600"
              />
              Analyzed{' '}
              {message.rows_analyzed.toLocaleString('en-IN')} rows
            </div>
          )}
        </div>
      </div>

      {isUser && (
        <div className="mt-1 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-slate-200 text-slate-600">
          <User size={19} />
        </div>
      )}
    </div>
  )
})}


          {loading && (
            <div className="flex items-start gap-3">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-100 text-indigo-600">
                <Bot size={20} />
              </div>

              <div className="rounded-2xl rounded-tl-md border border-slate-200 bg-white px-4 py-3 shadow-sm">
                <div className="flex items-center gap-2 text-sm text-slate-600">
                  <LoaderCircle
                    size={17}
                    className="animate-spin text-indigo-600"
                  />
                  Analyzing your business data...
                </div>
                <p className="mt-1 text-xs text-slate-400">
                  Please wait while the assistant prepares your answer.
                </p>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {error && (
          <div
            role="alert"
            className="border-t border-red-100 bg-red-50 px-4 py-3 text-sm text-red-700 sm:px-6"
          >
            {error}
          </div>
        )}

        <form
          onSubmit={handleSubmit}
          className="border-t border-slate-200 bg-white p-4 sm:p-5"
        >
          <div className="flex items-end gap-3 rounded-2xl border border-slate-200 bg-slate-50 p-2 transition focus-within:border-indigo-300 focus-within:ring-2 focus-within:ring-indigo-100">
            <textarea
              ref={textareaRef}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (
                  event.key === 'Enter' &&
                  !event.shiftKey &&
                  !event.nativeEvent.isComposing
                ) {
                  event.preventDefault()
                  event.currentTarget.form?.requestSubmit()
                }
              }}
              placeholder="Ask a question about your business data..."
              rows={2}
              maxLength={1000}
              disabled={loading}
              aria-label="Your question"
              className="max-h-40 min-h-[52px] flex-1 resize-y bg-transparent px-3 py-3 text-sm leading-6 text-slate-800 outline-none placeholder:text-slate-400 disabled:cursor-not-allowed"
            />

            <button
              type="submit"
              disabled={loading || !question.trim()}
              className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-3 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <LoaderCircle size={17} className="animate-spin" />
              ) : (
                <Send size={17} />
              )}
              <span className="hidden sm:inline">Ask</span>
            </button>
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 px-1">
            <p className="text-xs text-slate-400">
              Press Enter to send · Shift + Enter for a new line
            </p>
            <p className="text-xs text-slate-400">{question.length}/1000</p>
          </div>
        </form>
      </div>

      <p className="flex items-center justify-center gap-2 text-center text-xs text-slate-400">
        <Database size={14} />
        Insights are generated from your currently uploaded dataset.
      </p>
    </section>
  )
}
