
import { useState } from 'react'
import axios from 'axios'
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  LoaderCircle,
  Upload,
} from 'lucide-react'

interface DatasetResponse {
  filename: string
  rows: number
  columns: number
  column_names: string[]
  data_types: Record<string, string>
  missing_values: Record<string, number>
  duplicate_rows: number
  preview: Record<string, string>[]
  summary: Record<string, Record<string, string>>
}

const API_URL = 'http://127.0.0.1:8000'

export default function DataOverview() {
  const [dataset, setDataset] = useState<DatasetResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [fileName, setFileName] = useState('')

  async function handleUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]

    if (!file) return

    const allowedExtensions = ['.csv', '.xlsx', '.xls']
    const extension = file.name.slice(file.name.lastIndexOf('.')).toLowerCase()

    if (!allowedExtensions.includes(extension)) {
      setError('Please select a CSV or Excel file.')
      event.target.value = ''
      return
    }

    if (file.size > 25 * 1024 * 1024) {
      setError('File size must not exceed 25 MB.')
      event.target.value = ''
      return
    }

    setLoading(true)
    setError('')
    setDataset(null)
    setFileName(file.name)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await axios.post<DatasetResponse>(
        `${API_URL}/api/datasets/upload`,
        formData,
      )

      setDataset(response.data)
    } catch (err: unknown) {
      if (axios.isAxiosError(err)) {
        setError(
          err.response?.data?.detail ||
            'Could not connect to the backend. Check that FastAPI is running.',
        )
      } else {
        setError('An unexpected error occurred while processing the file.')
      }
    } finally {
      setLoading(false)
      event.target.value = ''
    }
  }

  const totalMissingValues = dataset
    ? Object.values(dataset.missing_values).reduce(
        (total, count) => total + count,
        0,
      )
    : 0

  const stats = [
    { label: 'Total Rows', value: dataset?.rows ?? '—' },
    { label: 'Total Columns', value: dataset?.columns ?? '—' },
    { label: 'Missing Values', value: totalMissingValues },
    { label: 'Duplicate Rows', value: dataset?.duplicate_rows ?? '—' },
  ]

  return (
    <section className="space-y-6">
      <div>
        <p className="text-sm text-slate-500">Workspace</p>
        <h1 className="mt-1 text-2xl font-bold text-slate-900">
          Data Overview
        </h1>
        <p className="mt-2 text-sm text-slate-500">
          Upload a business dataset to explore its structure and data quality.
        </p>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-indigo-50 p-3 text-indigo-600">
            <FileSpreadsheet size={25} />
          </div>
          <div>
            <h2 className="font-semibold text-slate-900">Upload Dataset</h2>
            <p className="mt-1 text-sm text-slate-500">
              Supported formats: CSV, XLSX and XLS. Maximum size: 25 MB.
            </p>
          </div>
        </div>

        <label className="mt-6 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 px-5 py-10 text-center transition hover:border-indigo-400 hover:bg-indigo-50/40">
          {loading ? (
            <LoaderCircle size={34} className="animate-spin text-indigo-600" />
          ) : (
            <Upload size={34} className="text-indigo-600" />
          )}

          <span className="mt-3 font-semibold text-slate-800">
            {loading ? 'Analyzing your dataset...' : 'Choose a file to upload'}
          </span>
          <span className="mt-1 text-sm text-slate-500">
            {loading ? 'Please wait' : 'Click here to browse your computer'}
          </span>

          <input
            type="file"
            accept=".csv,.xlsx,.xls"
            className="hidden"
            onChange={handleUpload}
            disabled={loading}
          />
        </label>

        {fileName && (
          <p className="mt-3 flex items-center gap-2 text-sm text-slate-600">
            <Database size={16} />
            Selected file: {fileName}
          </p>
        )}

        {error && (
          <div
            role="alert"
            className="mt-4 flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700"
          >
            <AlertCircle size={19} className="mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {dataset && (
          <div className="mt-4 flex items-center gap-2 rounded-xl bg-emerald-50 p-4 text-sm text-emerald-700">
            <CheckCircle2 size={19} />
            Dataset analyzed successfully.
          </div>
        )}
      </div>

      {dataset && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {stats.map((stat) => (
              <article
                key={stat.label}
                className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm"
              >
                <p className="text-sm font-medium text-slate-500">
                  {stat.label}
                </p>
                <p className="mt-3 text-3xl font-bold text-slate-900">
                  {typeof stat.value === 'number'
                    ? stat.value.toLocaleString()
                    : stat.value}
                </p>
              </article>
            ))}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="font-semibold text-slate-900">Column Information</h2>
            <p className="mt-1 text-sm text-slate-500">
              Data types and missing values for each column.
            </p>

            <div className="mt-5 overflow-x-auto">
              <table className="w-full min-w-[500px] text-left text-sm">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-4 py-3 font-semibold">Column</th>
                    <th className="px-4 py-3 font-semibold">Data Type</th>
                    <th className="px-4 py-3 font-semibold">Missing Values</th>
                  </tr>
                </thead>
                <tbody>
                  {dataset.column_names.map((column, index) => (
                    <tr
                      key={`${column}-${index}`}
                      className="border-t border-slate-100"
                    >
                      <td className="px-4 py-3 font-medium text-slate-800">
                        {column}
                      </td>
                      <td className="px-4 py-3 text-slate-600">
                        {dataset.data_types[column] ?? 'Unknown'}
                      </td>
                      <td className="px-4 py-3 text-slate-600">
                        {(
                          dataset.missing_values[column] ?? 0
                        ).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="font-semibold text-slate-900">Dataset Preview</h2>
            <p className="mt-1 text-sm text-slate-500">
              Showing the first {dataset.preview.length} rows of{' '}
              {dataset.rows.toLocaleString()} total rows.
            </p>

            {dataset.preview.length > 0 ? (
              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-max text-left text-sm">
                  <thead className="bg-slate-50 text-slate-600">
                    <tr>
                      {dataset.column_names.map((column, index) => (
                        <th
                          key={`${column}-${index}`}
                          className="whitespace-nowrap px-4 py-3 font-semibold"
                        >
                          {column}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {dataset.preview.map((row, rowIndex) => (
                      <tr
                        key={rowIndex}
                        className="border-t border-slate-100 hover:bg-slate-50"
                      >
                        {dataset.column_names.map((column, columnIndex) => (
                          <td
                            key={`${column}-${columnIndex}`}
                            className="max-w-64 truncate whitespace-nowrap px-4 py-3 text-slate-600"
                            title={row[column] ?? ''}
                          >
                            {row[column] ?? ''}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="mt-4 text-sm text-slate-500">
                The dataset has no data rows to preview.
              </p>
            )}
          </div>
        </>
      )}
    </section>
  )
}
