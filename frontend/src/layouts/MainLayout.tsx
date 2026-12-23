
import { NavLink, Outlet } from 'react-router-dom'
import {
  Activity,
  BarChart3,
  BrainCircuit,
  ChartNoAxesCombined,
  FileBarChart,
  LayoutDashboard,
  Settings,
  TrendingUp,
  Upload,
} from 'lucide-react'

const menuItems = [
  { label: 'Dashboard', path: '/', icon: LayoutDashboard },
  { label: 'Data Overview', path: '/data-overview', icon: FileBarChart },
  { label: 'Analytics', path: '/analytics', icon: ChartNoAxesCombined },
  { label: 'AI Assistant', path: '/ai-assistant', icon: BrainCircuit },
  { label: 'Forecasting', path: '/forecasting', icon: TrendingUp },
  {
    label: 'Anomaly Detection',
    path: '/anomaly-detection',
    icon: Activity,
  },
  { label: 'Business Reports', path: '/business-reports', icon: BarChart3 },
]

export default function MainLayout() {
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <aside className="fixed inset-y-0 left-0 hidden w-64 border-r border-slate-200 bg-white p-5 md:flex md:flex-col">
        <div className="mb-10 flex items-center gap-3">
          <div className="rounded-xl bg-indigo-600 p-2 text-white">
            <BrainCircuit size={25} />
          </div>
          <div>
            <h1 className="font-bold">InsightAI</h1>
            <p className="text-xs text-slate-500">Business Analyst</p>
          </div>
        </div>

        <p className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
          Workspace
        </p>

        <nav className="space-y-2">
          {menuItems.map(({ label, path, icon: Icon }) => (
            <NavLink
              key={path}
              to={path}
              end={path === '/'}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-xl px-3 py-3 text-sm font-medium transition ${
                  isActive
                    ? 'bg-indigo-50 text-indigo-700'
                    : 'text-slate-600 hover:bg-slate-100'
                }`
              }
            >
              <Icon size={19} />
              {label}
            </NavLink>
          ))}
        </nav>

        <div className="mt-auto rounded-xl bg-slate-50 p-4">
          <Settings size={19} className="mb-2 text-slate-500" />
          <p className="text-sm font-semibold">Your workspace</p>
          <p className="mt-1 text-xs text-slate-500">
            Turn business data into better decisions.
          </p>
        </div>
      </aside>

      <main className="md:ml-64">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 bg-white px-6 py-5 md:px-10">
          <div>
            <p className="text-sm text-slate-500">InsightAI / Workspace</p>
            <h2 className="mt-1 text-2xl font-bold tracking-tight">
              AI Business Analyst Assistant
            </h2>
          </div>

          <button
            type="button"
            onClick={() => {
              window.location.href = '/data-overview'
            }}
            className="flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700"
          >
            <Upload size={18} />
            Upload Dataset
          </button>
        </header>

        <div className="p-6 md:p-10">
          <Outlet />
        </div>
      </main>
    </div>
  )
}
