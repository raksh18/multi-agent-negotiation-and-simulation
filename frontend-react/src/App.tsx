
import { Link, Route, Routes, useLocation } from 'react-router-dom';
import {
  Bot,
  LayoutDashboard,
  Sparkles,
  ChevronRight,
  Activity,
} from 'lucide-react';

import ScenarioSelect from './pages/ScenarioSelect';
import Configure from './pages/Configure';
import Arena from './pages/Arena';
import Outcome from './pages/Outcome';
import VendorPricing from './pages/VendorPricing';

export default function App() {
  const location = useLocation();

  const isHome = location.pathname === '/';
  const isArena = location.pathname.startsWith('/arena/');
  const isVendor = location.pathname.startsWith('/vendor-pricing/');

  return (
    <div className="min-h-screen bg-[#0B1120] text-slate-100">

      {/* Application header */}
      <header className="sticky top-0 z-50 border-b border-slate-700/60 bg-[#0B1120]/95 backdrop-blur-xl">
        <div className="mx-auto flex min-h-[76px] max-w-[1600px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">

          {/* Brand */}
          <Link to="/" className="group flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-blue-600 shadow-lg shadow-indigo-950/40 transition-transform group-hover:scale-105">
              <Bot className="h-6 w-6 text-white" />
            </div>

            <div>
              <h1 className="text-base font-bold tracking-tight text-white sm:text-lg">
                Negotiation<span className="text-indigo-400">Arena</span>
              </h1>
              <p className="text-[10px] font-medium uppercase tracking-[0.2em] text-slate-500">
                Multi-agent intelligence
              </p>
            </div>
          </Link>

          {/* Navigation */}
          <nav className="flex items-center gap-2 sm:gap-4">
            <Link
              to="/"
              className={`flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                isHome
                  ? 'bg-indigo-500/15 text-indigo-300'
                  : 'text-slate-400 hover:bg-slate-800 hover:text-white'
              }`}
            >
              <LayoutDashboard className="h-4 w-4" />
              <span className="hidden sm:inline">Scenarios</span>
            </Link>

            <div className="hidden h-6 w-px bg-slate-700 sm:block" />

            <div className="hidden items-center gap-2 rounded-lg border border-slate-700/70 bg-slate-800/50 px-3 py-2 sm:flex">
              <Activity className={`h-3.5 w-3.5 ${
                isArena || isVendor ? 'text-emerald-400' : 'text-slate-500'
              }`} />
              <span className="text-xs font-medium text-slate-300">
                {isArena || isVendor ? 'Session workspace' : 'AI Platform'}
              </span>
            </div>
          </nav>
        </div>
      </header>

      {/* Breadcrumb */}
      {!isHome && (
        <div className="mx-auto max-w-[1600px] px-4 pt-5 sm:px-6 lg:px-8">
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <Link to="/" className="transition-colors hover:text-indigo-300">
              Scenarios
            </Link>
            <ChevronRight className="h-3 w-3" />
            <span className="flex items-center gap-1.5 text-slate-300">
              <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
              {isArena
                ? 'Negotiation Arena'
                : isVendor
                  ? 'Vendor Pricing'
                  : location.pathname.startsWith('/configure/')
                    ? 'Configuration'
                    : location.pathname.startsWith('/outcome/')
                      ? 'Outcome Report'
                      : 'Workspace'}
            </span>
          </div>
        </div>
      )}

      {/* Main content */}
      <main className="mx-auto min-h-[calc(100vh-76px)] max-w-[1600px] px-4 py-6 sm:px-6 sm:py-8 lg:px-8">
        <Routes>
          <Route path="/" element={<ScenarioSelect />} />
          <Route path="/configure/:scenarioId" element={<Configure />} />
          <Route path="/arena/:sessionId" element={<Arena />} />
          <Route path="/vendor-pricing/:pricingSessionId" element={<VendorPricing />} />
          <Route path="/outcome/:sessionId" element={<Outcome />} />
          <Route
            path="*"
            element={
              <div className="card mx-auto max-w-lg p-8 text-center">
                <h2 className="text-xl font-bold text-white">
                  Page not found
                </h2>
                <p className="mt-2 text-sm text-slate-400">
                  The page you're looking for doesn't exist.
                </p>
                <Link to="/" className="btn-primary mt-5">
                  Back to scenarios
                </Link>
              </div>
            }
          />
        </Routes>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/70 px-4 py-4 text-center">
        <p className="text-xs text-slate-500">
          Negotiation Arena · AI-powered multi-agent simulation platform
        </p>
      </footer>
    </div>
  );
}
