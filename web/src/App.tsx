import { useEffect, useState } from 'react';
import { Atom, Layers } from 'lucide-react';
import { EXPERIMENTS, getExperimentById } from './experiments/registry';

function resolveInitialExperimentId(): string {
  if (typeof window === 'undefined') return EXPERIMENTS[0].id;
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get('exp');
  if (fromQuery && getExperimentById(fromQuery)) {
    return fromQuery;
  }
  const fromHash = window.location.hash.replace(/^#/, '');
  if (fromHash && getExperimentById(fromHash)) {
    return fromHash;
  }
  return EXPERIMENTS[0].id;
}

export default function App() {
  const [activeId, setActiveId] = useState<string>(resolveInitialExperimentId);
  const activeExperiment = EXPERIMENTS.find((item) => item.id === activeId) ?? EXPERIMENTS[0];
  const ActiveComponent = activeExperiment.component;

  useEffect(() => {
    document.title = `${activeExperiment.title} · 科学原理可视化实验室`;
    const url = new URL(window.location.href);
    url.searchParams.set('exp', activeExperiment.id);
    window.history.replaceState(null, '', url.toString());
  }, [activeExperiment]);

  return (
    <div className="min-h-screen bg-[#090c11] text-slate-100">
      <header className="border-b border-white/[0.06] bg-[#0b0f15]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <Atom className="h-4 w-4 text-emerald-400" />
            <h1 className="text-sm font-semibold tracking-tight text-slate-200">
              科学原理可视化实验室
            </h1>
          </div>

          <nav aria-label="实验切换" className="flex flex-wrap items-center gap-1.5">
            {EXPERIMENTS.map((exp) => {
              const isSelected = exp.id === activeExperiment.id;
              return (
                <button
                  key={exp.id}
                  id={`nav-exp-${exp.id}`}
                  type="button"
                  onClick={() => setActiveId(exp.id)}
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                    isSelected
                      ? 'border-emerald-400/40 bg-emerald-500/12 text-emerald-300'
                      : 'border-white/[0.06] bg-white/[0.02] text-slate-400 hover:border-white/15 hover:text-slate-200'
                  }`}
                >
                  <Layers className="h-3 w-3" />
                  <span>{exp.title}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-5">
        {ActiveComponent ? (
          <ActiveComponent />
        ) : (
          <section className="rounded-xl border border-dashed border-white/10 bg-[#10141b] p-8 text-center">
            <h2 className="text-lg font-semibold text-slate-100">{activeExperiment.title}</h2>
            <p className="mx-auto mt-2 max-w-xl text-sm text-slate-400">
              {activeExperiment.summary}
            </p>
          </section>
        )}
      </main>
    </div>
  );
}
