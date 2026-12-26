import { useState } from 'react';
import { Atom, Layers } from 'lucide-react';
import { EXPERIMENTS } from './experiments/registry';

export default function App() {
  const [activeId, setActiveId] = useState(EXPERIMENTS[0].id);
  const activeExperiment = EXPERIMENTS.find((item) => item.id === activeId) ?? EXPERIMENTS[0];
  const ActiveComponent = activeExperiment.component;

  return (
    <div className="min-h-screen bg-[#0b0e14] text-slate-100">
      <header className="border-b border-slate-800/80 bg-[#0d1118]/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-2.5">
            <Atom className="h-5 w-5 text-emerald-400" />
            <h1 className="text-base font-semibold tracking-tight text-slate-100">
              科学原理可视化实验室
            </h1>
            <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-xs font-medium text-emerald-400">
              {activeExperiment.tag}
            </span>
          </div>
          <span className="text-xs text-slate-400">
            Vite · React · TypeScript · Three.js · Python
          </span>
        </div>
      </header>

      <main className="mx-auto flex max-w-6xl flex-col gap-5 px-4 py-5">
        <nav aria-label="实验目录" className="flex flex-wrap gap-2">
          {EXPERIMENTS.map((exp) => {
            const isSelected = exp.id === activeExperiment.id;
            return (
              <button
                key={exp.id}
                type="button"
                onClick={() => setActiveId(exp.id)}
                className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-sm transition ${
                  isSelected
                    ? 'border-emerald-500/60 bg-emerald-500/10 text-emerald-300'
                    : 'border-slate-800 bg-[#111620] text-slate-300 hover:border-slate-700'
                }`}
              >
                <Layers className="h-3.5 w-3.5" />
                <span>{exp.title}</span>
                {exp.status === 'planned' && (
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                    待实现
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {ActiveComponent ? (
          <ActiveComponent />
        ) : (
          <section className="rounded-xl border border-dashed border-slate-800 bg-[#111620] p-8 text-center">
            <h2 className="text-lg font-semibold text-slate-100">{activeExperiment.title}</h2>
            <p className="mx-auto mt-2 max-w-xl text-sm text-slate-400">
              {activeExperiment.summary}
            </p>
            <p className="mt-4 font-mono text-xs text-slate-500">
              实现位置：python/experiments/{activeExperiment.id}/ + web/src/experiments/
              {activeExperiment.id}/
            </p>
          </section>
        )}
      </main>
    </div>
  );
}
