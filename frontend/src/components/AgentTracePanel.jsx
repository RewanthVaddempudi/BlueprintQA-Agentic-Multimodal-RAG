import React, { useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  GitBranch,
  CheckCircle2,
  RefreshCw,
  AlertTriangle,
} from "lucide-react";

export default function AgentTracePanel({ trace }) {
  const [isOpen, setIsOpen] = useState(false);

  const statusBadge = (status) => {
    if (status === "low_confidence" || status === "clarification_requested") {
      return <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />;
    }
    if (status === "retrying") {
      return <RefreshCw className="w-3.5 h-3.5 text-sky-400 shrink-0" />;
    }
    return <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />;
  };

  return (
    <div className="border-t border-slate-800 bg-panel/90">
      <button
        type="button"
        onClick={() => setIsOpen((v) => !v)}
        className="w-full flex items-center justify-between px-4 py-2.5 text-xs font-semibold uppercase tracking-wider text-slate-300 hover:bg-surface/50 transition"
      >
        <div className="flex items-center gap-2">
          <GitBranch className="w-3.5 h-3.5 text-sky-400" />
          <span>LangGraph Agent Trace</span>
          {trace.length > 0 && (
            <span className="rounded-full bg-sky-500/15 border border-sky-500/30 px-2 py-0.5 text-[10px] text-sky-300 normal-case font-medium">
              {trace.map((t) => t.node).join(" → ")}
            </span>
          )}
        </div>
        {isOpen ? (
          <ChevronDown className="w-4 h-4 text-slate-400" />
        ) : (
          <ChevronUp className="w-4 h-4 text-slate-400" />
        )}
      </button>

      {isOpen && (
        <div className="px-4 pb-3 max-h-48 overflow-y-auto space-y-2">
          {trace.length === 0 ? (
            <p className="text-xs text-slate-500 py-1">
              Run a query to inspect LangGraph node transitions (Router → Retrieve → CRAG Grade → Answer).
            </p>
          ) : (
            trace.map((step, idx) => (
              <div
                key={idx}
                className="rounded-lg bg-surface/80 border border-slate-800 px-3 py-2 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-medium text-slate-200">
                    {statusBadge(step.status)}
                    <span className="font-mono text-sky-300">{step.node}</span>
                    <span className="text-slate-400">— {step.summary}</span>
                  </div>
                </div>
                {step.details && Object.keys(step.details).length > 0 && (
                  <pre className="mt-1.5 text-[11px] text-slate-400 font-mono whitespace-pre-wrap break-words">
                    {JSON.stringify(step.details, null, 2)}
                  </pre>
                )}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
