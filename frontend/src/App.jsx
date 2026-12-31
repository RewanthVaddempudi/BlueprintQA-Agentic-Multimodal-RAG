import React, { useEffect, useState } from "react";
import { Cpu, Activity, BarChart3, Loader2, X } from "lucide-react";
import {
  clearDocuments,
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  queryManuals,
  runEvaluation,
  uploadManual,
} from "./api";
import ManualUploader from "./components/ManualUploader";
import ChatPanel from "./components/ChatPanel";
import VisualCitationViewer from "./components/VisualCitationViewer";
import AgentTracePanel from "./components/AgentTracePanel";

export default function App() {
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [isQuerying, setIsQuerying] = useState(false);

  const [citations, setCitations] = useState([]);
  const [activeCitation, setActiveCitation] = useState(null);
  const [trace, setTrace] = useState([]);

  const [evalReport, setEvalReport] = useState(null);
  const [isEvaluating, setIsEvaluating] = useState(false);

  const refreshState = async (preferDocId = undefined) => {
    try {
      const [h, docs] = await Promise.all([fetchHealth(), fetchDocuments()]);
      setHealth(h);
      setDocuments(docs);
      if (preferDocId !== undefined) {
        setSelectedDocId(preferDocId);
      } else if (docs.length === 1) {
        setSelectedDocId(docs[0].doc_id);
      } else if (docs.length === 0) {
        setSelectedDocId(null);
      }
    } catch {
      setHealth(null);
    }
  };

  useEffect(() => {
    refreshState();
  }, []);

  const handleUpload = async (file) => {
    const res = await uploadManual(file);
    const uploadedDocId = res?.document?.doc_id || null;
    await refreshState(uploadedDocId);
    if (res?.document) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Indexed "${res.document.doc_name}" (${res.document.page_count} pages). Active filter set to this PDF.`,
        },
      ]);
    }
  };

  const handleDeleteDoc = async (docId) => {
    try {
      await deleteDocument(docId);
      const nextSelected = selectedDocId === docId ? null : selectedDocId;
      await refreshState(nextSelected);
      setCitations([]);
      setActiveCitation(null);
    } catch {
      // ignore
    }
  };

  const handleClearAll = async () => {
    try {
      await clearDocuments();
      await refreshState(null);
      setCitations([]);
      setActiveCitation(null);
      setTrace([]);
    } catch {
      // ignore
    }
  };

  const handleSendQuery = async (queryText, imageFile) => {
    const imagePreview = imageFile ? URL.createObjectURL(imageFile) : null;
    setMessages((prev) => [
      ...prev,
      { role: "user", content: queryText, imagePreview },
    ]);
    setIsQuerying(true);

    try {
      const res = await queryManuals({
        query: queryText,
        docId: selectedDocId,
        imageFile,
      });

      const returnedCitations = res.citations || [];
      setCitations(returnedCitations);
      setActiveCitation(returnedCitations[0] || null);
      setTrace(res.trace || []);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          citations: returnedCitations,
          clarifying: Boolean(res.clarifying_question),
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            err?.response?.data?.detail ||
            err?.message ||
            "Query failed. Ensure the FastAPI backend is running on port 8001.",
        },
      ]);
    } finally {
      setIsQuerying(false);
    }
  };

  const handleRunEval = async () => {
    setIsEvaluating(true);
    try {
      const report = await runEvaluation(false);
      setEvalReport(report);
    } catch {
      setEvalReport({ status: "error" });
    } finally {
      setIsEvaluating(false);
    }
  };

  return (
    <div className="h-screen flex flex-col bg-canvas text-slate-100">
      {/* Top Header */}
      <header className="h-14 px-5 border-b border-slate-800 bg-panel flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-sky-500/20 border border-sky-400/40 flex items-center justify-center">
            <Cpu className="w-4 h-4 text-sky-400" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-slate-100">
              BlueprintQA
            </h1>
            <p className="text-[11px] text-slate-400">
              Agentic Multimodal RAG for Technical Schematics · LangGraph + CLIP + BM25
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden sm:flex items-center gap-2 rounded-lg bg-surface border border-slate-800 px-3 py-1 text-xs text-slate-300">
            <Activity
              className={`w-3.5 h-3.5 ${
                health ? "text-emerald-400" : "text-rose-400"
              }`}
            />
            <span>
              {health
                ? `${health.vlm_provider.toUpperCase()} · ${health.indexed_pages} pages`
                : "Backend Offline"}
            </span>
          </div>

          <button
            type="button"
            onClick={handleRunEval}
            disabled={isEvaluating}
            className="inline-flex items-center gap-1.5 rounded-lg bg-surface border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-sky-500/50 transition disabled:opacity-50"
          >
            {isEvaluating ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-400" />
            ) : (
              <BarChart3 className="w-3.5 h-3.5 text-sky-400" />
            )}
            <span>Run Eval</span>
          </button>
        </div>
      </header>

      {/* Evaluation Banner & Per-Query Results Table */}
      {evalReport && (
        <div className="px-5 py-2.5 bg-sky-950/50 border-b border-sky-800/60 text-xs space-y-2 max-h-56 overflow-y-auto">
          <div className="flex items-center justify-between">
            {evalReport.status === "completed" ? (
              <div className="flex flex-wrap items-center gap-4 text-sky-100">
                <span className="font-semibold text-sky-300">
                  Golden Set Eval ({evalReport.total_queries} queries):
                </span>
                <span>
                  Recall@5:{" "}
                  <strong className="text-emerald-300">
                    {(evalReport.recall_at_5 * 100).toFixed(1)}%
                  </strong>
                </span>
                <span>
                  MRR:{" "}
                  <strong className="text-sky-300">
                    {evalReport.mrr.toFixed(3)}
                  </strong>
                </span>
                <span>
                  Groundedness:{" "}
                  <strong className="text-amber-300">
                    {(evalReport.groundedness * 100).toFixed(1)}%
                  </strong>
                </span>
                {evalReport.avg_latency_ms !== undefined && (
                  <span>
                    Avg Latency:{" "}
                    <strong className="text-purple-300">
                      {evalReport.avg_latency_ms} ms
                    </strong>
                  </span>
                )}
              </div>
            ) : (
              <span className="text-amber-300">
                Eval status: {evalReport.status} (upload a PDF manual first to evaluate).
              </span>
            )}
            <button
              type="button"
              onClick={() => setEvalReport(null)}
              className="text-slate-400 hover:text-slate-200"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {evalReport.per_query && evalReport.per_query.length > 0 && (
            <div className="overflow-x-auto rounded border border-sky-900/60">
              <table className="w-full text-left text-[11px]">
                <thead className="bg-slate-900/70 text-slate-400">
                  <tr>
                    <th className="px-2.5 py-1">ID</th>
                    <th className="px-2.5 py-1">Query</th>
                    <th className="px-2.5 py-1">Hit@5</th>
                    <th className="px-2.5 py-1">RR</th>
                    <th className="px-2.5 py-1">Ground.</th>
                    <th className="px-2.5 py-1">Latency</th>
                    <th className="px-2.5 py-1">Pages</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-slate-200">
                  {evalReport.per_query.map((row) => (
                    <tr key={row.id} className="bg-slate-950/30">
                      <td className="px-2.5 py-1 font-mono text-sky-300">{row.id}</td>
                      <td className="px-2.5 py-1 max-w-xs truncate" title={row.query}>
                        {row.query}
                      </td>
                      <td className="px-2.5 py-1">
                        <span
                          className={`rounded px-1.5 py-0.5 font-medium ${
                            row.hit_at_5
                              ? "bg-emerald-500/20 text-emerald-300"
                              : "bg-rose-500/20 text-rose-300"
                          }`}
                        >
                          {row.hit_at_5 ? "PASS" : "MISS"}
                        </span>
                      </td>
                      <td className="px-2.5 py-1 font-mono">{row.reciprocal_rank}</td>
                      <td className="px-2.5 py-1 font-mono">
                        {(row.groundedness * 100).toFixed(0)}%
                      </td>
                      <td className="px-2.5 py-1 font-mono text-purple-300">
                        {row.latency_ms}ms
                      </td>
                      <td className="px-2.5 py-1 font-mono text-slate-400">
                        [{(row.top_pages || []).join(", ")}]
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Main Split Workspace */}
      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 min-h-0">
        {/* Left Panel: Uploader + Chat */}
        <section className="lg:col-span-5 border-r border-slate-800 flex flex-col min-h-0 bg-panel/40">
          <ManualUploader
            documents={documents}
            selectedDocId={selectedDocId}
            onSelectDoc={setSelectedDocId}
            onUpload={handleUpload}
            onDeleteDoc={handleDeleteDoc}
            onClearAll={handleClearAll}
          />
          <ChatPanel
            messages={messages}
            isQuerying={isQuerying}
            onSendQuery={handleSendQuery}
            onSelectCitation={setActiveCitation}
            activeCitation={activeCitation}
          />
        </section>

        {/* Right Panel: Visual Citation Viewer + Collapsible Agent Trace */}
        <section className="lg:col-span-7 flex flex-col min-h-0 bg-canvas">
          <VisualCitationViewer
            citations={citations}
            activeCitation={activeCitation}
            onSelectCitation={setActiveCitation}
          />
          <AgentTracePanel trace={trace} />
        </section>
      </main>
    </div>
  );
}
