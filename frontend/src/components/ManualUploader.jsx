import React, { useRef, useState } from "react";
import { FileText, UploadCloud, Loader2, CheckCircle2, Layers, Trash2, X } from "lucide-react";

export default function ManualUploader({
  documents,
  selectedDocId,
  onSelectDoc,
  onUpload,
  onDeleteDoc,
  onClearAll,
}) {
  const fileInputRef = useRef(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState("");

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError("");
    setIsUploading(true);
    try {
      await onUpload(file);
    } catch (err) {
      setError(err?.response?.data?.detail || "Failed to index PDF manual.");
    } finally {
      setIsUploading(false);
      e.target.value = "";
    }
  };

  return (
    <div className="border-b border-slate-800 p-4 space-y-3 bg-panel/60">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
          <Layers className="w-3.5 h-3.5 text-sky-400" />
          <span>Technical Manuals</span>
        </div>
        <div className="flex items-center gap-1.5">
          {documents.length > 0 && (
            <button
              type="button"
              onClick={onClearAll}
              disabled={isUploading}
              title="Remove all indexed PDFs"
              className="inline-flex items-center gap-1 rounded-lg bg-rose-500/10 px-2 py-1.5 text-xs font-medium text-rose-300 border border-rose-500/25 hover:bg-rose-500/20 transition disabled:opacity-50"
            >
              <Trash2 className="w-3 h-3" />
              <span>Clear</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500/15 px-2.5 py-1.5 text-xs font-medium text-sky-300 border border-sky-500/30 hover:bg-sky-500/25 transition disabled:opacity-50"
          >
            {isUploading ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                <span>Indexing...</span>
              </>
            ) : (
              <>
                <UploadCloud className="w-3.5 h-3.5" />
                <span>Upload PDF</span>
              </>
            )}
          </button>
        </div>
        <input
          ref={fileInputRef}
          type="file"
          accept="application/pdf"
          className="hidden"
          onChange={handleFileChange}
        />
      </div>

      {error && (
        <div className="rounded-md bg-rose-500/10 border border-rose-500/30 px-3 py-1.5 text-xs text-rose-300">
          {error}
        </div>
      )}

      {documents.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-700/80 bg-surface/40 p-3 text-center text-xs text-slate-400">
          No manuals indexed yet. Upload a PDF schematic, wiring diagram, or repair manual.
        </div>
      ) : (
        <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto pr-1">
          {documents.length > 1 && (
            <button
              type="button"
              onClick={() => onSelectDoc(null)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium border transition ${
                selectedDocId === null
                  ? "bg-sky-500/20 border-sky-400/50 text-sky-200"
                  : "bg-surface/70 border-slate-700/70 text-slate-300 hover:border-slate-600"
              }`}
            >
              All Manuals ({documents.length})
            </button>
          )}
          {documents.map((doc) => {
            const active = selectedDocId === doc.doc_id;
            return (
              <div
                key={doc.doc_id}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs border transition ${
                  active
                    ? "bg-sky-500/20 border-sky-400/50 text-sky-200"
                    : "bg-surface/70 border-slate-700/70 text-slate-300 hover:border-slate-600"
                }`}
                title={`${doc.doc_name} (${doc.page_count} pages)`}
              >
                <button
                  type="button"
                  onClick={() => onSelectDoc(doc.doc_id)}
                  className="inline-flex items-center gap-1.5"
                >
                  <FileText className="w-3 h-3 text-sky-400 shrink-0" />
                  <span className="truncate max-w-[140px]">{doc.doc_name}</span>
                  <span className="text-[10px] text-slate-400">
                    {doc.page_count}p
                  </span>
                  <CheckCircle2 className="w-3 h-3 text-emerald-400 shrink-0" />
                </button>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteDoc(doc.doc_id);
                  }}
                  title={`Remove ${doc.doc_name}`}
                  className="ml-0.5 rounded p-0.5 text-slate-400 hover:text-rose-300 hover:bg-rose-500/15 transition"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
