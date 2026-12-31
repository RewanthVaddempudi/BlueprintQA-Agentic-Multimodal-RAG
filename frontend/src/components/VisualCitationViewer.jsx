import React, { useState } from "react";
import { Eye, ZoomIn, ZoomOut, RotateCcw, MapPin } from "lucide-react";
import { API_BASE_URL } from "../api";

export default function VisualCitationViewer({
  citations,
  activeCitation,
  onSelectCitation,
}) {
  const [zoom, setZoom] = useState(1);
  const [showHighlight, setShowHighlight] = useState(false);

  if (!activeCitation) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center p-8 text-center text-slate-400">
        <div className="w-14 h-14 rounded-2xl bg-surface border border-slate-800 flex items-center justify-center mb-3">
          <Eye className="w-7 h-7 text-slate-500" />
        </div>
        <p className="text-sm font-medium text-slate-300">
          Interactive Visual Citation Viewer
        </p>
        <p className="text-xs text-slate-500 max-w-md mt-1">
          Submit a query to inspect the retrieved high-resolution PDF page with
          bounding-box highlights for the cited schematic region or table.
        </p>
      </div>
    );
  }

  const [ymin, xmin, ymax, xmax] = activeCitation.bbox || [100, 100, 900, 900];
  const boxStyle = {
    top: `${ymin / 10}%`,
    left: `${xmin / 10}%`,
    height: `${Math.max(2, (ymax - ymin) / 10)}%`,
    width: `${Math.max(2, (xmax - xmin) / 10)}%`,
  };

  const fullImageUrl = `${API_BASE_URL}${activeCitation.image_url}`;

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* Toolbar */}
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-slate-800 bg-panel/70">
        <div className="flex items-center gap-2 overflow-x-auto">
          <span className="text-xs font-semibold text-slate-300 shrink-0">
            {activeCitation.doc_name} · Page {activeCitation.page_number}
          </span>
          {citations.length > 1 && (
            <div className="flex items-center gap-1 ml-2">
              {citations.map((cit, i) => {
                const selected =
                  cit.page_number === activeCitation.page_number &&
                  cit.label === activeCitation.label;
                return (
                  <button
                    key={i}
                    type="button"
                    onClick={() => onSelectCitation(cit)}
                    className={`rounded px-2 py-0.5 text-[11px] font-medium border transition ${
                      selected
                        ? "bg-sky-500/20 border-sky-400 text-sky-200"
                        : "bg-surface border-slate-700 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    #{i + 1} p.{cit.page_number}
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setShowHighlight((v) => !v)}
            className={`px-2 py-1 rounded text-[11px] font-medium border transition ${
              showHighlight
                ? "bg-sky-500/20 border-sky-400 text-sky-200"
                : "bg-surface border-slate-700 text-slate-400 hover:text-slate-200"
            }`}
            title="Toggle bounding-box highlight"
          >
            {showHighlight ? "Box On" : "Box Off"}
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.2).toFixed(1)))}
            className="p-1.5 rounded bg-surface border border-slate-700 text-slate-300 hover:text-sky-300"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="text-xs text-slate-400 w-11 text-center">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.4, +(z + 0.2).toFixed(1)))}
            className="p-1.5 rounded bg-surface border border-slate-700 text-slate-300 hover:text-sky-300"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            className="p-1.5 rounded bg-surface border border-slate-700 text-slate-300 hover:text-sky-300"
            title="Reset zoom"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Page Canvas with Bounding Box Overlay */}
      <div className="flex-1 overflow-auto p-4 bg-canvas/80 flex justify-center items-start">
        <div
          className="relative inline-block shadow-2xl border border-slate-700/80 rounded bg-white transition-transform origin-top"
          style={{
            transform: `scale(${zoom})`,
            transformOrigin: "top center",
          }}
        >
          <img
            src={fullImageUrl}
            alt={`Page ${activeCitation.page_number}`}
            className="max-w-full h-auto block select-none"
          />
          {showHighlight && (
            <div
              style={boxStyle}
              className="absolute border-2 border-sky-400 bg-sky-400/10 rounded-sm pointer-events-none transition-all duration-300"
            >
              <div className="absolute -top-6 left-0 inline-flex items-center gap-1 rounded bg-sky-500 px-2 py-0.5 text-[10px] font-semibold text-slate-950 whitespace-nowrap shadow">
                <MapPin className="w-2.5 h-2.5" />
                <span>{activeCitation.label}</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
