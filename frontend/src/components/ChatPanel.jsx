import React, { useRef, useState } from "react";
import {
  Send,
  ImagePlus,
  X,
  Bot,
  User,
  Loader2,
  MapPin,
  AlertTriangle,
} from "lucide-react";

export default function ChatPanel({
  messages,
  isQuerying,
  onSendQuery,
  onSelectCitation,
  activeCitation,
}) {
  const [input, setInput] = useState("");
  const [partImage, setPartImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const imgInputRef = useRef(null);

  const handleImagePick = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setPartImage(file);
    setPreviewUrl(URL.createObjectURL(file));
    e.target.value = "";
  };

  const clearImage = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPartImage(null);
    setPreviewUrl(null);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!input.trim() || isQuerying) return;
    onSendQuery(input.trim(), partImage);
    setInput("");
    clearImage();
  };

  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* Message List */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center px-6 text-slate-400 space-y-2">
            <Bot className="w-10 h-10 text-sky-400/80" />
            <p className="text-sm font-medium text-slate-200">
              Ask about schematics, pinouts, or upload a photo of a broken part
            </p>
            <p className="text-xs text-slate-400 max-w-sm">
              BlueprintQA routes between CLIP visual search and BM25 part-code lookup,
              verifies relevance via CRAG, and highlights exact regions on the manual page.
            </p>
          </div>
        ) : (
          messages.map((msg, idx) => (
            <div
              key={idx}
              className={`flex gap-3 ${
                msg.role === "user" ? "justify-end" : "justify-start"
              }`}
            >
              {msg.role === "assistant" && (
                <div className="w-7 h-7 rounded-lg bg-sky-500/20 border border-sky-500/30 flex items-center justify-center shrink-0 mt-0.5">
                  <Bot className="w-4 h-4 text-sky-400" />
                </div>
              )}

              <div
                className={`max-w-[85%] rounded-xl px-3.5 py-2.5 text-sm leading-relaxed ${
                  msg.role === "user"
                    ? "bg-sky-600/25 border border-sky-500/30 text-slate-100"
                    : "bg-surface border border-slate-800 text-slate-200"
                }`}
              >
                {msg.imagePreview && (
                  <img
                    src={msg.imagePreview}
                    alt="Uploaded part"
                    className="mb-2 max-h-36 rounded-lg border border-slate-700 object-contain"
                  />
                )}

                {msg.clarifying && (
                  <div className="mb-2 inline-flex items-center gap-1.5 rounded-md bg-amber-500/15 border border-amber-500/30 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                    <AlertTriangle className="w-3 h-3" />
                    <span>Clarification Needed</span>
                  </div>
                )}

                <div className="whitespace-pre-wrap">{msg.content}</div>

                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-3 pt-2.5 border-t border-slate-700/70 flex flex-wrap gap-1.5">
                    {msg.citations.map((cit, cIdx) => {
                      const isActive =
                        activeCitation &&
                        activeCitation.doc_id === cit.doc_id &&
                        activeCitation.page_number === cit.page_number &&
                        activeCitation.label === cit.label;
                      return (
                        <button
                          key={cIdx}
                          type="button"
                          onClick={() => onSelectCitation(cit)}
                          className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium border transition ${
                            isActive
                              ? "bg-sky-500/25 border-sky-400 text-sky-200"
                              : "bg-panel/80 border-slate-700 text-slate-300 hover:border-sky-500/50 hover:text-sky-200"
                          }`}
                        >
                          <MapPin className="w-3 h-3 text-sky-400" />
                          <span>
                            p.{cit.page_number} · {cit.label}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              {msg.role === "user" && (
                <div className="w-7 h-7 rounded-lg bg-slate-700/70 border border-slate-600 flex items-center justify-center shrink-0 mt-0.5">
                  <User className="w-4 h-4 text-slate-300" />
                </div>
              )}
            </div>
          ))
        )}

        {isQuerying && (
          <div className="flex items-center gap-2.5 text-xs text-slate-400 pl-1">
            <Loader2 className="w-4 h-4 animate-spin text-sky-400" />
            <span>Running LangGraph CRAG agent (Router → Retrieve → Grade → VLM)...</span>
          </div>
        )}
      </div>

      {/* Input Area */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-slate-800 p-3 bg-panel/80 space-y-2"
      >
        {previewUrl && (
          <div className="inline-flex items-center gap-2 rounded-lg bg-surface border border-slate-700 p-1.5 pr-2.5">
            <img
              src={previewUrl}
              alt="Part preview"
              className="h-10 w-10 rounded object-cover"
            />
            <span className="text-xs text-slate-300 truncate max-w-[180px]">
              {partImage?.name}
            </span>
            <button
              type="button"
              onClick={clearImage}
              className="text-slate-400 hover:text-rose-400"
              title="Remove part photo"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => imgInputRef.current?.click()}
            className="p-2.5 rounded-lg bg-surface border border-slate-700 text-slate-300 hover:text-sky-300 hover:border-sky-500/40 transition"
            title="Attach photo of broken part"
          >
            <ImagePlus className="w-4 h-4" />
          </button>
          <input
            ref={imgInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={handleImagePick}
          />

          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about a wiring diagram, part number, or fault..."
            className="flex-1 rounded-lg bg-surface border border-slate-700 px-3.5 py-2 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500"
          />

          <button
            type="submit"
            disabled={!input.trim() || isQuerying}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-2 text-sm font-medium text-slate-950 hover:bg-sky-400 transition disabled:opacity-40"
          >
            <Send className="w-4 h-4" />
            <span>Ask</span>
          </button>
        </div>
      </form>
    </div>
  );
}
