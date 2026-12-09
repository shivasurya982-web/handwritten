import { useCallback, useEffect, useRef, useState } from "react";
import { Eraser, Sparkles, Undo2 } from "lucide-react";

const MODE_CANVAS_CONFIG = {
  digit: { width: 280, height: 280, defaultBrush: 18, placeholder: "Write 0–9" },
  character: { width: 280, height: 280, defaultBrush: 16, placeholder: "Write A–Z or a–z" },
  number: { width: 520, height: 200, defaultBrush: 13, placeholder: "Write e.g. 2026" },
  word: { width: 520, height: 200, defaultBrush: 12, placeholder: "Write a word" },
  paragraph: { width: 560, height: 300, defaultBrush: 10, placeholder: "Write lines of text" },
};

const BRUSH_OPTIONS = [
  { label: "Fine", factor: 0.7 },
  { label: "Med", factor: 1.0 },
  { label: "Bold", factor: 1.35 },
];

export default function DrawingCanvas({
  mode = "digit",
  onPredict,
  onClear,
  isPredicting = false,
}) {
  const cfg = MODE_CANVAS_CONFIG[mode] || MODE_CANVAS_CONFIG.digit;
  const canvasWidth = cfg.width;
  const canvasHeight = cfg.height;

  const canvasRef = useRef(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef(null);
  const historyRef = useRef([]);

  const [brushFactor, setBrushFactor] = useState(1.0);
  const [canUndo, setCanUndo] = useState(false);
  const [hasStrokes, setHasStrokes] = useState(false);

  const brushSize = Math.max(4, Math.round(cfg.defaultBrush * brushFactor));

  const resetCanvasSurface = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, canvasWidth, canvasHeight);
  }, [canvasWidth, canvasHeight]);

  useEffect(() => {
    resetCanvasSurface();
    historyRef.current = [];
    setCanUndo(false);
    setHasStrokes(false);
  }, [resetCanvasSurface, mode]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const preventTouchScroll = (event) => {
      event.preventDefault();
    };

    canvas.addEventListener("touchstart", preventTouchScroll, { passive: false });
    canvas.addEventListener("touchmove", preventTouchScroll, { passive: false });

    return () => {
      canvas.removeEventListener("touchstart", preventTouchScroll);
      canvas.removeEventListener("touchmove", preventTouchScroll);
    };
  }, []);

  const getCoordinates = (event) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvasWidth / (rect.width || canvasWidth);
    const scaleY = canvasHeight / (rect.height || canvasHeight);

    const clientX =
      event.touches && event.touches.length > 0
        ? event.touches[0].clientX
        : event.clientX;
    const clientY =
      event.touches && event.touches.length > 0
        ? event.touches[0].clientY
        : event.clientY;

    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY,
    };
  };

  const saveHistorySnapshot = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const snapshot = ctx.getImageData(0, 0, canvasWidth, canvasHeight);
    historyRef.current.push(snapshot);
    if (historyRef.current.length > 30) {
      historyRef.current.shift();
    }
    setCanUndo(true);
  };

  const handlePointerDown = (event) => {
    if (isPredicting) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;

    saveHistorySnapshot();

    if (canvas.setPointerCapture && event.pointerId !== undefined) {
      try {
        canvas.setPointerCapture(event.pointerId);
      } catch {
        // Ignore if synthetic event lacks active pointer
      }
    }

    const pt = getCoordinates(event);
    isDrawingRef.current = true;
    lastPointRef.current = pt;

    ctx.strokeStyle = "#000000";
    ctx.fillStyle = "#000000";
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    setHasStrokes(true);
  };

  const handlePointerMove = (event) => {
    if (!isDrawingRef.current || isPredicting) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;

    const pt = getCoordinates(event);
    const prev = lastPointRef.current || pt;

    ctx.strokeStyle = "#000000";
    ctx.lineWidth = brushSize;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();

    lastPointRef.current = pt;
  };

  const stopDrawing = () => {
    isDrawingRef.current = false;
    lastPointRef.current = null;
  };

  const handleUndo = () => {
    if (historyRef.current.length === 0 || isPredicting) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;

    const previous = historyRef.current.pop();
    if (previous) {
      ctx.putImageData(previous, 0, 0);
    }
    const stillHasHistory = historyRef.current.length > 0;
    setCanUndo(stillHasHistory);
    setHasStrokes(stillHasHistory);
  };

  const handleClear = () => {
    if (isPredicting) return;
    resetCanvasSurface();
    historyRef.current = [];
    setCanUndo(false);
    setHasStrokes(false);
    onClear?.();
  };

  const handlePredictClick = () => {
    if (isPredicting) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dataUrl = canvas.toDataURL("image/png");
    onPredict(dataUrl);
  };

  const isSquare = canvasWidth === canvasHeight;

  return (
    <div>
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-[#567C8D]">Pen Size</span>
        <div className="flex items-center gap-1 rounded-lg bg-[#F5EFE6] p-1 ring-1 ring-[#C8D9E6]/70">
          {BRUSH_OPTIONS.map((opt) => (
            <button
              key={opt.label}
              type="button"
              onClick={() => setBrushFactor(opt.factor)}
              className={`rounded-md px-2.5 py-1 text-xs font-semibold transition ${
                brushFactor === opt.factor
                  ? "bg-[#2F4156] text-white shadow-sm"
                  : "text-[#567C8D] hover:text-[#2F4156]"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Warm Framed Writing Sheet */}
      <div className="flex flex-col items-center">
        <div className="relative flex w-full max-w-full justify-center overflow-hidden rounded-2xl border border-[#C8D9E6] bg-[#F5EFE6] p-2 shadow-inner sm:p-3">
          <canvas
            ref={canvasRef}
            width={canvasWidth}
            height={canvasHeight}
            aria-label="Handwritten digit drawing canvas"
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={stopDrawing}
            onPointerCancel={stopDrawing}
            onPointerLeave={stopDrawing}
            style={{
              aspectRatio: `${canvasWidth} / ${canvasHeight}`,
              maxWidth: isSquare ? "280px" : "100%",
            }}
            className="canvas-drawing-surface block max-h-[52dvh] w-full cursor-crosshair rounded-xl bg-white shadow-sm ring-1 ring-[#C8D9E6]"
          />
          {!hasStrokes && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center px-4 text-center">
              <span className="rounded-full bg-[#F5EFE6] px-3.5 py-1 text-xs font-medium text-[#567C8D] ring-1 ring-[#C8D9E6]/80">
                {cfg.placeholder}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Action Buttons */}
      <div className="mt-4 grid grid-cols-3 gap-2 sm:gap-2.5">
        <button
          type="button"
          onClick={handleUndo}
          disabled={!canUndo || isPredicting}
          className="inline-flex items-center justify-center gap-1 rounded-xl border border-[#C8D9E6] bg-white px-2 py-2.5 text-xs font-semibold text-[#2F4156] transition hover:bg-[#F5EFE6] disabled:cursor-not-allowed disabled:opacity-45 sm:gap-1.5 sm:px-3 sm:text-sm"
        >
          <Undo2 className="h-3.5 w-3.5 shrink-0 text-[#567C8D] sm:h-4 sm:w-4" />
          Undo
        </button>

        <button
          type="button"
          onClick={handleClear}
          disabled={isPredicting}
          className="inline-flex items-center justify-center gap-1 rounded-xl border border-[#C8D9E6] bg-white px-2 py-2.5 text-xs font-semibold text-[#2F4156] transition hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700 disabled:cursor-not-allowed disabled:opacity-45 sm:gap-1.5 sm:px-3 sm:text-sm"
        >
          <Eraser className="h-3.5 w-3.5 shrink-0 text-[#567C8D] sm:h-4 sm:w-4" />
          Clear
        </button>

        <button
          type="button"
          onClick={handlePredictClick}
          disabled={isPredicting}
          className="inline-flex items-center justify-center gap-1 rounded-xl bg-gradient-to-r from-[#2F4156] to-[#567C8D] px-2 py-2.5 text-xs font-semibold text-white shadow-md shadow-[#2F4156]/20 transition hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-60 sm:gap-1.5 sm:px-3 sm:text-sm"
        >
          <Sparkles className={`h-3.5 w-3.5 shrink-0 sm:h-4 sm:w-4 ${isPredicting ? "animate-spin" : ""}`} />
          {isPredicting ? "Working..." : "Recognize"}
        </button>
      </div>
    </div>
  );
}
