import { useState } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  Loader2,
  Sparkles,
} from "lucide-react";

export default function PredictionResult({
  mode = "digit",
  prediction,
  isPredicting,
  error,
}) {
  const [copied, setCopied] = useState(false);

  const recognizedText =
    prediction?.recognized_text ??
    (prediction?.predicted_digit !== undefined
      ? String(prediction.predicted_digit)
      : "");

  const handleCopy = async () => {
    if (!recognizedText) return;
    try {
      await navigator.clipboard?.writeText(recognizedText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const hasConfidence =
    prediction?.confidence !== null && prediction?.confidence !== undefined;

  const isMultiLine = mode === "paragraph" || recognizedText.includes("\n");

  return (
    <div className="premium-card rounded-2xl p-5 sm:p-6">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="font-display text-lg font-bold text-[#2F4156]">
          Output
        </h2>

        {!isPredicting && prediction && recognizedText && !error && (
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#C8D9E6] bg-[#F5EFE6] px-2.5 py-1 text-xs font-semibold text-[#2F4156] transition hover:bg-[#C8D9E6]/50"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-[#567C8D]" />
                Copied!
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5 text-[#567C8D]" />
                Copy
              </>
            )}
          </button>
        )}
      </div>

      {error && (
        <div
          role="alert"
          className="animate-fade-slide-up flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
          <p>{error}</p>
        </div>
      )}

      {!error && !prediction && !isPredicting && (
        <div className="flex min-h-[190px] flex-col items-center justify-center rounded-xl border border-dashed border-[#C8D9E6] bg-[#F5EFE6]/60 p-6 text-center">
          <Sparkles className="mb-2.5 h-7 w-7 text-[#567C8D]/60" />
          <p className="text-sm font-medium text-[#567C8D]">
            Write or upload an image
          </p>
        </div>
      )}

      {!error && isPredicting && !prediction && (
        <div className="flex min-h-[190px] flex-col items-center justify-center rounded-xl border border-[#C8D9E6] bg-[#F5EFE6]/60 p-6">
          <Loader2 className="mb-3 h-7 w-7 animate-spin text-[#2F4156]" />
          <p className="text-sm font-medium text-[#2F4156]">Recognizing...</p>
        </div>
      )}

      {!error && prediction && (
        <div className="animate-fade-slide-up space-y-4">
          <div
            className={`grid grid-cols-1 gap-4 ${
              hasConfidence || prediction.preprocessed_image ? "sm:grid-cols-12" : ""
            }`}
          >
            <div
              className={`${
                hasConfidence || prediction.preprocessed_image
                  ? "sm:col-span-7"
                  : ""
              } flex flex-col justify-center rounded-xl bg-gradient-to-br from-[#2F4156] to-[#567C8D] p-5 text-white shadow-md shadow-[#2F4156]/20`}
            >
              <div
                data-testid="recognized-output"
                className={`font-bold tracking-tight ${
                  isMultiLine
                    ? "whitespace-pre-wrap break-words text-left font-mono text-sm leading-relaxed sm:text-base"
                    : recognizedText.length <= 2
                    ? "text-center text-5xl font-extrabold leading-none sm:text-6xl"
                    : "break-all text-left font-mono text-2xl leading-snug sm:break-words sm:text-3xl"
                }`}
              >
                {recognizedText}
              </div>
            </div>

            {(hasConfidence || prediction.preprocessed_image) && (
              <div className="flex flex-col justify-between gap-3 rounded-xl border border-[#C8D9E6] bg-[#F5EFE6] p-4 sm:col-span-5">
                {hasConfidence && (
                  <div>
                    <div className="flex items-center justify-between text-xs font-semibold text-[#567C8D]">
                      <span>Confidence</span>
                      <span className="font-mono font-bold text-[#2F4156]">
                        {Number(prediction.confidence).toFixed(2)}%
                      </span>
                    </div>
                    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-white ring-1 ring-[#C8D9E6]">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-[#2F4156] to-[#567C8D] transition-all duration-300"
                        style={{
                          width: `${Math.min(100, Number(prediction.confidence))}%`,
                        }}
                      />
                    </div>
                  </div>
                )}

                {prediction.preprocessed_image && (
                  <div className="flex items-center gap-3 border-t border-[#C8D9E6] pt-3">
                    <img
                      src={prediction.preprocessed_image}
                      alt="Normalized 28x28 input"
                      className="h-12 w-12 rounded-lg border border-[#C8D9E6] bg-black object-contain [image-rendering:pixelated]"
                    />
                    <span className="text-xs font-semibold text-[#567C8D]">
                      Normalized input
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>

          {Array.isArray(prediction.digits) && prediction.digits.length > 0 && (
            <div className="flex flex-wrap gap-2.5 rounded-xl border border-[#C8D9E6] bg-[#F5EFE6] p-3">
              {prediction.digits.map((item, idx) => (
                <div
                  key={idx}
                  className="flex flex-col items-center rounded-lg border border-[#C8D9E6] bg-white p-2 shadow-sm"
                >
                  <img
                    src={item.preview_image}
                    alt={`Digit ${item.digit}`}
                    className="h-9 w-9 rounded bg-black [image-rendering:pixelated]"
                  />
                  <span className="mt-1 font-mono text-xs font-bold text-[#2F4156]">
                    {item.digit}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
