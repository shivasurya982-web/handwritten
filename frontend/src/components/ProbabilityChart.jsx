import { BarChart3 } from "lucide-react";

const DEFAULT_DISTRIBUTION = Array.from({ length: 10 }, (_, digit) => ({
  digit,
  label: String(digit),
  probability: 0,
  percentage: 0,
}));

export default function ProbabilityChart({
  mode = "digit",
  probabilities,
  topPredictions,
  predictedLabel,
}) {
  const isCharacterMode = mode === "character";
  const items = isCharacterMode
    ? topPredictions || []
    : probabilities && probabilities.length === 10
    ? probabilities.map((p) => ({ ...p, label: p.label ?? String(p.digit) }))
    : DEFAULT_DISTRIBUTION;

  if (mode !== "digit" && mode !== "character") {
    return null;
  }

  if (isCharacterMode && items.length === 0) {
    return null;
  }

  const hasPrediction =
    predictedLabel !== null &&
    predictedLabel !== undefined &&
    items.some((i) => Number(i.percentage) > 0);

  return (
    <div className="premium-card rounded-2xl p-5 sm:p-6">
      <h3 className="mb-4 flex items-center gap-2 font-display text-base font-bold text-[#2F4156]">
        <BarChart3 className="h-4 w-4 text-[#567C8D]" />
        Confidence Breakdown
      </h3>

      <div className="space-y-2">
        {items.map((item) => {
          const itemLabel = String(item.label ?? item.digit);
          const isWinner = hasPrediction && itemLabel === String(predictedLabel);
          const pct = Number(item.percentage || 0);

          return (
            <div key={itemLabel} className="flex items-center gap-3">
              <span
                className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg font-mono text-xs font-bold ${
                  isWinner
                    ? "bg-[#2F4156] text-white shadow-sm"
                    : "bg-[#F5EFE6] text-[#567C8D]"
                }`}
              >
                {itemLabel}
              </span>

              <div className="relative h-4 flex-1 overflow-hidden rounded-md bg-[#F5EFE6]">
                <div
                  className={`h-full rounded-md transition-all duration-300 ${
                    isWinner
                      ? "bg-gradient-to-r from-[#2F4156] to-[#567C8D]"
                      : "bg-[#C8D9E6]"
                  }`}
                  style={{
                    width: `${Math.max(pct > 0 ? 1.5 : 0, Math.min(100, pct))}%`,
                  }}
                />
              </div>

              <span
                className={`w-16 shrink-0 text-right font-mono text-xs ${
                  isWinner ? "font-bold text-[#2F4156]" : "text-[#567C8D]"
                }`}
              >
                {pct.toFixed(2)}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
