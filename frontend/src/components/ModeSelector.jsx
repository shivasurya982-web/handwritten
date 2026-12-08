import { AlignLeft, Binary, CaseSensitive, Hash, Type } from "lucide-react";

export const RECOGNITION_MODES = [
  { id: "digit", label: "Digit", icon: Hash },
  { id: "number", label: "Number", icon: Binary },
  { id: "character", label: "Letter", icon: CaseSensitive },
  { id: "word", label: "Word", icon: Type },
  { id: "paragraph", label: "Paragraph", icon: AlignLeft },
];

export default function ModeSelector({ activeMode, onChange, modesHealth }) {
  return (
    <div
      role="tablist"
      aria-label="Recognition modes"
      className="premium-card grid grid-cols-2 gap-2 rounded-2xl p-2 sm:grid-cols-3 md:grid-cols-5"
    >
      {RECOGNITION_MODES.map((mode, index) => {
        const Icon = mode.icon;
        const isActive = activeMode === mode.id;
        const healthKey = mode.id === "paragraph" ? "text" : mode.id;
        const isReady = modesHealth?.[healthKey]?.ready;
        const isLast = index === RECOGNITION_MODES.length - 1;

        return (
          <button
            key={mode.id}
            type="button"
            role="tab"
            aria-selected={isActive}
            onClick={() => onChange(mode.id)}
            className={`flex items-center justify-center gap-2 rounded-xl px-2.5 py-2.5 text-xs font-semibold transition-all sm:px-3 sm:text-sm ${
              isLast ? "col-span-2 sm:col-span-1" : ""
            } ${
              isActive
                ? "bg-[#2F4156] text-white shadow-md shadow-[#2F4156]/20"
                : "text-[#567C8D] hover:bg-[#F5EFE6] hover:text-[#2F4156]"
            }`}
          >
            <Icon className="h-4 w-4 shrink-0" />
            <span className="truncate">{mode.label}</span>
            {modesHealth && (
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  isReady
                    ? isActive
                      ? "bg-[#C8D9E6]"
                      : "bg-[#567C8D]"
                    : "bg-amber-400"
                }`}
              />
            )}
          </button>
        );
      })}
    </div>
  );
}
