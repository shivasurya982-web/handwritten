import { Activity } from "lucide-react";

export default function Navbar({ backendHealth }) {
  const isChecking = backendHealth === null;
  const isApiOnline = backendHealth?.status === "healthy";
  const modes = backendHealth?.modes || {};
  const anyModelReady =
    backendHealth?.model_loaded ||
    Object.values(modes).some((m) => m && m.ready);

  const badgeStyle = isChecking
    ? "border-[#C8D9E6] bg-[#F5EFE6] text-[#567C8D]"
    : anyModelReady
    ? "border-[#567C8D]/30 bg-[#C8D9E6]/45 text-[#2F4156]"
    : isApiOnline
    ? "border-amber-300 bg-amber-50 text-amber-800"
    : "border-rose-300 bg-rose-50 text-rose-700";

  const badgeLabel = isChecking
    ? "Connecting..."
    : anyModelReady
    ? "Ready"
    : isApiOnline
    ? "Model Missing"
    : "Offline";

  return (
    <header className="sticky top-0 z-40 border-b border-[#C8D9E6]/80 bg-[#FFFFFF]/85 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-3 py-3 sm:px-6 sm:py-3.5 lg:px-8">
        <div className="flex items-center gap-3">
          <img
            src="/logo.svg"
            alt="InkSight logo"
            className="h-9 w-9 rounded-xl shadow-sm"
          />
          <span className="font-display text-lg font-bold tracking-tight text-[#2F4156] sm:text-xl">
            InkSight
          </span>
        </div>

        <div
          className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1 text-xs font-semibold ${badgeStyle}`}
        >
          <Activity className="h-3.5 w-3.5 text-[#567C8D]" />
          <span>{badgeLabel}</span>
        </div>
      </div>
    </header>
  );
}
