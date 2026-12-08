import { useCallback, useEffect, useState } from "react";
import Navbar from "./components/Navbar";
import Recognizer from "./pages/Recognizer";
import { checkHealth } from "./services/predictionService";

export default function App() {
  const [backendHealth, setBackendHealth] = useState(null);

  const refreshHealth = useCallback(async () => {
    try {
      const health = await checkHealth();
      setBackendHealth(health);
    } catch {
      setBackendHealth({ status: "offline", model_loaded: false });
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    window.addEventListener("focus", refreshHealth);
    return () => {
      window.removeEventListener("focus", refreshHealth);
    };
  }, [refreshHealth]);

  return (
    <div className="studio-bg flex min-h-[100dvh] flex-col text-[#2F4156]">
      <Navbar backendHealth={backendHealth} />

      <main className="mx-auto w-full max-w-7xl flex-1 px-3 py-4 sm:px-6 sm:py-6 lg:px-8">
        <Recognizer
          backendHealth={backendHealth}
          onHealthRefresh={refreshHealth}
        />
      </main>
    </div>
  );
}
