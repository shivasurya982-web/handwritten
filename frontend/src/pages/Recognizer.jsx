import { useState } from "react";
import { ImageUp, PenTool } from "lucide-react";
import ModeSelector from "../components/ModeSelector";
import DrawingCanvas from "../components/DrawingCanvas";
import ImageUpload from "../components/ImageUpload";
import PredictionResult from "../components/PredictionResult";
import ProbabilityChart from "../components/ProbabilityChart";
import { predictByMode } from "../services/predictionService";

export default function Recognizer({ backendHealth, onHealthRefresh }) {
  const [mode, setMode] = useState("digit");
  const [inputTab, setInputTab] = useState("draw");
  const [prediction, setPrediction] = useState(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictError, setPredictError] = useState(null);

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    setPrediction(null);
    setPredictError(null);
  };

  const handlePredict = async (imageInput) => {
    setIsPredicting(true);
    setPredictError(null);
    try {
      const result = await predictByMode(mode, imageInput);
      setPrediction(result);
    } catch (err) {
      setPrediction(null);
      setPredictError(
        err?.message || "Recognition failed. Please try again."
      );
      onHealthRefresh?.();
    } finally {
      setIsPredicting(false);
    }
  };

  const handleClear = () => {
    setPrediction(null);
    setPredictError(null);
  };

  const predictedLabel =
    mode === "digit"
      ? prediction?.predicted_digit
      : mode === "character"
      ? prediction?.predicted_character
      : null;

  return (
    <div className="space-y-4 sm:space-y-5">
      <ModeSelector
        activeMode={mode}
        onChange={handleModeChange}
        modesHealth={backendHealth?.modes}
      />

      <div className="grid grid-cols-1 gap-4 sm:gap-5 lg:grid-cols-12">
        <div className="premium-card rounded-2xl p-4 sm:p-6 lg:col-span-6">
          <div className="mb-4 flex items-center gap-1 rounded-xl bg-[#F5EFE6] p-1 ring-1 ring-[#C8D9E6]/80">
            <button
              type="button"
              onClick={() => {
                setInputTab("draw");
                handleClear();
              }}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition sm:text-sm ${
                inputTab === "draw"
                  ? "bg-white text-[#2F4156] shadow-sm"
                  : "text-[#567C8D] hover:text-[#2F4156]"
              }`}
            >
              <PenTool className="h-4 w-4" />
              Draw
            </button>
            <button
              type="button"
              onClick={() => {
                setInputTab("upload");
                handleClear();
              }}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition sm:text-sm ${
                inputTab === "upload"
                  ? "bg-white text-[#2F4156] shadow-sm"
                  : "text-[#567C8D] hover:text-[#2F4156]"
              }`}
            >
              <ImageUp className="h-4 w-4" />
              Upload
            </button>
          </div>

          {inputTab === "draw" ? (
            <DrawingCanvas
              mode={mode}
              onPredict={handlePredict}
              onClear={handleClear}
              isPredicting={isPredicting}
            />
          ) : (
            <ImageUpload
              onPredict={handlePredict}
              onClear={handleClear}
              isPredicting={isPredicting}
            />
          )}
        </div>

        <div className="space-y-5 lg:col-span-6">
          <PredictionResult
            mode={mode}
            prediction={prediction}
            isPredicting={isPredicting}
            error={predictError}
          />
          <ProbabilityChart
            mode={mode}
            probabilities={prediction?.probabilities}
            topPredictions={prediction?.top_predictions}
            predictedLabel={predictedLabel}
          />
        </div>
      </div>
    </div>
  );
}
