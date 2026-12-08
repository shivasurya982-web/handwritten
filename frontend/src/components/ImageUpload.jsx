import { useRef, useState } from "react";
import { Sparkles, Trash2, Upload } from "lucide-react";

export default function ImageUpload({
  onPredict,
  onClear,
  isPredicting = false,
}) {
  const inputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [fileError, setFileError] = useState(null);

  const handleFile = (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setFileError("Please select a valid image file.");
      return;
    }
    setFileError(null);
    setSelectedFile(file);
    const reader = new FileReader();
    reader.onload = () => {
      setPreviewUrl(String(reader.result || ""));
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (isPredicting) return;
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setFileError(null);
    if (inputRef.current) inputRef.current.value = "";
    onClear?.();
  };

  const handlePredict = () => {
    if (isPredicting) return;
    if (!selectedFile) {
      setFileError("Select an image first.");
      return;
    }
    onPredict(selectedFile);
  };

  return (
    <div>
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        aria-label="Upload handwritten image"
        className="hidden"
        onChange={(e) => handleFile(e.target.files?.[0])}
      />

      {!previewUrl ? (
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={handleDrop}
          className="flex min-h-[200px] w-full flex-col items-center justify-center rounded-2xl border-2 border-dashed border-[#C8D9E6] bg-[#F5EFE6]/70 p-5 text-center transition hover:border-[#567C8D] hover:bg-[#C8D9E6]/25 sm:min-h-[260px] sm:p-6"
        >
          <Upload className="mb-3 h-8 w-8 text-[#567C8D]" />
          <p className="text-sm font-semibold text-[#2F4156]">
            Drop image or click to browse
          </p>
          <p className="mt-1 text-xs text-[#567C8D]">PNG, JPG, WEBP</p>
        </button>
      ) : (
        <div className="rounded-2xl border border-[#C8D9E6] bg-[#F5EFE6] p-3">
          <img
            src={previewUrl}
            alt="Uploaded handwriting preview"
            className="mx-auto max-h-[250px] w-auto rounded-xl bg-white object-contain ring-1 ring-[#C8D9E6]"
          />
          <p className="mt-2 truncate text-center text-xs font-medium text-[#567C8D]">
            {selectedFile?.name}
          </p>
        </div>
      )}

      {fileError && (
        <p className="mt-2 text-xs font-medium text-rose-600">{fileError}</p>
      )}

      <div className="mt-4 grid grid-cols-2 gap-2.5">
        <button
          type="button"
          onClick={handleClear}
          disabled={isPredicting || (!selectedFile && !fileError)}
          className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#C8D9E6] bg-white px-3 py-2.5 text-sm font-semibold text-[#2F4156] transition hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700 disabled:cursor-not-allowed disabled:opacity-45"
        >
          <Trash2 className="h-4 w-4 text-[#567C8D]" />
          Clear
        </button>

        <button
          type="button"
          onClick={handlePredict}
          disabled={isPredicting}
          className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-gradient-to-r from-[#2F4156] to-[#567C8D] px-3 py-2.5 text-sm font-semibold text-white shadow-md shadow-[#2F4156]/20 transition hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <Sparkles className={`h-4 w-4 ${isPredicting ? "animate-spin" : ""}`} />
          {isPredicting ? "Working..." : "Recognize"}
        </button>
      </div>
    </div>
  );
}
