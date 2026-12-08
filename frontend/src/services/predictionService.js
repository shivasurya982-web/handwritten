const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "/api"
).replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message, status = 500, code = "API_ERROR") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function requestJson(endpoint, options = {}) {
  const isFormData =
    typeof FormData !== "undefined" && options.body instanceof FormData;

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${endpoint}`, {
      headers: {
        ...(isFormData ? {} : { "Content-Type": "application/json" }),
        ...(options.headers || {}),
      },
      ...options,
    });
  } catch {
    throw new ApiError(
      "Unable to reach the Flask backend server. Ensure it is running on port 5000.",
      0,
      "NETWORK_ERROR"
    );
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const message =
      data?.error ||
      (response.status >= 500
        ? "Backend Flask server is unreachable or failed to respond. Ensure backend/app.py is running on port 5000."
        : `Request failed with status ${response.status}.`);
    const code = data?.code || "HTTP_ERROR";
    throw new ApiError(message, response.status, code);
  }

  return data;
}

export function checkHealth() {
  return requestJson("/health", { method: "GET" });
}

export function getModelInfo() {
  return requestJson("/model-info", { method: "GET" });
}

export function getMetrics() {
  return requestJson("/metrics", { method: "GET" });
}

export function predictDigit(imageDataUrl) {
  return requestJson("/predict/digit", {
    method: "POST",
    body: JSON.stringify({ image: imageDataUrl }),
  });
}

const MODE_ENDPOINT = {
  digit: "/predict/digit",
  number: "/predict/number",
  character: "/predict/character",
  word: "/predict/text",
  paragraph: "/predict/text",
};

export function predictByMode(mode, imageInput) {
  const endpoint = MODE_ENDPOINT[mode] || "/predict/digit";

  if (typeof File !== "undefined" && imageInput instanceof File) {
    const formData = new FormData();
    formData.append("image", imageInput);
    if (mode === "word" || mode === "paragraph") {
      formData.append("mode", mode);
    }
    return requestJson(endpoint, {
      method: "POST",
      body: formData,
    });
  }

  const payload = { image: imageInput };
  if (mode === "word" || mode === "paragraph") {
    payload.mode = mode;
  }

  return requestJson(endpoint, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
