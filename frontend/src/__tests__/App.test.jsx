import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import DrawingCanvas from "../components/DrawingCanvas";

describe("DrawingCanvas component", () => {
  it("renders 280x280 canvas for digit mode, supports drawing, undo, clear, and recognize", () => {
    const onPredict = vi.fn();
    const onClear = vi.fn();

    render(<DrawingCanvas mode="digit" onPredict={onPredict} onClear={onClear} />);

    const canvas = screen.getByLabelText("Handwritten digit drawing canvas");
    expect(canvas).toHaveAttribute("width", "280");
    expect(canvas).toHaveAttribute("height", "280");

    const undoBtn = screen.getByRole("button", { name: /undo/i });
    const clearBtn = screen.getByRole("button", { name: /clear/i });
    const recognizeBtn = screen.getByRole("button", { name: /recognize/i });

    expect(undoBtn).toBeDisabled();

    fireEvent.pointerDown(canvas, { clientX: 50, clientY: 50, pointerId: 1 });
    fireEvent.pointerMove(canvas, { clientX: 80, clientY: 120, pointerId: 1 });
    fireEvent.pointerUp(canvas, { pointerId: 1 });

    expect(undoBtn).not.toBeDisabled();

    fireEvent.click(recognizeBtn);
    expect(onPredict).toHaveBeenCalledTimes(1);
    expect(onPredict.mock.calls[0][0]).toMatch(/^data:image\/png;base64,/);

    fireEvent.click(undoBtn);
    expect(undoBtn).toBeDisabled();

    fireEvent.click(clearBtn);
    expect(onClear).toHaveBeenCalledTimes(1);
  });
});

describe("InkSight Handwriting Recognition App", () => {
  beforeEach(() => {
    Object.assign(navigator, {
      clipboard: {
        writeText: vi.fn().mockResolvedValue(undefined),
      },
    });

    globalThis.fetch = vi.fn(async (url, opts) => {
      if (url.endsWith("/health")) {
        return {
          ok: true,
          json: async () => ({
            status: "healthy",
            model_loaded: true,
            model_type: "keras_cnn",
            modes: {
              digit: { ready: true, model_type: "keras_cnn" },
              number: { ready: true, model_type: "keras_cnn" },
              character: { ready: true, model_type: "keras_cnn" },
              word: { ready: true, model_type: "crnn_ctc" },
              text: { ready: true, model_type: "crnn_ctc" },
            },
          }),
        };
      }
      if (url.endsWith("/predict/digit")) {
        return {
          ok: true,
          json: async () => ({
            status: "success",
            mode: "digit",
            model_type: "keras_cnn",
            predicted_digit: 7,
            recognized_text: "7",
            confidence: 99.42,
            probabilities: Array.from({ length: 10 }, (_, d) => ({
              digit: d,
              label: String(d),
              probability: d === 7 ? 0.9942 : 0.0006,
              percentage: d === 7 ? 99.42 : 0.06,
            })),
          }),
        };
      }
      if (url.endsWith("/predict/number")) {
        return {
          ok: true,
          json: async () => ({
            status: "success",
            mode: "number",
            model_type: "keras_cnn",
            predicted_number: "20261208",
            recognized_text: "20261208",
            digit_count: 8,
            confidence: 97.5,
            digits: [
              { digit: 2, confidence: 98.1, preview_image: "data:image/png;base64,AA==" },
            ],
          }),
        };
      }
      if (url.endsWith("/predict/text")) {
        const body = JSON.parse(opts.body);
        return {
          ok: true,
          json: async () => ({
            status: "success",
            mode: body.mode,
            model_type: "crnn_ctc",
            recognized_text: "HELLO WORLD\nSTUDENT PROJECT",
            line_count: 2,
            word_count: 4,
            confidence: 94.1,
          }),
        };
      }
      return { ok: false, status: 404, json: async () => ({ error: "Not found" }) };
    });
  });

  it("predicts single digit in default mode", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Ready")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /recognize/i }));

    await waitFor(() => {
      expect(screen.getByTestId("recognized-output")).toHaveTextContent("7");
      expect(screen.getAllByText("99.42%")).toHaveLength(2);
    });
  });

  it("switches to Number and Paragraph modes and supports Copy", async () => {
    render(<App />);

    fireEvent.click(screen.getByRole("tab", { name: /^number$/i }));
    fireEvent.click(screen.getByRole("button", { name: /recognize/i }));

    await waitFor(() => {
      expect(screen.getByTestId("recognized-output")).toHaveTextContent("20261208");
    });

    fireEvent.click(screen.getByRole("tab", { name: /^paragraph$/i }));
    fireEvent.click(screen.getByRole("button", { name: /recognize/i }));

    await waitFor(() => {
      const output = screen.getByTestId("recognized-output");
      expect(output.textContent).toContain("HELLO WORLD");
      expect(output.textContent).toContain("STUDENT PROJECT");
    });

    fireEvent.click(screen.getByRole("button", { name: /copy/i }));
    await waitFor(() => {
      expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
        "HELLO WORLD\nSTUDENT PROJECT"
      );
      expect(screen.getByText("Copied!")).toBeInTheDocument();
    });
  });

  it("displays API validation error when empty canvas is submitted", async () => {
    globalThis.fetch = vi.fn(async (url) => {
      if (url.endsWith("/health")) {
        return {
          ok: true,
          json: async () => ({ status: "healthy", model_loaded: true }),
        };
      }
      if (url.endsWith("/predict/digit")) {
        return {
          ok: false,
          status: 400,
          json: async () => ({
            error: "Canvas is empty. Please draw or upload handwriting first.",
            code: "EMPTY_CANVAS",
          }),
        };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    });

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /recognize/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/canvas is empty/i);
    });
  });
});
