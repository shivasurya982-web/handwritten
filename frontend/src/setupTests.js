import "@testing-library/jest-dom";

// Mock canvas 2D context for jsdom tests where native canvas rendering isn't installed
if (typeof HTMLCanvasElement !== "undefined") {
  HTMLCanvasElement.prototype.getContext = function () {
    return {
      fillStyle: "#FFFFFF",
      strokeStyle: "#000000",
      lineWidth: 18,
      lineCap: "round",
      lineJoin: "round",
      fillRect: () => {},
      beginPath: () => {},
      arc: () => {},
      fill: () => {},
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      getImageData: () => ({ data: new Uint8ClampedArray(280 * 280 * 4) }),
      putImageData: () => {},
    };
  };
  HTMLCanvasElement.prototype.toDataURL = function () {
    return "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
  };
}
