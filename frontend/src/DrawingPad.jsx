import { useRef } from "react";

export default function DrawingPad({ onDrawing }) {
  const canvas = useRef(null);
  const drawing = useRef(false);

  function point(event) {
    const bounds = canvas.current.getBoundingClientRect();
    return [
      (event.clientX - bounds.left) * canvas.current.width / bounds.width,
      (event.clientY - bounds.top) * canvas.current.height / bounds.height,
    ];
  }

  function finish() {
    if (!drawing.current) return;
    drawing.current = false;
    const context = canvas.current.getContext("2d");
    const { data } = context.getImageData(0, 0, 280, 280);
    let left = 280, top = 280, right = -1, bottom = -1;
    for (let y = 0; y < 280; y++) {
      for (let x = 0; x < 280; x++) {
        if (data[(y * 280 + x) * 4 + 3] > 0) {
          left = Math.min(left, x); right = Math.max(right, x);
          top = Math.min(top, y); bottom = Math.max(bottom, y);
        }
      }
    }
    if (right < 0) return;
    const small = document.createElement("canvas");
    small.width = 28;
    small.height = 28;
    const target = small.getContext("2d");
    target.fillStyle = "black";
    target.fillRect(0, 0, 28, 28);
    const width = right - left + 1, height = bottom - top + 1;
    const scale = 20 / Math.max(width, height);
    target.drawImage(canvas.current, left, top, width, height,
      (28 - width * scale) / 2, (28 - height * scale) / 2, width * scale, height * scale);
    const pixels = Array.from(target.getImageData(0, 0, 28, 28).data)
      .filter((_, index) => index % 4 === 0);
    onDrawing({ pixels, image: small.toDataURL("image/png") });
  }

  return (
    <article className="image-panel drawing-panel">
      <header className="image-heading">
        <h2>Dessiner un chiffre</h2>
        <button type="button" className="secondary-button" onClick={() => {
          canvas.current.getContext("2d").clearRect(0, 0, 280, 280);
          onDrawing(null);
        }}>Effacer</button>
      </header>
      <div className="image-stage drawing-stage">
      <canvas ref={canvas} width="280" height="280" aria-label="Zone de dessin"
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          const context = canvas.current.getContext("2d");
          context.strokeStyle = "white";
          context.lineWidth = 22;
          context.lineCap = "round";
          context.lineJoin = "round";
          context.beginPath();
          const [x, y] = point(event);
          context.moveTo(x, y);
          context.lineTo(x + 0.01, y);
          context.stroke();
          drawing.current = true;
        }}
        onPointerMove={(event) => {
          if (!drawing.current) return;
          const [x, y] = point(event);
          const context = canvas.current.getContext("2d");
          context.lineTo(x, y);
          context.stroke();
        }}
        onPointerUp={finish} onPointerCancel={finish} />
      </div>
    </article>
  );
}
