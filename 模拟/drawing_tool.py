from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


@dataclass
class StrokePoint:
    x: float
    y: float


@dataclass
class Stroke:
    color: str
    width: int
    points: List[StrokePoint]


def _point_to_dict(p: StrokePoint) -> dict[str, float]:
    return {"x": round(p.x, 3), "y": round(p.y, 3)}


def _point_from_any(data: Any) -> StrokePoint:
    return StrokePoint(x=float(data["x"]), y=float(data["y"]))


def _evaluate_linear(a: float, b: float, t: float) -> float:
    return a * t + b


def _evaluate_quadratic(a: float, b: float, c: float, t: float) -> float:
    return a * t * t + b * t + c


def _gaussian_solve_3x3(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    m = [row[:] for row in matrix]
    v = vector[:]

    for col in range(3):
        pivot_row = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot_row][col]) < 1e-12:
            return None
        if pivot_row != col:
            m[col], m[pivot_row] = m[pivot_row], m[col]
            v[col], v[pivot_row] = v[pivot_row], v[col]

        pivot = m[col][col]
        for j in range(col, 3):
            m[col][j] /= pivot
        v[col] /= pivot

        for row in range(3):
            if row == col:
                continue
            factor = m[row][col]
            if abs(factor) < 1e-12:
                continue
            for j in range(col, 3):
                m[row][j] -= factor * m[col][j]
            v[row] -= factor * v[col]

    return v


def _fit_linear(independent: list[float], dependent: list[float]) -> tuple[list[float], list[float]] | None:
    n = len(independent)
    if n < 2:
        return None

    mean_x = sum(independent) / n
    mean_y = sum(dependent) / n
    var_x = sum((x - mean_x) ** 2 for x in independent)
    if var_x < 1e-12:
        return None

    cov_xy = sum((independent[i] - mean_x) * (dependent[i] - mean_y) for i in range(n))
    a = cov_xy / var_x
    b = mean_y - a * mean_x
    predictions = [_evaluate_linear(a, b, t) for t in independent]
    return [a, b], predictions


def _fit_quadratic(independent: list[float], dependent: list[float]) -> tuple[list[float], list[float]] | None:
    n = len(independent)
    if n < 3:
        return None

    s1 = sum(independent)
    s2 = sum(t * t for t in independent)
    s3 = sum(t * t * t for t in independent)
    s4 = sum(t * t * t * t for t in independent)
    sy = sum(dependent)
    sty = sum(independent[i] * dependent[i] for i in range(n))
    st2y = sum((independent[i] ** 2) * dependent[i] for i in range(n))

    matrix = [
        [s4, s3, s2],
        [s3, s2, s1],
        [s2, s1, float(n)],
    ]
    vector = [st2y, sty, sy]
    solved = _gaussian_solve_3x3(matrix, vector)
    if solved is None:
        return None

    a, b, c = solved
    predictions = [_evaluate_quadratic(a, b, c, t) for t in independent]
    return [a, b, c], predictions


def _fit_stats(actual: list[float], predicted: list[float]) -> dict[str, float]:
    n = len(actual)
    if n == 0:
        return {"rmse": 0.0, "max_error": 0.0, "r2": 1.0}

    errors = [actual[i] - predicted[i] for i in range(n)]
    ss_res = sum(e * e for e in errors)
    rmse = math.sqrt(ss_res / n)
    max_error = max(abs(e) for e in errors)

    mean_y = sum(actual) / n
    ss_tot = sum((y - mean_y) ** 2 for y in actual)
    if ss_tot < 1e-12:
        r2 = 1.0 if ss_res < 1e-12 else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)

    return {"rmse": rmse, "max_error": max_error, "r2": r2}


def _build_expression(dependent: str, independent: str, degree: int, coeffs: list[float]) -> str:
    if degree == 1:
        a, b = coeffs
        return f"{dependent} = {a:.6f}*{independent} + {b:.6f}"

    a, b, c = coeffs
    return f"{dependent} = {a:.6f}*{independent}^2 + {b:.6f}*{independent} + {c:.6f}"


def _best_fit_for_points(points: list[StrokePoint]) -> dict[str, Any] | None:
    if len(points) < 4:
        return None

    candidates: list[dict[str, Any]] = []
    xs = [p.x for p in points]
    ys = [p.y for p in points]

    for dependent, independent, dep_values in (
        ("y", xs, ys),
        ("x", ys, xs),
    ):
        if max(independent) - min(independent) < 1e-6:
            continue

        linear = _fit_linear(independent, dep_values)
        if linear is not None:
            coeffs, predicted = linear
            stats = _fit_stats(dep_values, predicted)
            candidates.append(
                {
                    "dependent": dependent,
                    "independent": "x" if dependent == "y" else "y",
                    "degree": 1,
                    "coefficients": coeffs,
                    "stats": stats,
                }
            )

        quadratic = _fit_quadratic(independent, dep_values)
        if quadratic is not None:
            coeffs, predicted = quadratic
            stats = _fit_stats(dep_values, predicted)
            candidates.append(
                {
                    "dependent": dependent,
                    "independent": "x" if dependent == "y" else "y",
                    "degree": 2,
                    "coefficients": coeffs,
                    "stats": stats,
                }
            )

    if not candidates:
        return None

    accepted = [
        c
        for c in candidates
        if c["stats"]["r2"] >= 0.992 and c["stats"]["max_error"] <= 1.5 and c["stats"]["rmse"] <= 0.8
    ]
    if not accepted:
        return None

    accepted.sort(
        key=lambda c: (
            c["stats"]["max_error"],
            c["stats"]["rmse"],
            1 if c["degree"] == 1 else 0,
        )
    )
    return accepted[0]


def _compress_points_to_segments(points: list[StrokePoint]) -> list[dict[str, Any]]:
    if len(points) <= 3:
        return [{"type": "polyline", "points": [_point_to_dict(p) for p in points]}]

    min_fit_points = 6
    max_fit_points = 120
    segments: list[dict[str, Any]] = []
    poly_buffer: list[StrokePoint] = []
    i = 0
    n = len(points)

    def flush_poly() -> None:
        nonlocal poly_buffer
        if not poly_buffer:
            return
        segments.append({"type": "polyline", "points": [_point_to_dict(p) for p in poly_buffer]})
        poly_buffer = []

    while i < n - 1:
        best_fit: dict[str, Any] | None = None
        best_end = -1

        max_end = min(n - 1, i + max_fit_points - 1)
        for end in range(max_end, i + min_fit_points - 2, -1):
            fit = _best_fit_for_points(points[i : end + 1])
            if fit is None:
                continue
            best_fit = fit
            best_end = end
            break

        if best_fit is None:
            poly_buffer.append(points[i])
            i += 1
            continue

        if poly_buffer:
            current = points[i]
            if abs(poly_buffer[-1].x - current.x) > 1e-9 or abs(poly_buffer[-1].y - current.y) > 1e-9:
                poly_buffer.append(current)
            flush_poly()

        coeffs = [round(float(c), 8) for c in best_fit["coefficients"]]
        stats = best_fit["stats"]
        segment_points = points[i : best_end + 1]

        segments.append(
            {
                "type": "fit",
                "start": _point_to_dict(segment_points[0]),
                "end": _point_to_dict(segment_points[-1]),
                "equation": {
                    "model": "linear" if best_fit["degree"] == 1 else "quadratic",
                    "dependent": best_fit["dependent"],
                    "independent": best_fit["independent"],
                    "coefficients": coeffs,
                    "expression": _build_expression(
                        best_fit["dependent"],
                        best_fit["independent"],
                        best_fit["degree"],
                        coeffs,
                    ),
                    "r2": round(float(stats["r2"]), 6),
                    "rmse": round(float(stats["rmse"]), 6),
                    "max_error": round(float(stats["max_error"]), 6),
                },
                "sample_count": len(segment_points),
            }
        )
        i = best_end

    poly_buffer.append(points[-1])
    flush_poly()
    return segments


def _expand_fit_segment(segment: dict[str, Any]) -> list[StrokePoint]:
    start = _point_from_any(segment["start"])
    end = _point_from_any(segment["end"])
    equation = segment.get("equation", {})

    dependent = equation.get("dependent")
    model = equation.get("model")
    coeffs = [float(v) for v in equation.get("coefficients", [])]
    sample_count = int(segment.get("sample_count", 20))
    sample_count = max(2, min(1000, sample_count))

    points: list[StrokePoint] = []

    if dependent == "y":
        t0, t1 = start.x, end.x
        for idx in range(sample_count):
            ratio = idx / (sample_count - 1)
            t = t0 + (t1 - t0) * ratio
            if model == "linear" and len(coeffs) >= 2:
                y = _evaluate_linear(coeffs[0], coeffs[1], t)
            elif model == "quadratic" and len(coeffs) >= 3:
                y = _evaluate_quadratic(coeffs[0], coeffs[1], coeffs[2], t)
            else:
                y = start.y + (end.y - start.y) * ratio
            points.append(StrokePoint(x=t, y=y))
        return points

    if dependent == "x":
        t0, t1 = start.y, end.y
        for idx in range(sample_count):
            ratio = idx / (sample_count - 1)
            t = t0 + (t1 - t0) * ratio
            if model == "linear" and len(coeffs) >= 2:
                x = _evaluate_linear(coeffs[0], coeffs[1], t)
            elif model == "quadratic" and len(coeffs) >= 3:
                x = _evaluate_quadratic(coeffs[0], coeffs[1], coeffs[2], t)
            else:
                x = start.x + (end.x - start.x) * ratio
            points.append(StrokePoint(x=x, y=t))
        return points

    return [start, end]


def _parse_stroke_from_json(stroke_data: dict[str, Any]) -> Stroke:
    color = str(stroke_data.get("color", "#000000"))
    width = int(stroke_data.get("width", 3))

    if "points" in stroke_data:
        points = [_point_from_any(p) for p in stroke_data.get("points", [])]
        return Stroke(color=color, width=width, points=points)

    points: list[StrokePoint] = []
    for segment in stroke_data.get("segments", []):
        seg_type = segment.get("type")
        if seg_type == "polyline":
            seg_points = [_point_from_any(p) for p in segment.get("points", [])]
        elif seg_type == "fit":
            seg_points = _expand_fit_segment(segment)
        else:
            continue

        for p in seg_points:
            if points and abs(points[-1].x - p.x) < 1e-9 and abs(points[-1].y - p.y) < 1e-9:
                continue
            points.append(p)

    return Stroke(color=color, width=width, points=points)


class DrawingCanvas(QWidget):
    def __init__(self, width: int = 800, height: int = 600) -> None:
        super().__init__()
        self.canvas_size = QSize(width, height)
        self.setFixedSize(self.canvas_size)

        self.background_color = QColor("#ffffff")
        self.background_image: QImage | None = None
        self.background_image_path: str | None = None

        self.pen_color = QColor("#000000")
        self.pen_width = 3

        self.strokes: List[Stroke] = []
        self._current_stroke: Stroke | None = None

        self.setMouseTracking(True)

    def set_canvas_size(self, width: int, height: int) -> None:
        self.canvas_size = QSize(width, height)
        self.setFixedSize(self.canvas_size)
        self.update()

    def set_background_color(self, color: QColor) -> None:
        self.background_color = QColor(color)
        self.update()

    def set_background_image(self, path: str) -> None:
        image = QImage(path)
        if image.isNull():
            raise ValueError("Failed to load image")
        self.background_image = image
        self.background_image_path = path
        self.update()

    def clear_background_image(self) -> None:
        self.background_image = None
        self.background_image_path = None
        self.update()

    def set_pen_color(self, color: QColor) -> None:
        self.pen_color = QColor(color)

    def set_pen_width(self, width: int) -> None:
        self.pen_width = max(1, min(50, width))

    def clear_strokes(self) -> None:
        self.strokes.clear()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return

        start = event.position()
        self._current_stroke = Stroke(
            color=self.pen_color.name(QColor.NameFormat.HexRgb),
            width=self.pen_width,
            points=[StrokePoint(x=start.x(), y=start.y())],
        )
        self.strokes.append(self._current_stroke)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._current_stroke is None:
            return
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return

        pos = event.position()
        self._current_stroke.points.append(StrokePoint(x=pos.x(), y=pos.y()))
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._current_stroke = None

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        painter.fillRect(self.rect(), self.background_color)

        if self.background_image is not None:
            painter.drawImage(0, 0, self.background_image)

        self._paint_strokes(painter)

    def _paint_strokes(self, painter: QPainter) -> None:
        for stroke in self.strokes:
            if len(stroke.points) == 0:
                continue

            pen = QPen(
                QColor(stroke.color),
                stroke.width,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            painter.setPen(pen)

            if len(stroke.points) == 1:
                p = stroke.points[0]
                painter.drawPoint(QPointF(p.x, p.y))
                continue

            for i in range(1, len(stroke.points)):
                p1 = stroke.points[i - 1]
                p2 = stroke.points[i]
                painter.drawLine(QPointF(p1.x, p1.y), QPointF(p2.x, p2.y))

    def render_to_image(self) -> QImage:
        image = QImage(self.canvas_size, QImage.Format.Format_ARGB32)
        image.fill(self.background_color)

        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self.background_image is not None:
            painter.drawImage(0, 0, self.background_image)

        self._paint_strokes(painter)
        painter.end()

        return image

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "canvas": {
                "width": self.canvas_size.width(),
                "height": self.canvas_size.height(),
                "background_color": self.background_color.name(QColor.NameFormat.HexRgb),
                "background_image": self.background_image_path,
            },
            "strokes": [
                {
                    "color": stroke.color,
                    "width": stroke.width,
                    "original_point_count": len(stroke.points),
                    "segments": _compress_points_to_segments(stroke.points),
                }
                for stroke in self.strokes
            ],
        }

    def load_from_json_dict(self, payload: dict[str, Any]) -> list[str]:
        warnings: list[str] = []
        canvas = payload.get("canvas", {})

        width = int(canvas.get("width", self.canvas_size.width()))
        height = int(canvas.get("height", self.canvas_size.height()))
        self.set_canvas_size(max(1, width), max(1, height))

        bg_hex = canvas.get("background_color")
        if isinstance(bg_hex, str):
            color = QColor(bg_hex)
            if color.isValid():
                self.background_color = color
            else:
                warnings.append(f"Invalid background color: {bg_hex}")

        bg_image = canvas.get("background_image")
        if isinstance(bg_image, str) and bg_image.strip():
            image = QImage(bg_image)
            if image.isNull():
                warnings.append(f"Background image not found: {bg_image}")
                self.background_image = None
                self.background_image_path = None
            else:
                self.background_image = image
                self.background_image_path = bg_image
        else:
            self.background_image = None
            self.background_image_path = None

        loaded_strokes: list[Stroke] = []
        for idx, stroke_obj in enumerate(payload.get("strokes", [])):
            try:
                stroke = _parse_stroke_from_json(stroke_obj)
            except Exception as exc:
                warnings.append(f"Stroke {idx} skipped: {exc}")
                continue
            if stroke.points:
                loaded_strokes.append(stroke)

        self.strokes = loaded_strokes
        self.update()
        return warnings


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RL Map Drawing Tool")
        self.resize(1200, 800)

        self.canvas = DrawingCanvas()

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(8, 8, 8, 8)
        controls_layout.setSpacing(10)

        controls_layout.addWidget(QLabel("Canvas Size"))
        size_row = QHBoxLayout()
        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, 10000)
        self.width_spin.setValue(self.canvas.canvas_size.width())
        self.height_spin = QSpinBox()
        self.height_spin.setRange(1, 10000)
        self.height_spin.setValue(self.canvas.canvas_size.height())
        apply_size_btn = QPushButton("Apply")
        apply_size_btn.clicked.connect(self.apply_canvas_size)
        size_row.addWidget(QLabel("W"))
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QLabel("H"))
        size_row.addWidget(self.height_spin)
        size_row.addWidget(apply_size_btn)
        controls_layout.addLayout(size_row)

        controls_layout.addWidget(QLabel("Background"))
        bg_row = QHBoxLayout()
        choose_bg_color_btn = QPushButton("Background Color")
        choose_bg_color_btn.clicked.connect(self.choose_background_color)
        self.bg_color_preview = self._build_color_preview(self.canvas.background_color)
        choose_bg_image_btn = QPushButton("Open Background Image")
        choose_bg_image_btn.clicked.connect(self.open_background_image)
        clear_bg_image_btn = QPushButton("Clear BG Image")
        clear_bg_image_btn.clicked.connect(self.clear_background_image)
        bg_row.addWidget(choose_bg_color_btn)
        bg_row.addWidget(self.bg_color_preview)
        bg_row.addWidget(choose_bg_image_btn)
        bg_row.addWidget(clear_bg_image_btn)
        controls_layout.addLayout(bg_row)

        controls_layout.addWidget(QLabel("Brush"))
        pen_row = QHBoxLayout()
        choose_pen_color_btn = QPushButton("Brush Color")
        choose_pen_color_btn.clicked.connect(self.choose_pen_color)
        self.pen_color_preview = self._build_color_preview(self.canvas.pen_color)
        pen_row.addWidget(choose_pen_color_btn)
        pen_row.addWidget(self.pen_color_preview)
        controls_layout.addLayout(pen_row)

        width_row = QHBoxLayout()
        width_row.addWidget(QLabel("Size (1-50)"))
        self.width_slider = QSlider(Qt.Orientation.Horizontal)
        self.width_slider.setRange(1, 50)
        self.width_slider.setValue(self.canvas.pen_width)
        self.width_slider.valueChanged.connect(self.on_brush_width_changed)
        self.width_label = QLabel(str(self.canvas.pen_width))
        width_row.addWidget(self.width_slider)
        width_row.addWidget(self.width_label)
        controls_layout.addLayout(width_row)

        actions_row = QHBoxLayout()
        clear_strokes_btn = QPushButton("Clear Lines")
        clear_strokes_btn.clicked.connect(self.canvas.clear_strokes)
        load_json_btn = QPushButton("Load JSON")
        load_json_btn.clicked.connect(self.load_from_json)
        export_btn = QPushButton("Export PNG")
        export_btn.clicked.connect(self.export_files)
        self.save_json_checkbox = QCheckBox("Save JSON")
        self.save_json_checkbox.setChecked(True)
        actions_row.addWidget(clear_strokes_btn)
        actions_row.addWidget(load_json_btn)
        actions_row.addWidget(export_btn)
        actions_row.addWidget(self.save_json_checkbox)
        controls_layout.addLayout(actions_row)

        controls_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(self.canvas)
        scroll.setWidgetResizable(False)

        main = QWidget()
        main_layout = QHBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(controls, 0)
        main_layout.addWidget(scroll, 1)

        self.setCentralWidget(main)

    def _build_color_preview(self, color: QColor) -> QFrame:
        preview = QFrame()
        preview.setFrameShape(QFrame.Shape.Box)
        preview.setFixedSize(28, 28)
        self._set_preview_color(preview, color)
        return preview

    def _set_preview_color(self, frame: QFrame, color: QColor) -> None:
        frame.setStyleSheet(f"background-color: {color.name(QColor.NameFormat.HexRgb)};")

    def apply_canvas_size(self) -> None:
        self.canvas.set_canvas_size(self.width_spin.value(), self.height_spin.value())

    def choose_background_color(self) -> None:
        color = QColorDialog.getColor(self.canvas.background_color, self, "Choose background color")
        if not color.isValid():
            return
        self.canvas.set_background_color(color)
        self._set_preview_color(self.bg_color_preview, color)

    def open_background_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not path:
            return
        try:
            self.canvas.set_background_image(path)
        except ValueError:
            QMessageBox.critical(self, "Error", "Failed to open background image.")

    def clear_background_image(self) -> None:
        self.canvas.clear_background_image()

    def choose_pen_color(self) -> None:
        color = QColorDialog.getColor(self.canvas.pen_color, self, "Choose brush color")
        if not color.isValid():
            return
        self.canvas.set_pen_color(color)
        self._set_preview_color(self.pen_color_preview, color)

    def on_brush_width_changed(self, value: int) -> None:
        self.canvas.set_pen_width(value)
        self.width_label.setText(str(value))

    def export_files(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save image",
            "map.png",
            "PNG Image (*.png)",
        )
        if not path:
            return

        image_path = Path(path)
        if image_path.suffix.lower() != ".png":
            image_path = image_path.with_suffix(".png")

        image = self.canvas.render_to_image()
        if not image.save(str(image_path), "PNG"):
            QMessageBox.critical(self, "Error", "Failed to save PNG file.")
            return

        if self.save_json_checkbox.isChecked():
            json_path = image_path.with_suffix(".json")
            payload = self.canvas.to_json_dict()
            payload["export"] = {
                "png_path": str(image_path),
                "json_path": str(json_path),
            }

            try:
                with open(json_path, "w", encoding="utf-8") as file_obj:
                    json.dump(payload, file_obj, indent=2)
            except OSError as exc:
                QMessageBox.critical(self, "Error", f"Failed to save JSON file: {exc}")
                return

            QMessageBox.information(
                self,
                "Exported",
                f"Saved:\n{image_path}\n{json_path}",
            )
            return

        QMessageBox.information(
            self,
            "Exported",
            f"Saved:\n{image_path}",
        )

    def load_from_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open JSON",
            "",
            "JSON File (*.json)",
        )
        if not path:
            return

        try:
            with open(path, "r", encoding="utf-8") as file_obj:
                payload = json.load(file_obj)
        except (OSError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "Error", f"Failed to read JSON: {exc}")
            return

        warnings = self.canvas.load_from_json_dict(payload)
        self.width_spin.setValue(self.canvas.canvas_size.width())
        self.height_spin.setValue(self.canvas.canvas_size.height())
        self._set_preview_color(self.bg_color_preview, self.canvas.background_color)

        if warnings:
            QMessageBox.warning(self, "Loaded with warnings", "\n".join(warnings[:10]))


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
