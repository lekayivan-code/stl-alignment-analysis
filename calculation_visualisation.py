#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import struct
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------
# STL helpers
# ---------------------------
def is_binary_stl(file_path: Path) -> bool:
    try:
        with open(file_path, "rb") as f:
            header = f.read(80)
            if len(header) < 80:
                return False
            count_bytes = f.read(4)
            if len(count_bytes) != 4:
                return False
            num_triangles = struct.unpack("<I", count_bytes)[0]
            expected_size = 84 + num_triangles * 50
            actual_size = file_path.stat().st_size
            if actual_size == expected_size:
                return True
            header_text = header.decode("utf-8", errors="ignore").strip().lower()
            return not header_text.startswith("solid")
    except OSError:
        return False


def load_ascii_stl(file_path: Path):
    vertices = []
    faces = []
    current_face = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip().lower()
            if stripped.startswith("vertex"):
                parts = stripped.split()
                if len(parts) >= 4:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    current_face.append(len(vertices) - 1)
            elif stripped.startswith("endfacet"):
                if len(current_face) == 3:
                    faces.append(tuple(current_face))
                current_face = []
    if not vertices or not faces:
        raise ValueError(f"Не удалось прочитать ASCII STL: {file_path}")
    return np.array(vertices, dtype=float), np.array(faces, dtype=np.int64)


def load_binary_stl(file_path: Path):
    with open(file_path, "rb") as f:
        header = f.read(80)
        count_bytes = f.read(4)
        if len(count_bytes) != 4:
            raise ValueError("Файл слишком короткий для бинарного STL")
        num_triangles = struct.unpack("<I", count_bytes)[0]
        expected_size = 84 + num_triangles * 50
        actual_size = file_path.stat().st_size
        if actual_size < expected_size:
            raise ValueError("Файл короче ожидаемого для бинарного STL")

        vertices = np.zeros((num_triangles * 3, 3), dtype=float)
        faces = np.zeros((num_triangles, 3), dtype=np.int64)
        for tri_index in range(num_triangles):
            data = f.read(50)
            if len(data) != 50:
                raise ValueError("Ошибка чтения треугольников в бинарном STL")
            _, _, _, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, _ = struct.unpack("<12fH", data)
            base = tri_index * 3
            vertices[base + 0] = [v0x, v0y, v0z]
            vertices[base + 1] = [v1x, v1y, v1z]
            vertices[base + 2] = [v2x, v2y, v2z]
            faces[tri_index] = (base, base + 1, base + 2)
    return vertices, faces


def uniquify_mesh(vertices: np.ndarray, faces: np.ndarray, decimals: int = 6):
    rounded = np.round(vertices, decimals=decimals)
    unique_vertices, inverse = np.unique(rounded, axis=0, return_inverse=True)
    unique_faces = inverse[faces]
    return unique_vertices, unique_faces


def load_stl(file_path: str | Path):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if is_binary_stl(path):
        vertices, faces = load_binary_stl(path)
    else:
        vertices, faces = load_ascii_stl(path)
    unique_vertices, unique_faces = uniquify_mesh(vertices, faces)
    print(f"Загружено {len(unique_vertices)} уникальных вершин и {len(unique_faces)} треугольников из {path.name}")
    return unique_vertices, unique_faces


# ---------------------------
# Section extraction
# ---------------------------
def extract_section_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    z_level: float,
    eps: float = 1e-6,
    band: float = 0.5,
):
    """
    Извлекает точки профиля для сечения z = z_level.
    Для устойчивости к разной плотности точек допускается слой band.
    Возвращает массив (N, 2) в координатах (X, Y).
    """
    points = []

    for face in faces:
        p0, p1, p2 = vertices[face]
        z_values = np.array([p0[2], p1[2], p2[2]], dtype=float)

        # Если весь треугольник слишком далеко от заданного сечения, пропускаем
        if np.all(z_values > z_level + band) or np.all(z_values < z_level - band):
            continue

        # Проверяем каждое ребро на пересечение с плоскостью
        edges = [(p0, p1), (p1, p2), (p2, p0)]
        for a, b in edges:
            za, zb = float(a[2]), float(b[2])
            if abs(zb - za) <= eps:
                continue

            # Пересечение ребра с плоскостью z_level
            if (za - z_level) * (zb - z_level) <= 0:
                t = (z_level - za) / (zb - za)
                if 0.0 <= t <= 1.0:
                    inter = a + t * (b - a)
                    points.append(inter[:2])

            # Также добавляем точки, если вершины лежат в окрестности плоскости
            elif abs(za - z_level) <= band or abs(zb - z_level) <= band:
                if abs(za - z_level) <= band:
                    points.append(a[:2])
                if abs(zb - z_level) <= band:
                    points.append(b[:2])

    if not points:
        return np.empty((0, 2), dtype=float)

    points = np.round(np.asarray(points, dtype=float), decimals=8)
    points = np.unique(points, axis=0)
    return points


def prepare_profile(points: np.ndarray, n_samples: int = 300):
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Профиль должен быть массивом формы (N, 2)")
    if len(pts) == 0:
        return pts

    # Убираем дубли и сортируем по X
    pts = np.unique(np.round(pts, decimals=8), axis=0)
    order = np.argsort(pts[:, 0])
    pts = pts[order]

    # Если у нас есть повторяющиеся X, берём медиану Y для каждого X
    uniq_x = np.unique(np.round(pts[:, 0], decimals=8))
    ys = []
    for x in uniq_x:
        mask = np.isclose(pts[:, 0], x, atol=1e-8)
        ys.append(np.median(pts[mask, 1]))

    pts = np.column_stack([uniq_x, np.array(ys, dtype=float)])

    if len(pts) < 3:
        return pts

    # Удаляем края профиля, где обычно больше шума и выбросов.
    x_min = float(pts[:, 0].min())
    x_max = float(pts[:, 0].max())
    x_span = x_max - x_min
    if x_span > 0:
        margin = max(0.02 * x_span, 2.0)
        mask = (pts[:, 0] >= x_min + margin) & (pts[:, 0] <= x_max - margin)
        pts = pts[mask]

    if len(pts) < 3:
        return pts

    # Ресэмплирование на регулярную сетку для сравнения профилей разной плотности
    x_min = float(pts[:, 0].min())
    x_max = float(pts[:, 0].max())
    if x_max <= x_min:
        return pts

    x_grid = np.linspace(x_min, x_max, max(80, min(n_samples, 1000)))
    y_grid = np.interp(x_grid, pts[:, 0], pts[:, 1])

    # Сглаживание и лёгкий выбросоустойчивый фильтр.
    if len(y_grid) >= 5:
        kernel = np.array([1, 2, 3, 2, 1], dtype=float)
        kernel /= kernel.sum()
        y_grid = np.convolve(y_grid, kernel, mode="same")

    # При необходимости повторно убираем аномальные выбросы.
    y_grid = np.asarray(y_grid, dtype=float)
    if len(y_grid) >= 5:
        med = np.median(y_grid)
        mad = np.median(np.abs(y_grid - med))
        if np.isfinite(mad) and mad > 0:
            mask = np.abs(y_grid - med) <= 6.0 * mad
            if np.sum(mask) >= 0.6 * len(y_grid):
                y_grid = y_grid[mask]
                x_grid = x_grid[mask]

    # Не режем профиль по центральной части: важные боковые участки
    # должны оставаться доступными для аппроксимации.
    return np.column_stack([x_grid, y_grid])


def choose_slice_candidates(z_level: float, z_min: float, z_max: float, count: int = 7):
    """
    Возвращает список значений Z для поиска сечения рядом с запрошенным уровнем.
    Сначала пробуется именно запрошенный уровень, затем — ближайшие варианты.
    """
    z_level = float(z_level)
    z_min = float(z_min)
    z_max = float(z_max)

    if not np.isfinite(z_level) or z_min > z_max:
        return [z_level]

    # Сначала пробуем запрошенный уровень, если он доступен.
    if z_min - 1e-6 <= z_level <= z_max + 1e-6:
        preferred = round(z_level, 6)
    else:
        preferred = round(float(np.clip(z_level, z_min, z_max)), 6)

    candidates = [preferred]

    # Дополнительные кандидаты только рядом с нужным уровнем.
    span = max(0.2, min(1.0, (z_max - z_min) / 50.0))
    offsets = np.linspace(-span, span, count)
    for offset in offsets:
        cand = round(float(z_level + offset), 6)
        if z_min - 1e-6 <= cand <= z_max + 1e-6 and cand not in candidates:
            candidates.append(cand)

    # Сортируем так, чтобы первым был именно запрошенный / ближайший вариант.
    candidates = sorted(set(candidates), key=lambda x: (abs(x - preferred), x))
    return candidates


# ---------------------------
# Alignment helpers
# ---------------------------
def rotate_points_2d(points: np.ndarray, angle: float):
    c = np.cos(angle)
    s = np.sin(angle)
    R = np.array([[c, -s], [s, c]], dtype=float)
    return points @ R.T


def principal_direction(points: np.ndarray):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return np.array([1.0, 0.0])
    centered = pts - np.mean(pts, axis=0)
    cov = np.cov(centered.T)
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, np.argmax(vals)]
    norm = np.linalg.norm(axis)
    if norm == 0:
        return np.array([1.0, 0.0])
    return axis / norm


def rough_align_profile(scan_profile: np.ndarray, nominal_profile: np.ndarray):
    """
    Грубое совмещение: сдвиг по центру и поворот по направлению профиля.
    """
    scan = prepare_profile(scan_profile)
    nominal = prepare_profile(nominal_profile)

    scan_center = np.mean(scan, axis=0)
    nominal_center = np.mean(nominal, axis=0)

    scan_shifted = scan - scan_center
    nominal_shifted = nominal - nominal_center

    scan_dir = principal_direction(scan_shifted)
    nominal_dir = principal_direction(nominal_shifted)

    scan_angle = np.arctan2(scan_dir[1], scan_dir[0])
    nominal_angle = np.arctan2(nominal_dir[1], nominal_dir[0])
    angle = nominal_angle - scan_angle

    aligned = rotate_points_2d(scan_shifted, angle) + nominal_center
    return aligned


def exact_align_profile(scan_profile: np.ndarray, nominal_profile: np.ndarray, iterations: int = 6):
    """
    Точное совмещение 2D-профилей методом Kabsch/наименьших квадратов.
    """
    src = np.asarray(scan_profile, dtype=float).copy()
    tgt = np.asarray(nominal_profile, dtype=float)

    for _ in range(iterations):
        # Поиск ближайших соседей
        diff = src[:, None, :] - tgt[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        idx = np.argmin(dists, axis=1)
        tgt_matched = tgt[idx]

        src_mean = np.mean(src, axis=0)
        tgt_mean = np.mean(tgt_matched, axis=0)

        src_c = src - src_mean
        tgt_c = tgt_matched - tgt_mean

        H = src_c.T @ tgt_c
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = tgt_mean - R @ src_mean
        src = src @ R.T + t

    return src


# ---------------------------
# Fitting and metrics
# ---------------------------
def fit_polynomial(points: np.ndarray, degree: int = 6):
    pts = prepare_profile(points)
    if len(pts) < degree + 1:
        degree = max(1, len(pts) - 1)

    x = pts[:, 0]
    y = pts[:, 1]

    if np.allclose(x, x[0]):
        return None

    coeffs = np.polyfit(x, y, degree)
    return coeffs


def fit_piecewise_polynomial(points: np.ndarray, degree: int = 3, segments: int = 8):
    """
    Аппроксимирует профиль несколькими локальными полиномами.
    Для сечений с разной кривизной это обычно точнее, чем один полином по всему профилю.
    """
    pts = prepare_profile(points)
    if len(pts) < 3:
        return None

    x = pts[:, 0]
    y = pts[:, 1]
    if np.allclose(x, x[0]):
        return None

    fit_degree = max(1, min(int(degree), 5))
    min_points_per_segment = max(fit_degree + 2, 18)
    max_segments = max(1, len(pts) // min_points_per_segment)
    segments = max(2, min(int(segments), max_segments))

    piecewise = []
    split_indices = np.linspace(0, len(pts), segments + 1, dtype=int)

    for i in range(segments):
        start = split_indices[i]
        end = split_indices[i + 1]
        if end - start < fit_degree + 1:
            continue

        x_seg = x[start:end]
        y_seg = y[start:end]
        if np.allclose(x_seg, x_seg[0]):
            continue

        coeffs = np.polyfit(x_seg, y_seg, min(fit_degree, len(x_seg) - 1))
        piecewise.append((float(x_seg[0]), float(x_seg[-1]), coeffs))

    if not piecewise:
        coeffs = np.polyfit(x, y, min(fit_degree, len(x) - 1))
        return [(float(x.min()), float(x.max()), coeffs)]

    return piecewise


def fit_branchwise_polynomials(points: np.ndarray, degree: int = 6):
    """
    Аппроксимирует только боковые ключевые области профиля.
    Для нужных участков сначала делается локальная аппроксимация по данным,
    а заданные пользователем полиномы используются как запасной вариант.
    """
    pts = prepare_profile(points)
    if len(pts) < 5:
        return None

    x = pts[:, 0]
    y = pts[:, 1]
    if np.allclose(x, x[0]):
        return None

    # Основные интервалы для анализа (по x).
    target_segments = [
        (-50.0, -20.0),
        (20.0, 50.0),
    ]

    # Если у профиля есть точки именно в этих диапазонах — делаем по ним
    # реальную локальную аппроксимацию.
    explicit_segments = [
        (-50.0, -35.0, np.array([
            1e-09, -2e-07, 1e-05, -0.0003, 0.0012, 0.3916, 19.398
        ], dtype=float)),
        (-35.0, -20.0, np.array([
            -5e-09, 7e-07, -4e-05, 0.0011, -0.0181, 0.5019, 18.727
        ], dtype=float)),
        (20.0, 35.0, np.array([
            -3e-08, 1e-05, -0.0021, 0.1822, -8.9654, 235.78, -2568.5
        ], dtype=float)),
        (35.0, 50.0, np.array([
            -9e-08, 4e-05, -0.0057, 0.4896, -23.389, 594.02, -6246.5
        ], dtype=float)),
    ]

    piecewise = []
    for left, right in target_segments:
        mask = (x >= left) & (x <= right)
        if np.sum(mask) < degree + 1:
            mask = (x >= left - 5.0) & (x <= right + 5.0)
        if np.sum(mask) >= degree + 1:
            coeffs = np.polyfit(
                x[mask],
                y[mask],
                min(int(degree), int(np.sum(mask) - 1)),
            )
            piecewise.append((float(left), float(right), coeffs))

    # Если локальная аппроксимация не сработала, используем явные полиномы.
    if not piecewise:
        for left, right, coeffs in explicit_segments:
            mask = (x >= left) & (x <= right)
            if np.sum(mask) >= 2:
                piecewise.append((float(left), float(right), coeffs))

    if not piecewise:
        return fit_piecewise_polynomial(pts, degree=degree, segments=4)

    return piecewise


def build_branch_mask(x_grid: np.ndarray):
    x = np.asarray(x_grid, dtype=float)
    mask = ((x >= -50.0) & (x <= -20.0)) | ((x >= 20.0) & (x <= 50.0))
    if not np.any(mask):
        mask = (x <= -20.0) | (x >= 20.0)
    return mask


def evaluate_polynomial(coeffs: np.ndarray, x_grid: np.ndarray):
    if coeffs is None:
        return None
    return np.polyval(coeffs, x_grid)


def evaluate_piecewise_polynomial(piecewise_fits, x_grid: np.ndarray):
    if not piecewise_fits:
        return None

    x_grid = np.asarray(x_grid, dtype=float)
    y = np.full_like(x_grid, np.nan, dtype=float)

    for left, right, coeffs in piecewise_fits:
        mask = (x_grid >= left) & (x_grid <= right)
        if np.any(mask):
            y[mask] = np.polyval(coeffs, x_grid[mask])

    # На случай, если на краях есть пустые точки, заполняем ближайшим сегментом.
    if np.any(np.isnan(y)):
        for i, x_val in enumerate(x_grid):
            if np.isnan(y[i]):
                nearest = None
                nearest_dist = np.inf
                for left, right, coeffs in piecewise_fits:
                    dist = min(abs(x_val - left), abs(x_val - right))
                    if dist < nearest_dist:
                        nearest_dist = dist
                        nearest = coeffs
                if nearest is not None:
                    y[i] = np.polyval(nearest, x_val)

    return y


def compute_metrics(y_scan: np.ndarray, y_nom: np.ndarray):
    err = np.asarray(y_scan) - np.asarray(y_nom)
    abs_err = np.abs(err)

    if len(err) == 0:
        return {
            "mean_signed": np.nan,
            "mean_abs": np.nan,
            "std_abs": np.nan,
            "rms": np.nan,
            "max_abs": np.nan,
            "p95_abs": np.nan,
        }

    return {
        "mean_signed": float(np.mean(err)),
        "mean_abs": float(np.mean(abs_err)),
        "std_abs": float(np.std(abs_err, ddof=1)) if len(abs_err) > 1 else 0.0,
        "rms": float(np.sqrt(np.mean(err ** 2))),
        "max_abs": float(np.max(abs_err)),
        "p95_abs": float(np.quantile(abs_err, 0.95)),
    }


# ---------------------------
# Visualization
# ---------------------------
def plot_section_result(result: dict, save_path: str | Path | None = None):
    scan = result["scan_profile"]
    nom = result["nominal_profile"]
    rough = result["rough_profile"]
    exact = result["aligned_profile"]
    x_grid = result["x_grid"]
    y_scan = result["y_scan"]
    y_nom = result["y_nom"]
    err = result["error_profile"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Сечение z = {result['z_level']:.3f} мм", fontsize=14)

    # left top: profiles before/after alignment
    axes[0, 0].scatter(scan[:, 0], scan[:, 1], s=15, color="tab:red", alpha=0.7, label="scan")
    axes[0, 0].scatter(nom[:, 0], nom[:, 1], s=12, color="tab:blue", alpha=0.7, label="nominal")
    axes[0, 0].scatter(rough[:, 0], rough[:, 1], s=10, color="tab:green", alpha=0.6, label="rough aligned")
    axes[0, 0].scatter(exact[:, 0], exact[:, 1], s=10, color="tab:purple", alpha=0.6, label="exact aligned")
    axes[0, 0].set_title("Профили до/после совмещения")
    axes[0, 0].set_xlabel("X, мм")
    axes[0, 0].set_ylabel("Y, мм")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(loc="best")

    # right top: polynomial fits
    valid_mask = build_branch_mask(x_grid)
    axes[0, 1].plot(x_grid[valid_mask], y_scan[valid_mask], color="tab:red", linewidth=2, label="scan fit")
    axes[0, 1].plot(x_grid[valid_mask], y_nom[valid_mask], color="tab:blue", linewidth=2, label="nominal fit")
    axes[0, 1].scatter(scan[:, 0], scan[:, 1], s=8, color="tab:red", alpha=0.3)
    axes[0, 1].scatter(nom[:, 0], nom[:, 1], s=8, color="tab:blue", alpha=0.3)
    axes[0, 1].set_title("Аппроксимация профилей")
    axes[0, 1].set_xlabel("X, мм")
    axes[0, 1].set_ylabel("Y, мм")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(loc="best")

    # left bottom: error profile
    valid_mask = build_branch_mask(x_grid)
    axes[1, 0].plot(x_grid[valid_mask], err[valid_mask], color="black", linewidth=1.5)
    axes[1, 0].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[1, 0].set_title("Отклонение ΔY = Yscan - Ynom")
    axes[1, 0].set_xlabel("X, мм")
    axes[1, 0].set_ylabel("ΔY, мм")
    axes[1, 0].grid(True, alpha=0.3)

    # right bottom: metrics panel
    metrics = result["metrics"]
    axes[1, 1].axis("off")
    text = (
        f"Среднее (signed): {metrics['mean_signed']:.6f}\n"
        f"Среднее |e|:      {metrics['mean_abs']:.6f}\n"
        f"СКО |e|:          {metrics['std_abs']:.6f}\n"
        f"RMS:              {metrics['rms']:.6f}\n"
        f"Max |e|:          {metrics['max_abs']:.6f}\n"
        f"P95 |e|:          {metrics['p95_abs']:.6f}"
    )
    axes[1, 1].text(0.02, 0.98, text, va="top", ha="left", fontsize=11, family="monospace")
    axes[1, 1].set_title("Краткие метрологические данные")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=200)
        print(f"Сохранено изображение: {path}")
    plt.show()
    plt.close(fig)


# ---------------------------
# Main analysis
# ---------------------------
def analyze_section(
    scan_stl: str | Path,
    nominal_stl: str | Path,
    z_level: float,
    degree: int = 3,
    segments: int = 8,
):
    scan_vertices, scan_faces = load_stl(scan_stl)
    nominal_vertices, nominal_faces = load_stl(nominal_stl)

    scan_z_min = float(np.min(scan_vertices[:, 2]))
    scan_z_max = float(np.max(scan_vertices[:, 2]))
    nominal_z_min = float(np.min(nominal_vertices[:, 2]))
    nominal_z_max = float(np.max(nominal_vertices[:, 2]))

    z_candidates = choose_slice_candidates(
        z_level,
        z_min=max(scan_z_min, nominal_z_min),
        z_max=min(scan_z_max, nominal_z_max),
    )

    if z_candidates and z_candidates[0] != round(float(z_level), 6):
        print(
            f"Уровень z={z_level:.3f} выходит за диапазон доступных сечений; "
            f"будет использован z={z_candidates[0]:.3f}"
        )

    band_candidates = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    selected_z = None
    scan_profile = None
    nominal_profile = None

    for z_try in z_candidates:
        for band in band_candidates:
            candidate_scan = extract_section_points(
                scan_vertices, scan_faces, z_try, band=band
            )
            candidate_nominal = extract_section_points(
                nominal_vertices, nominal_faces, z_try, band=band
            )
            if len(candidate_scan) >= 5 and len(candidate_nominal) >= 5:
                selected_z = z_try
                scan_profile = candidate_scan
                nominal_profile = candidate_nominal
                break
        if scan_profile is not None and nominal_profile is not None:
            break

    if scan_profile is None or nominal_profile is None:
        print(
            f"Пропуск сечения z={z_level:.3f}: недостаточно точек после поиска по слоям"
        )
        return None

    # Для отчёта сохраняем фактический уровень, по которому реально выполнен анализ.
    selected_z = float(selected_z) if selected_z is not None else float(z_level)

    scan_profile = prepare_profile(scan_profile)
    nominal_profile = prepare_profile(nominal_profile)

    rough_profile = rough_align_profile(scan_profile, nominal_profile)
    aligned_profile = exact_align_profile(rough_profile, nominal_profile, iterations=8)

    # Объединяем по общей сетке X для сравнения
    x_min = max(np.min(aligned_profile[:, 0]), np.min(nominal_profile[:, 0]))
    x_max = min(np.max(aligned_profile[:, 0]), np.max(nominal_profile[:, 0]))
    if x_max <= x_min:
        x_min = min(np.min(aligned_profile[:, 0]), np.min(nominal_profile[:, 0]))
        x_max = max(np.max(aligned_profile[:, 0]), np.max(nominal_profile[:, 0]))

    x_grid = np.linspace(x_min, x_max, 400)

    scan_piecewise = fit_branchwise_polynomials(
        aligned_profile, degree=max(6, degree)
    )
    nominal_piecewise = fit_branchwise_polynomials(
        nominal_profile, degree=max(6, degree)
    )

    if scan_piecewise is None or nominal_piecewise is None:
        print(f"Пропуск сечения z={z_level:.3f}: не удалось выполнить аппроксимацию")
        return None

    y_scan = evaluate_piecewise_polynomial(scan_piecewise, x_grid)
    y_nom = evaluate_piecewise_polynomial(nominal_piecewise, x_grid)

    if y_scan is None or y_nom is None or np.any(np.isnan(y_scan)) or np.any(np.isnan(y_nom)):
        print(f"Пропуск сечения z={z_level:.3f}: аппроксимация дала некорректные значения")
        return None

    valid_mask = build_branch_mask(x_grid)
    y_scan_valid = np.asarray(y_scan)[valid_mask]
    y_nom_valid = np.asarray(y_nom)[valid_mask]
    error_profile = np.full_like(x_grid, np.nan, dtype=float)
    error_profile[valid_mask] = y_scan_valid - y_nom_valid
    metrics = compute_metrics(y_scan_valid, y_nom_valid)

    return {
        "z_level": selected_z,
        "scan_profile": scan_profile,
        "nominal_profile": nominal_profile,
        "rough_profile": rough_profile,
        "aligned_profile": aligned_profile,
        "x_grid": x_grid,
        "y_scan": y_scan,
        "y_nom": y_nom,
        "error_profile": error_profile,
        "metrics": metrics,
    }


def write_metrics_csv(path: str | Path, results: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "z_level",
        "mean_signed",
        "mean_abs",
        "std_abs",
        "rms",
        "max_abs",
        "p95_abs",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            row = {"z_level": f"{res['z_level']:.6f}", **res["metrics"]}
            writer.writerow(row)

    print(f"Сохранён CSV-файл: {path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Анализ поперечных сечений STL-моделей с визуализацией профилей и метрик"
    )
    parser.add_argument("--scan-stl", help="Путь к STL-файлу сканированной модели")
    parser.add_argument("--nominal-stl", help="Путь к STL-файлу номинальной модели")
    parser.add_argument(
        "--z",
        nargs="+",
        type=float,
        default=None,
        help="Одно или несколько значений Z для сечений (например: 69.8 70.0 70.2)",
    )
    parser.add_argument(
        "--degree",
        type=int,
        default=3,
        help="Степень локального полинома для аппроксимации профиля (по умолчанию 3)",
    )
    parser.add_argument(
        "--segments",
        type=int,
        default=8,
        help="Количество фрагментов для кусочно-полиномиальной аппроксимации (по умолчанию 8)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Путь для сохранения графика. Если не задан, окно будет показано только на экране.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Путь для сохранения CSV с результатами по сечениям.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    scan_stl = args.scan_stl
    nominal_stl = args.nominal_stl
    output_path = args.output
    csv_path = args.csv

    if not scan_stl:
        scan_stl = input("Введите путь к STL-файлу сканированной модели: ").strip()
    if not nominal_stl:
        nominal_stl = input("Введите путь к STL-файлу номинальной модели: ").strip()

    if not output_path:
        output_path = input(
            "Введите путь для сохранения графика (или нажмите Enter, чтобы показать только на экране): "
        ).strip()

    if not csv_path:
        csv_path = input(
            "Введите путь для CSV с результатами (или нажмите Enter, чтобы не сохранять): "
        ).strip()

    if not args.z:
        z_input = input(
            "Введите значения Z для сечений через пробел (по умолчанию 0.0): "
        ).strip()
        if z_input:
            z_values = [float(v) for v in z_input.split()]
        else:
            z_values = [0.0]
    else:
        z_values = args.z

    results = []
    for z in z_values:
        print(f"\nОбработка сечения z = {z:.3f} мм")
        res = analyze_section(
            scan_stl=scan_stl,
            nominal_stl=nominal_stl,
            z_level=z,
            degree=args.degree,
            segments=args.segments,
        )
        if res is None:
            continue
        results.append(res)

        print("Краткие метрики:")
        for key, value in res["metrics"].items():
            print(f"  {key}: {value:.6f}")

        # Показать график только для первого корректного сечения, если путь не указан
        plot_section_result(res, save_path=output_path if len(results) == 1 else None)

    if csv_path and results:
        write_metrics_csv(csv_path, results)


if __name__ == "__main__":
    main()
