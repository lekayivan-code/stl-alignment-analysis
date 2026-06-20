import argparse
import os
import struct
import sys
from pathlib import Path

import numpy as np
# Для больших STL-файлов рекомендуется установить scipy для ускорения поиска ближайших соседей:
# pip install scipy
# самый сигмовский скрипт

def is_binary_stl(file_path: Path) -> bool:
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
        text_start = header.decode("utf-8", errors="ignore").strip().lower()
        return not text_start.startswith("solid")


def load_ascii_stl(file_path: Path):
    verts = []
    faces = []
    face = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.strip().lower()
            if stripped.startswith("vertex"):
                parts = stripped.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    face.append(len(verts) - 1)
            elif stripped.startswith("endfacet"):
                if len(face) == 3:
                    faces.append(tuple(face))
                face = []
    if not verts or not faces:
        raise ValueError(f"Не удалось прочитать треугольники из ASCII STL: {file_path}")
    return np.array(verts, dtype=float), np.array(faces, dtype=np.int64)


def load_binary_stl(file_path: Path):
    with open(file_path, "rb") as f:
        header = f.read(80)
        num_triangles_bytes = f.read(4)
        if len(num_triangles_bytes) != 4:
            raise ValueError("Файл слишком короткий для бинарного STL")
        num_triangles = struct.unpack("<I", num_triangles_bytes)[0]
        expected_size = 84 + num_triangles * 50
        actual_size = file_path.stat().st_size
        if actual_size < expected_size:
            raise ValueError("Файл короче ожидаемого для бинарного STL")

        verts = np.zeros((num_triangles * 3, 3), dtype=float)
        faces = np.zeros((num_triangles, 3), dtype=np.int64)
        for tri_index in range(num_triangles):
            data = f.read(50)
            if len(data) != 50:
                raise ValueError("Ошибка чтения треугольника в бинарном STL")
            normal_x, normal_y, normal_z, v0x, v0y, v0z, v1x, v1y, v1z, v2x, v2y, v2z, _ = struct.unpack("<12fH", data)
            base = tri_index * 3
            verts[base + 0] = [v0x, v0y, v0z]
            verts[base + 1] = [v1x, v1y, v1z]
            verts[base + 2] = [v2x, v2y, v2z]
            faces[tri_index] = (base, base + 1, base + 2)
    return verts, faces


def load_stl(file_path: str):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    if is_binary_stl(path):
        verts, faces = load_binary_stl(path)
    else:
        verts, faces = load_ascii_stl(path)
    unique_vertices, unique_faces = uniquify_mesh(verts, faces)
    print(f"Загружено {len(unique_vertices)} уникальных вершин и {len(unique_faces)} треугольников из {path.name}")
    return unique_vertices, unique_faces


def uniquify_mesh(vertices: np.ndarray, faces: np.ndarray, decimals: int = 6):
    rounded = np.round(vertices, decimals=decimals)
    unique_vertices, inverse = np.unique(rounded, axis=0, return_inverse=True)
    unique_faces = inverse[faces]
    return unique_vertices, unique_faces


def write_stl_ascii(file_path: str, vertices: np.ndarray, faces: np.ndarray, solid_name: str = "aligned"):
    path = Path(file_path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"solid {solid_name}\n")
        for face in faces:
            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
            normal = np.cross(v1 - v0, v2 - v0)
            norm_len = np.linalg.norm(normal)
            if norm_len > 0:
                normal = normal / norm_len
            else:
                normal = np.array([0.0, 0.0, 0.0])
            f.write(f"  facet normal {normal[0]:.6f} {normal[1]:.6f} {normal[2]:.6f}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}\n")
            f.write(f"      vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}\n")
            f.write(f"      vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")
    print(f"Сохранено выровненное STL: {path}")

#функция для выравнивания методом Кабша, которая возвращает матрицу поворота и вектор сдвига для оптимального выравнивания двух наборов точек
def kabsch_alignment(source: np.ndarray, target: np.ndarray):
    src_mean = np.mean(source, axis=0)
    tgt_mean = np.mean(target, axis=0)
    src_centered = source - src_mean
    tgt_centered = target - tgt_mean
    H = src_centered.T @ tgt_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    t = tgt_mean - R @ src_mean
    return R, t


def transform_points(points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (R @ points.T).T + t

# Функция для поиска ближайших соседей между двумя наборами точек. Возвращает индексы соответствий и расстояния.
def nearest_neighbors(source: np.ndarray, target: np.ndarray, sample_size: int = 5000):
    if len(source) == 0 or len(target) == 0:
        raise ValueError("Пустой набор точек для поиска соответствий")
    use_sample = False
    if len(source) > sample_size:
        rng = np.random.default_rng(0)
        indices = rng.choice(len(source), size=sample_size, replace=False)
        source_sample = source[indices]
        use_sample = True
    else:
        source_sample = source
        indices = np.arange(len(source))

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(target)
        dists, idx = tree.query(source_sample)
    except ImportError:
        dists = np.empty(len(source_sample), dtype=float)
        idx = np.empty(len(source_sample), dtype=int)
        for i, point in enumerate(source_sample):
            diff = target - point
            dists[i] = np.min(np.sum(diff * diff, axis=1))
            idx[i] = np.argmin(np.sum(diff * diff, axis=1))
    if use_sample:
        return indices, idx, dists
    return np.arange(len(source)), idx, dists


def auto_align(scan_pts: np.ndarray, nominal_pts: np.ndarray, max_iterations: int = 3):
    current = scan_pts.copy()
    last_R = np.eye(3)
    last_t = np.zeros(3)
    for iteration in range(max_iterations):
        src_idx, tgt_idx, dists = nearest_neighbors(current, nominal_pts)
        correspond_src = current[src_idx]
        correspond_tgt = nominal_pts[tgt_idx]
        R, t = kabsch_alignment(correspond_src, correspond_tgt)
        current = transform_points(current, R, t)
        last_R = R @ last_R
        last_t = R @ last_t + t
        mean_dist = np.mean(np.sqrt(dists))
        print(f"Итерация {iteration + 1}: среднее расстояние соответствий = {mean_dist:.6f}")
    return last_R, last_t, current


def solve_linear_small_angles(a_pts: np.ndarray, b_pts: np.ndarray):
    if a_pts.shape != b_pts.shape:
        raise ValueError("Масштабы массивов a_i и b_i должны совпадать")
    n = a_pts.shape[0]
    A = np.zeros((3 * n, 6))
    b = np.zeros(3 * n)
    for i in range(n):
        ax, ay, az = a_pts[i]
        bx, by, bz = b_pts[i]
        row = 3 * i
        A[row, 0] = 1
        A[row, 4] = -az
        A[row, 5] = by
        b[row] = ax - bx
        A[row + 1, 1] = 1
        A[row + 1, 3] = az
        A[row + 1, 5] = -bx
        b[row + 1] = ay - by
        A[row + 2, 2] = 1
        A[row + 2, 3] = -by
        A[row + 2, 4] = bx
        b[row + 2] = az - bz
    params, residuals, *_ = np.linalg.lstsq(A, b, rcond=None)
    Px, Py, Pz, alpha, beta, gamma = params
    return params, residuals


def load_point_correspondences(file_path: str):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл соответствий не найден: {file_path}")
    data = np.loadtxt(path, delimiter=None, comments="#", dtype=float)
    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError("Файл соответствий должен содержать 6 столбцов: ax ay az bx by bz")
    a_pts = data[:, 0:3]
    b_pts = data[:, 3:6]
    return a_pts, b_pts


def compute_rms(source: np.ndarray, target: np.ndarray):
    if source.shape != target.shape:
        raise ValueError("Массивы для RMS должны иметь одинаковую форму")
    diff = source - target
    return np.sqrt(np.mean(np.sum(diff * diff, axis=1)))


def compute_point_deviation_metrics(source: np.ndarray, target: np.ndarray):
    """
    Вычисляет метрологические показатели по попарным отклонениям.
    source и target должны иметь одинаковую форму.
    """
    if source.shape != target.shape:
        raise ValueError("Массивы для вычисления метрик должны иметь одинаковую форму")

    diff = source - target
    abs_err = np.linalg.norm(diff, axis=1)

    metrics = {
        "mean_abs_error": float(np.mean(abs_err)),
        "sigma_abs_error": float(np.std(abs_err, ddof=1)) if len(abs_err) > 1 else 0.0,
        "rms_error": float(np.sqrt(np.mean(abs_err ** 2))),
        "max_abs_error": float(np.max(abs_err)),
        "p95_abs_error": float(np.quantile(abs_err, 0.95)),
    }
    return metrics


def print_metrics(metrics: dict, label: str = ""):
    if label:
        print(f"\n{label}")
    print("=== Метрологические показатели ===")
    print(f"Среднее отклонение (|e|):      {metrics['mean_abs_error']:.6f}")
    print(f"СКО (|e|):                      {metrics['sigma_abs_error']:.6f}")
    print(f"RMS:                           {metrics['rms_error']:.6f}")
    print(f"Максимум |e|:                  {metrics['max_abs_error']:.6f}")
    print(f"95-й процентиль |e|:           {metrics['p95_abs_error']:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Выравнивание сканированной модели STL с номиналом.")
    parser.add_argument("--scan_stl", help="Путь к STL-файлу сканированной модели")
    parser.add_argument("--nominal_stl", help="Путь к STL-файлу номинальной модели")
    parser.add_argument("--output_stl", help="Путь для сохранения выровненного STL")
    parser.add_argument("--mode", choices=["auto", "pairs"], default="auto", help="Режим выравнивания: автоматическое соответствие или явные пары точек")
    parser.add_argument("--pairs", help="Файл соответствий точек с 6 столбцами: ax ay az bx by bz")
    parser.add_argument("--iterations", type=int, default=2, help="Количество итераций при автоматическом выравнивании")
    return parser.parse_args()


def main():
    args = parse_args()
    scan_stl = args.scan_stl
    nominal_stl = args.nominal_stl
    output_stl = args.output_stl

    if not scan_stl:
        scan_stl = input("Введите имя файла сканированной модели (STL): ").strip()
    if not nominal_stl:
        nominal_stl = input("Введите имя файла идеальной модели (STL): ").strip()
    if not output_stl:
        output_stl = input("Введите имя выходного файла STL (по умолчанию aligned_output.stl): ").strip()
        if not output_stl:
            output_stl = "aligned_output.stl"

    num_refinement_iterations = 1
    if args.mode == "auto":
        refinement_input = input("Количество итераций уточнения выравнивания (по умолчанию 1): ").strip()
        if refinement_input:
            try:
                num_refinement_iterations = int(refinement_input)
                if num_refinement_iterations < 1:
                    num_refinement_iterations = 1
            except ValueError:
                num_refinement_iterations = 1

    scan_vertices, scan_faces = load_stl(scan_stl)
    nominal_vertices, _ = load_stl(nominal_stl)

    if args.mode == "pairs":
        if not args.pairs:
            raise ValueError("Для режима pairs необходимо указать файл соответствий через --pairs")
        a_pts, b_pts = load_point_correspondences(args.pairs)
        params, residuals = solve_linear_small_angles(a_pts, b_pts)
        Px, Py, Pz, alpha, beta, gamma = params
        print("Результаты решения системы малых углов:")
        print(f"Px = {Px:.6f}, Py = {Py:.6f}, Pz = {Pz:.6f}")
        print(f"alpha = {np.degrees(alpha):.6f}°, beta = {np.degrees(beta):.6f}°, gamma = {np.degrees(gamma):.6f}°")
        R = np.array([
            [1.0, -gamma, beta],
            [gamma, 1.0, -alpha],
            [-beta, alpha, 1.0],
        ])
        t = np.array([Px, Py, Pz])
        aligned_vertices = transform_points(scan_vertices, R, t)
        write_stl_ascii(output_stl, aligned_vertices, scan_faces, solid_name="aligned")
        if residuals.size > 0:
            rms = np.sqrt(np.mean(residuals))
            print(f"RMS residuals по системе: {rms:.6f}")
    else:
        print(f"Выполняется автоматическое соответствие точек с {num_refinement_iterations} итерациями уточнения...")
        current_scan = scan_vertices.copy()
        cumulative_R = np.eye(3)
        cumulative_t = np.zeros(3)
        
        for refine_iter in range(num_refinement_iterations):
            print(f"\n--- Итерация уточнения {refine_iter + 1}/{num_refinement_iterations} ---")
            R, t, aligned_vertices = auto_align(current_scan, nominal_vertices, max_iterations=args.iterations)

            # Поиск соответствий и расчёт метрологических показателей
            src_idx, tgt_idx, _ = nearest_neighbors(aligned_vertices, nominal_vertices)
            aligned_sample = aligned_vertices[src_idx]
            matched_nominal = nominal_vertices[tgt_idx]

            # Проверка: размеры должны совпасть после выборки индексов
            if aligned_sample.shape != matched_nominal.shape:
                # Fallback: используем только первые N точек, если размеры всё же не совпали
                min_n = min(aligned_sample.shape[0], matched_nominal.shape[0])
                aligned_sample = aligned_sample[:min_n]
                matched_nominal = matched_nominal[:min_n]

            metrics = compute_point_deviation_metrics(aligned_sample, matched_nominal)
            print_metrics(metrics, label=f"Итог по итерации {refine_iter + 1}")

            # Накапливаем трансформацию
            cumulative_R = R @ cumulative_R
            cumulative_t = R @ cumulative_t + t

            # Используем результат как новый скан для следующей итерации
            current_scan = aligned_vertices.copy()

        write_stl_ascii(output_stl, current_scan, scan_faces, solid_name="aligned")
        print(f"\nИтоговая трансформация применена после {num_refinement_iterations} итераций.")
        print("Поворот и сдвиг применены к сканированной модели.")


if __name__ == "__main__":
    main()