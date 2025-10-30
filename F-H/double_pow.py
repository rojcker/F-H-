"""Least-squares line fit for 2D points stored in a text file."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def load_points(file_path: Path) -> Tuple[np.ndarray, np.ndarray]:
	"""Return x and y arrays parsed from the given text file."""

	try:
		data = np.loadtxt(file_path, dtype=float)
	except OSError as exc:
		raise SystemExit(f"无法读取文件: {exc}") from exc
	except ValueError as exc:
		raise SystemExit(f"解析文件内容失败: {exc}") from exc

	if data.ndim == 1:
		if data.size != 2:
			raise SystemExit("文件需包含至少两个点，每行格式为: x y")
		data = data.reshape(1, 2)

	if data.shape[1] != 2:
		raise SystemExit("文件中每行必须包含两个数值，对应 x 和 y。")

	return data[:, 0], data[:, 1]


def fit_line(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
	"""Return slope and intercept of the least-squares line y = m*x + b."""

	if x.size < 2:
		raise SystemExit("至少需要两个点才能拟合直线。")

	A = np.vstack([x, np.ones_like(x)]).T
	solution, *_ = np.linalg.lstsq(A, y, rcond=None)
	slope, intercept = solution
	return float(slope), float(intercept)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="最小二乘法拟合直线并输出斜率")
	parser.add_argument(
		"file",
		nargs="?",
		default="points.txt",
		help="包含点坐标的文本文件，默认 points.txt",
	)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	x, y = load_points(Path(args.file))
	slope, intercept = fit_line(x, y)
	print(f"斜率: {slope:.6f}")
	print(f"截距: {intercept:.6f}")


if __name__ == "__main__":
	main()
