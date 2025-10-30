"""Plot the mercury UG2K-Ip excitation curve.

Fill `ip_measurements` with your measured anode current (Ip) values that correspond to
UG2K voltages from 10 V to 65 V in 0.5 V increments, then run the script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np

UG2K_START = 10.0
UG2K_STOP = 64.5
UG2K_STEP = 0.5


def build_voltage_axis(
    start: float = UG2K_START,
    stop: float = UG2K_STOP,
    step: float = UG2K_STEP,
) -> np.ndarray:
    """Return the UG2K voltage axis for the configured range."""

    if step <= 0:
        raise ValueError("Step size must be positive.")

    count = int(round((stop - start) / step)) + 1
    return np.linspace(start, stop, count)


def load_ip_series(file_path: str | Path) -> Sequence[float]:
    """Load Ip values from a plain text file (numbers separated by spaces, commas, or newlines)."""

    raw_tokens = Path(file_path).read_text(encoding="utf-8").replace(",", " ").split()
    return [float(token) for token in raw_tokens]


def plot_excitation_curve(
    ip_values: Iterable[float],
    save_path: str | Path | None = None,
) -> None:
    """Plot UG2K versus Ip."""

    voltages = build_voltage_axis()
    currents = np.asarray(list(ip_values), dtype=float)

    if currents.size != voltages.size:
        raise ValueError(
            f"Expected {voltages.size} Ip values between {UG2K_START} V and {UG2K_STOP} V "
            f"(step {UG2K_STEP} V), but received {currents.size}."
        )

    minima_idx = find_valley_indices(currents)
    if minima_idx.size < 2:
        raise ValueError("无法检测到至少两个波谷点，无法进行指数拟合。")

    envelope = fit_exponential_envelope(voltages[minima_idx], currents[minima_idx], voltages)
    difference = currents - envelope
    peak_idx = find_peak_indices(difference)

    if peak_idx.size:
        print("峰坐标：")
        for idx in peak_idx:
            print(f"({voltages[idx]:.2f} V, {currents[idx]:.3f} nA)")
    else:
        print("未检测到差分曲线峰值。")

    fig, (ax_curve, ax_diff) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(9, 7),
        gridspec_kw={"height_ratios": [3.0, 1.6]},
    )

    ax_curve.plot(voltages, currents, marker="o", markersize=3, linewidth=1.2, label="Ip")
    ax_curve.scatter(
        voltages[minima_idx],
        currents[minima_idx],
        color="tab:red",
        s=24,
        label="trough",
        zorder=3,
    )
    ax_curve.plot(
        voltages,
        envelope,
        color="tab:green",
        linewidth=1.2,
        linestyle="--",
        label="Exponential Envelope",
    )
    ax_curve.set_ylabel("Anode current Ip (nA)")
    ax_curve.set_title("Mercury UG2K-Ip Excitation Curve")
    ax_curve.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)
    ax_curve.legend(loc="upper left")

    ax_diff.plot(
        voltages,
        difference,
        color="tab:purple",
        linewidth=1.2,
        label="Ip - Exponential Envelope",
    )
    ax_diff.axhline(0.0, color="black", linewidth=0.8, linestyle=":", alpha=0.7)
    ax_diff.set_xlabel("Grid voltage UG2K (V)")
    ax_diff.set_ylabel("Difference (nA)")
    ax_diff.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    ax_diff.scatter(
        voltages[peak_idx],
        difference[peak_idx],
        color="tab:orange",
        s=28,
        label="Differential Peak",
        zorder=3,
    )
    ax_diff.legend(loc="upper left")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300)

    plt.show()


def find_valley_indices(values: Sequence[float]) -> np.ndarray:
    """Return indices of local minima (strictly lower than immediate neighbours)."""

    arr = np.asarray(values, dtype=float)
    if arr.size < 3:
        return np.array([], dtype=int)

    # 仅识别内部点，要求比左右相邻点都小（右侧允许等于以覆盖平台波谷）。
    minima = np.where((arr[1:-1] < arr[:-2]) & (arr[1:-1] <= arr[2:]))[0] + 1
    return minima.astype(int)


def find_peak_indices(values: Sequence[float]) -> np.ndarray:
    """Return indices of local maxima (strictly higher than immediate neighbours)."""

    arr = np.asarray(values, dtype=float)
    if arr.size < 3:
        return np.array([], dtype=int)

    peaks = np.where((arr[1:-1] > arr[:-2]) & (arr[1:-1] >= arr[2:]))[0] + 1
    return peaks.astype(int)


def fit_exponential_envelope(
    valley_voltages: Sequence[float],
    valley_currents: Sequence[float],
    target_voltages: Sequence[float],
) -> np.ndarray:
    """Fit y = A * exp(B * x) to valley data and evaluate on target_voltages."""

    v = np.asarray(valley_voltages, dtype=float)
    i = np.asarray(valley_currents, dtype=float)

    if np.any(i <= 0):
        raise ValueError("波谷电流包含非正值，无法对数线性化进行指数拟合。")

    slope, intercept = np.polyfit(v, np.log(i), deg=1)
    A = np.exp(intercept)
    B = slope
    return A * np.exp(B * np.asarray(target_voltages, dtype=float))


def main() -> None:
    data_file = Path("mercury_ip_values.txt")

    if not data_file.exists():
        raise SystemExit(
            "请先创建数据文件，或修改脚本中的 `data_file` 路径再运行。"
        )

    ip_measurements = load_ip_series(data_file)
    plot_excitation_curve(ip_measurements, save_path=None)


if __name__ == "__main__":
    main()
