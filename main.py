import csv
import json
import math
from pathlib import Path
from typing import Callable

APP_NAME = "数値解析・シミュレーションCLI"
VERSION = "0.4.0"

OdeFunc = Callable[[float, float], float]


def euler_step(f: OdeFunc, t: float, y: float, dt: float) -> float:
    """前進オイラー法で 1 ステップ (dt) だけ状態 y を進める。"""
    return y + dt * f(t, y)


def rk4_step(f: OdeFunc, t: float, y: float, dt: float) -> float:
    """古典的 4 次ルンゲ＝クッタ法 (RK4) で 1 ステップ (dt) 進める。"""
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate_ode(
    f: OdeFunc,
    stepper: Callable[[OdeFunc, float, float, float], float],
    t_start: float,
    t_end: float,
    dt: float,
    y0: float,
) -> tuple[list[float], list[float]]:
    """指定した 1 ステップ更新関数を使って時系列リストを生成する。"""
    if dt <= 0:
        raise ValueError("時間刻み幅 dt は正の数を指定してください。")
    if t_end < t_start:
        raise ValueError("終了時刻 t_end は開始時刻 t_start 以上にしてください。")

    times: list[float] = [t_start]
    values: list[float] = [y0]

    t = t_start
    y = y0
    num_steps = int((t_end - t_start) / dt)

    for _ in range(num_steps):
        y = stepper(f, t, y, dt)
        t = round(t + dt, 12)
        times.append(t)
        values.append(y)

    return times, values


def compute_error_metrics(
    approx_values: list[float], exact_values: list[float]
) -> dict[str, float]:
    """近似解リストと厳密解リストから絶対誤差・相対誤差指標を計算する。"""
    abs_errors = [abs(a - e) for a, e in zip(approx_values, exact_values)]
    max_abs_error = max(abs_errors)
    rmse = math.sqrt(sum(err**2 for err in abs_errors) / len(abs_errors))

    # 厳密解が 0 に近い点を除いて相対誤差を計算
    rel_errors = [
        abs(a - e) / abs(e)
        for a, e in zip(approx_values, exact_values)
        if abs(e) > 1e-12
    ]
    max_rel_error = max(rel_errors) if rel_errors else 0.0

    return {
        "max_abs_error": max_abs_error,
        "rmse": rmse,
        "max_rel_error": max_rel_error,
    }


def save_results_csv(
    filepath: Path,
    times: list[float],
    euler_values: list[float],
    rk4_values: list[float],
    exact_values: list[float],
) -> None:
    """時系列データと各時刻の絶対誤差を CSV ファイルへ書き出す。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with filepath.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "time_s",
            "euler_v",
            "rk4_v",
            "exact_v",
            "euler_abs_err",
            "rk4_abs_err",
        ])
        for t, y_e, y_rk, y_ex in zip(times, euler_values, rk4_values, exact_values):
            writer.writerow([
                t,
                f"{y_e:.8f}",
                f"{y_rk:.8f}",
                f"{y_ex:.8f}",
                f"{abs(y_e - y_ex):.8e}",
                f"{abs(y_rk - y_ex):.8e}",
            ])


def save_results_json(
    filepath: Path,
    metadata: dict,
    euler_metrics: dict[str, float],
    rk4_metrics: dict[str, float],
    times: list[float],
    euler_values: list[float],
    rk4_values: list[float],
    exact_values: list[float],
) -> None:
    """シミュレーション条件・誤差サマリ・時系列データを JSON ファイルへ書き出す。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": metadata,
        "error_metrics": {
            "euler": euler_metrics,
            "rk4": rk4_metrics,
        },
        "series": [
            {
                "time_s": t,
                "euler_v": y_e,
                "rk4_v": y_rk,
                "exact_v": y_ex,
                "euler_abs_err": abs(y_e - y_ex),
                "rk4_abs_err": abs(y_rk - y_ex),
            }
            for t, y_e, y_rk, y_ex in zip(times, euler_values, rk4_values, exact_values)
        ],
    }

    with filepath.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    print(f"=== {APP_NAME} (v{VERSION}) ===")
    print("対象モデル: RC直列回路のステップ応答 dv_c/dt = (E - v_c) / (R*C)\n")

    resistance = 1000.0    # 抵抗 R [Ohm]
    capacitance = 1e-3     # 容量 C [F]
    supply_voltage = 5.0   # 印加電圧 E [V]
    tau = resistance * capacitance

    t_start = 0.0
    t_end = 3.0
    dt = float(input("時間刻み幅 dt [s] を入力してください（例: 0.25）: "))

    rc_ode: OdeFunc = lambda t, vc: (supply_voltage - vc) / tau
    exact_sol = lambda t: supply_voltage * (1.0 - math.exp(-t / tau))

    times, euler_vc = simulate_ode(rc_ode, euler_step, t_start, t_end, dt, 0.0)
    _, rk4_vc = simulate_ode(rc_ode, rk4_step, t_start, t_end, dt, 0.0)
    exact_vc = [exact_sol(t) for t in times]

    euler_metrics = compute_error_metrics(euler_vc, exact_vc)
    rk4_metrics = compute_error_metrics(rk4_vc, exact_vc)

    print("\n--- 誤差サマリ ---")
    print(
        f"Euler | MaxAbsErr: {euler_metrics['max_abs_error']:.3e} V | "
        f"RMSE: {euler_metrics['rmse']:.3e} V | "
        f"MaxRelErr: {euler_metrics['max_rel_error']:.3e}"
    )
    print(
        f"RK4   | MaxAbsErr: {rk4_metrics['max_abs_error']:.3e} V | "
        f"RMSE: {rk4_metrics['rmse']:.3e} V | "
        f"MaxRelErr: {rk4_metrics['max_rel_error']:.3e}"
    )

    output_dir = Path("output")
    csv_path = output_dir / "rc_transient.csv"
    json_path = output_dir / "rc_transient.json"

    save_results_csv(csv_path, times, euler_vc, rk4_vc, exact_vc)
    save_results_json(
        json_path,
        metadata={
            "resistance_ohm": resistance,
            "capacitance_f": capacitance,
            "tau_s": tau,
            "supply_voltage_v": supply_voltage,
            "t_start_s": t_start,
            "t_end_s": t_end,
            "dt_s": dt,
        },
        euler_metrics=euler_metrics,
        rk4_metrics=rk4_metrics,
        times=times,
        euler_values=euler_vc,
        rk4_values=rk4_vc,
        exact_values=exact_vc,
    )

    print("\n--- ファイル出力完了 ---")
    print(f"CSV : {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()