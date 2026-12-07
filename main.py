import math
from typing import Callable

APP_NAME = "数値解析・シミュレーションCLI"
VERSION = "0.3.0"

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
        t = round(t + dt, 12)  # 浮動小数点の微小な累積丸め誤差を抑制
        times.append(t)
        values.append(y)

    return times, values


def main() -> None:
    print(f"=== {APP_NAME} (v{VERSION}) ===")
    print("対象モデル: RC直列回路のステップ応答 dv_c/dt = (E - v_c) / (R*C)\n")

    # 回路パラメータとシミュレーション条件
    resistance = 1000.0   # 抵抗 R [Ohm]
    capacitance = 1e-3    # 容量 C [F] -> 時定数 tau = R*C = 1.0 [s]
    supply_voltage = 5.0  # 印加電圧 E [V]
    tau = resistance * capacitance

    t_start = 0.0
    t_end = 3.0
    dt = float(input("時間刻み幅 dt [s] を入力してください（例: 0.25）: "))

    # ODE 右辺 f(t, v_c)
    rc_ode: OdeFunc = lambda t, vc: (supply_voltage - vc) / tau
    # 厳密解 v_c(t) = E * (1 - exp(-t / tau))
    exact_sol = lambda t: supply_voltage * (1.0 - math.exp(-t / tau))

    times, euler_vc = simulate_ode(rc_ode, euler_step, t_start, t_end, dt, 0.0)
    _, rk4_vc = simulate_ode(rc_ode, rk4_step, t_start, t_end, dt, 0.0)

    print(f"\n時定数 τ = {tau:.2f} s | 印加電圧 E = {supply_voltage:.1f} V | dt = {dt} s")
    print(f"{'t [s]':>7} | {'Euler [V]':>10} | {'RK4 [V]':>10} | {'Exact [V]':>10} | {'RK4誤差':>10}")
    print("-" * 61)

    for t, y_e, y_rk in zip(times, euler_vc, rk4_vc):
        y_ex = exact_sol(t)
        rk_err = abs(y_rk - y_ex)
        print(f"{t:7.2f} | {y_e:10.6f} | {y_rk:10.6f} | {y_ex:10.6f} | {rk_err:10.2e}")


if __name__ == "__main__":
    main()