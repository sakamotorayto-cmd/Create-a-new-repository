import math
from typing import Callable

APP_NAME = "数値解析・シミュレーションCLI"
VERSION = "0.2.0"


def newton_method(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> tuple[float, int]:
    """ニュートン法で f(x) = 0 の近似解と反復回数を返す。"""
    x = x0
    for step in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)

        if abs(dfx) < 1e-15:
            raise ZeroDivisionError("導関数の値がゼロに近すぎるため計算を継続できません。")

        x_next = x - fx / dfx
        diff = abs(x_next - x)

        # 収束判定: 前回の値との差が許容誤差 tol 未満になったら終了
        if diff < tol:
            return x_next, step

        x = x_next

    raise RuntimeError(f"最大反復回数 ({max_iter}回) 以内に収束しませんでした。")


def main() -> None:
    print(f"=== {APP_NAME} (v{VERSION}) ===")
    print("対象方程式: f(x) = x^2 - 2 = 0 (√2 の近似計算)\n")

    # 対象関数 f(x) と導関数 f'(x) を無名関数 (lambda) で定義
    f = lambda x: x**2 - 2.0
    df = lambda x: 2.0 * x

    initial_guess = float(input("初期値 x0 を入力してください（例: 1.0）: "))

    root, iterations = newton_method(f, df, x0=initial_guess)
    exact = math.sqrt(2.0)
    abs_error = abs(root - exact)

    print("\n--- 計算結果 ---")
    print(f"近似解 x   : {root:.12f}")
    print(f"厳密解 √2  : {exact:.12f}")
    print(f"絶対誤差   : {abs_error:.2e}")
    print(f"反復回数   : {iterations} 回")


if __name__ == "__main__":
    main()