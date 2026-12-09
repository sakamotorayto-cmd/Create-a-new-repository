import math
import random

APP_NAME = "数値解析・シミュレーションCLI"
VERSION = "0.5.0"


def estimate_pi_monte_carlo(
    num_samples: int, seed: int | None = None
) -> tuple[float, float, float]:
    """モンテカルロ法で円周率 pi を推定し、(推定値, 絶対誤差, 標準誤差) を返す。"""
    if num_samples <= 0:
        raise ValueError("試行回数 num_samples は 1 以上の整数を指定してください。")

    rng = random.Random(seed)

    # [-1, 1]^2 の一様乱数点を num_samples 個生成し、単位円内部 (x^2 + y^2 <= 1.0) の割合を算出
    hits = sum(
        1
        for x, y in (
            (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))
            for _ in range(num_samples)
        )
        if x * x + y * y <= 1.0
    )

    hit_ratio = hits / num_samples
    pi_est = 4.0 * hit_ratio
    abs_error = abs(pi_est - math.pi)
    std_error = 4.0 * math.sqrt(hit_ratio * (1.0 - hit_ratio) / num_samples)

    return pi_est, abs_error, std_error


def run_convergence_study(
    sample_sizes: list[int], base_seed: int = 42
) -> list[dict[str, float | int]]:
    """複数の試行回数 N について推定精度と標準誤差の収束推移を計算する。"""
    results: list[dict[str, float | int]] = []
    for idx, n in enumerate(sample_sizes):
        # 試行回数ごとに異なるシードを与えて独立な実験として評価
        pi_est, abs_err, std_err = estimate_pi_monte_carlo(n, seed=base_seed + idx)
        results.append({
            "n": n,
            "pi_est": pi_est,
            "abs_err": abs_err,
            "std_err": std_err,
        })
    return results


def main() -> None:
    print(f"=== {APP_NAME} (v{VERSION}) ===")
    print("対象手法: モンテカルロ法による円周率 π の推定と収束精度検証\n")

    seed_input = input("乱数シードを入力してください（例: 42 / 未入力ならランダム）: ").strip()
    seed = int(seed_input) if seed_input else None

    sample_sizes = [100, 1_000, 10_000, 100_000, 1_000_000]
    convergence_rows = run_convergence_study(
        sample_sizes, base_seed=seed if seed is not None else 42
    )

    print(f"真値 math.pi = {math.pi:.10f}\n")
    print(f"{'試行回数 N':>11} | {'推定値 π_hat':>13} | {'絶対誤差':>11} | {'標準誤差 SE':>11}")
    print("-" * 57)
    for row in convergence_rows:
        print(
            f"{row['n']:11,d} | "
            f"{row['pi_est']:13.8f} | "
            f"{row['abs_err']:11.3e} | "
            f"{row['std_err']:11.3e}"
        )

    # 任意で単発の試行回数でも確認できるようにする
    custom_n_text = input("\n追加で確認したい試行回数 N を入力してください（スキップはEnter）: ").strip()
    if custom_n_text:
        custom_n = int(custom_n_text)
        pi_est, abs_err, std_err = estimate_pi_monte_carlo(custom_n, seed=seed)
        print(f"\n[N={custom_n:,d}] 推定値: {pi_est:.8f} | 絶対誤差: {abs_err:.3e} | 標準誤差: {std_err:.3e}")


if __name__ == "__main__":
    main()