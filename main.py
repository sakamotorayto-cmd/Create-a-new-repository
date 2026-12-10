import math

APP_NAME = "数値解析・シミュレーションCLI"
VERSION = "0.6.0"


def summarize_statistics(xs: list[float], ys: list[float]) -> dict[str, float]:
    """2 変量データ (xs, ys) の平均・不偏分散・不偏共分散・相関係数を計算する。"""
    if len(xs) != len(ys):
        raise ValueError("x と y のデータ点数が一致していません。")
    n = len(xs)
    if n < 2:
        raise ValueError("分散・共分散・回帰の計算には 2 点以上のデータが必要です。")

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    # 中心化偏差 (x_i - mean_x), (y_i - mean_y) を 1 回だけ計算して再利用
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]

    ss_xx = sum(a * a for a in dx)
    ss_yy = sum(b * b for b in dy)
    ss_xy = sum(a * b for a, b in zip(dx, dy))

    var_x = ss_xx / (n - 1)
    var_y = ss_yy / (n - 1)
    cov_xy = ss_xy / (n - 1)

    denom_corr = math.sqrt(ss_xx * ss_yy)
    corr_r = ss_xy / denom_corr if denom_corr > 1e-15 else 0.0

    return {
        "n": float(n),
        "mean_x": mean_x,
        "mean_y": mean_y,
        "var_x": var_x,
        "var_y": var_y,
        "cov_xy": cov_xy,
        "corr_r": corr_r,
    }


def fit_linear_regression(xs: list[float], ys: list[float]) -> dict[str, float]:
    """最小二乗法で y = slope * x + intercept を推定し、傾き・切片・決定係数を返す。"""
    stats = summarize_statistics(xs, ys)

    dx = [x - stats["mean_x"] for x in xs]
    dy = [y - stats["mean_y"] for y in ys]

    ss_xx = sum(a * a for a in dx)
    ss_yy = sum(b * b for b in dy)
    ss_xy = sum(a * b for a, b in zip(dx, dy))

    if ss_xx <= 1e-15:
        raise ZeroDivisionError(
            "x の値がすべてほぼ等しく分散が 0 に近いため、回帰直線の傾きを計算できません。"
        )

    slope = ss_xy / ss_xx
    intercept = stats["mean_y"] - slope * stats["mean_x"]
    r_squared = (ss_xy * ss_xy) / (ss_xx * ss_yy) if ss_yy > 1e-15 else 0.0

    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
    }


def parse_float_pairs(raw_text: str) -> tuple[list[float], list[float]]:
    """'x1,y1; x2,y2; ...' 形式の文字列をパースして (xs, ys) に変換する。"""
    xs: list[float] = []
    ys: list[float] = []

    tokens = [chunk.strip() for chunk in raw_text.split(";") if chunk.strip()]
    if not tokens:
        raise ValueError("データが空です。'x,y; x,y' の形式で入力してください。")

    for idx, token in enumerate(tokens, start=1):
        parts = [p.strip() for p in token.split(",")]
        if len(parts) != 2:
            raise ValueError(
                f"{idx} 番目の要素 '{token}' が不正です。'x,y' のようにカンマ区切りで入力してください。"
            )
        try:
            x_val = float(parts[0])
            y_val = float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"{idx} 番目の要素 '{token}' に数値へ変換できない値が含まれています。"
            ) from exc

        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            raise ValueError(f"{idx} 番目の要素に NaN または無限大が含まれています。")

        xs.append(x_val)
        ys.append(y_val)

    return xs, ys


def main() -> None:
    print(f"=== {APP_NAME} (v{VERSION}) ===")
    print("対象手法: 基本統計量（平均・不偏分散・不偏共分散）と最小二乗法による線形回帰\n")

    default_sample = "1.0, 2.3; 2.0, 4.1; 3.0, 5.8; 4.0, 8.2; 5.0, 9.9"
    print(f"サンプルデータ例: {default_sample}")
    user_input = input("データ (x,y; x,y...) を入力してください（Enterでサンプル使用）: ").strip()
    raw_text = user_input if user_input else default_sample

    try:
        xs, ys = parse_float_pairs(raw_text)
        stats = summarize_statistics(xs, ys)
        reg = fit_linear_regression(xs, ys)
    except (ValueError, ZeroDivisionError) as err:
        print(f"\n[入力・計算エラー] {err}")
        return

    sign = "+" if reg["intercept"] >= 0 else "-"
    print("\n--- 基本統計量 ---")
    print(f"データ数 n     : {int(stats['n'])}")
    print(f"平均 (x̄, ȳ)   : ({stats['mean_x']:.6f}, {stats['mean_y']:.6f})")
    print(f"不偏分散 s_x^2 : {stats['var_x']:.6f}")
    print(f"不偏分散 s_y^2 : {stats['var_y']:.6f}")
    print(f"不偏共分散 s_xy: {stats['cov_xy']:.6f}")
    print(f"相関係数 r     : {stats['corr_r']:.6f}")

    print("\n--- 最小二乗法 回帰結果 ---")
    print(f"回帰式         : y = {reg['slope']:.6f} * x {sign} {abs(reg['intercept']):.6f}")
    print(f"傾き a         : {reg['slope']:.6f}")
    print(f"切片 b         : {reg['intercept']:.6f}")
    print(f"決定係数 R^2   : {reg['r_squared']:.6f}")


if __name__ == "__main__":
    main()