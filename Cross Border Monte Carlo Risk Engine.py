#!/usr/bin/env python3
"""
Cross-Border Monte Carlo Risk & Derivative Engine
Portfolio: AAPL (USD -> INR) + NSE Financials (HDFCBANK, ICICIBANK, SBIN, BAJFINANCE, MOTILALOFS, NUVAMA)
Outputs: 10-Day 99% VaR, Expected Shortfall (CVaR), Kupiec Backtest, Option Pricing, Merton PD
"""

from datetime import datetime, timedelta
import math
from pathlib import Path
import sqlite3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
import seaborn as sns
try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

PORTFOLIO_VALUE_INR = 10_000_000.0  # ₹1 Crore
HORIZON_DAYS = 10
N_PAIRS = 100_000  # 200,000 paths via Antithetic Variates
ALPHA = 0.99
SEED = 42

ASSETS = {
    "AAPL": {"name": "Apple (USD)", "currency": "USD", "weight": 0.20, "base_vol": 0.26, "base_price": 215.0},
    "HDFCBANK.NS": {"name": "HDFC Bank", "currency": "INR", "weight": 0.20, "base_vol": 0.19, "base_price": 1780.0},
    "ICICIBANK.NS": {"name": "ICICI Bank", "currency": "INR", "weight": 0.18, "base_vol": 0.21, "base_price": 1320.0},
    "SBIN.NS": {"name": "SBI", "currency": "INR", "weight": 0.14, "base_vol": 0.25, "base_price": 840.0},
    "BAJFINANCE.NS": {"name": "Bajaj Finance", "currency": "INR", "weight": 0.12, "base_vol": 0.27, "base_price": 7100.0},
    "MOTILALOFS.NS": {"name": "Motilal Oswal", "currency": "INR", "weight": 0.09, "base_vol": 0.34, "base_price": 920.0},
    "NUVAMA.NS": {"name": "Nuvama Wealth", "currency": "INR", "weight": 0.07, "base_vol": 0.33, "base_price": 6900.0},
}
FX_TICKER = "USDINR=X"
FALLBACK_FX = 85.50

def load_market_data(period: str = "2y") -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Fetches live cross-border data via yfinance, converting USD assets to INR,
    or synthesizes realistic history if offline/throttled."""
    tickers = list(ASSETS.keys())
    weights = pd.Series({t: ASSETS[t]["weight"] for t in tickers}, dtype=float)
    weights /= weights.sum()

    success = False
    prices_inr = pd.DataFrame()

    if HAS_YFINANCE:
        print("Attempting live fetch from Yahoo Finance...")
        try:
            raw_eq = yf.download(tickers, period=period, auto_adjust=True, progress=False)
            raw_fx = yf.download(FX_TICKER, period=period, auto_adjust=True, progress=False)

            if not raw_eq.empty:
                if isinstance(raw_eq.columns, pd.MultiIndex):
                    prices_local = raw_eq["Close"] if "Close" in raw_eq.columns.levels[0] else raw_eq.xs("Close", axis=1, level=-1)
                else:
                    prices_local = raw_eq[["Close"]].copy()
                    prices_local.columns = tickers[:1]

                prices_local = prices_local.reindex(columns=tickers).ffill()

                if isinstance(raw_fx.columns, pd.MultiIndex):
                    fx = raw_fx["Close"].iloc[:, 0] if "Close" in raw_fx.columns.levels[0] else raw_fx.xs("Close", axis=1, level=-1).iloc[:, 0]
                else:
                    fx = raw_fx["Close"] if "Close" in raw_fx.columns else raw_fx.iloc[:, 0]

                fx = fx.reindex(prices_local.index).ffill().fillna(FALLBACK_FX)

                prices_inr = prices_local.copy()
                for t, meta in ASSETS.items():
                    if meta["currency"] == "USD":
                        prices_inr[t] = prices_local[t] * fx

                prices_inr = prices_inr.dropna(how="all")
                if len(prices_inr) > 100:
                    success = True
                    print(f"Successfully loaded {len(prices_inr)} days of live cross-border data.")
        except Exception as e:
            print(f"yfinance fetch encountered an exception: {e}")

    if not success:
        print("Using realistic synthetic cross-border market generation (Offline Fallback)...")
        rng = np.random.default_rng(SEED)
        dates = pd.bdate_range(end=datetime.now().date(), periods=504)
        vols = np.array([ASSETS[t]["base_vol"] for t in tickers])
        spots = np.array([ASSETS[t]["base_price"] for t in tickers])

        corr = np.array([
            [1.00, 0.24, 0.26, 0.20, 0.28, 0.22, 0.21],
            [0.24, 1.00, 0.72, 0.64, 0.56, 0.42, 0.39],
            [0.26, 0.72, 1.00, 0.67, 0.59, 0.44, 0.41],
            [0.20, 0.64, 0.67, 1.00, 0.51, 0.45, 0.40],
            [0.28, 0.56, 0.59, 0.51, 1.00, 0.49, 0.46],
            [0.22, 0.42, 0.44, 0.45, 0.49, 1.00, 0.63],
            [0.21, 0.39, 0.41, 0.40, 0.46, 0.63, 1.00],
        ])
        chol = np.linalg.cholesky(corr)
        dt = 1.0 / 252.0
        z = rng.standard_normal((len(dates), len(tickers))) @ chol.T
        daily_log_rets = (0.07 - 0.5 * vols**2) * dt + vols * np.sqrt(dt) * z
        prices_inr = pd.DataFrame(index=dates, columns=tickers)
        for i, t in enumerate(tickers):
            multiplier = FALLBACK_FX if ASSETS[t]["currency"] == "USD" else 1.0
            prices_inr[t] = spots[i] * multiplier * np.exp(np.cumsum(daily_log_rets[:, i]))

    log_returns = np.log(prices_inr / prices_inr.shift(1)).dropna(how="any")
    return prices_inr, log_returns, weights

def nearest_psd_cholesky(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return lower-triangular Cholesky factor of the nearest PSD correlation matrix."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.clip(eigvals, eps, None)
    psd = (eigvecs * clipped) @ eigvecs.T

    diag = np.sqrt(np.diag(psd))
    psd = psd / np.outer(diag, diag)
    psd = 0.5 * (psd + psd.T)

    jitter = 0.0
    for _ in range(6):
        try:
            return np.linalg.cholesky(psd + jitter * np.eye(psd.shape[0]))
        except np.linalg.LinAlgError:
            jitter = 1e-10 if jitter == 0.0 else jitter * 10.0

    raise np.linalg.LinAlgError("Could not compute Cholesky factor for PSD matrix.")

def kupiec_pof_test(exceptions: int, n_obs: int, alpha: float = 0.99) -> dict[str, float]:
    p = 1.0 - alpha
    if n_obs <= 0 or exceptions == 0:
        return {"lr_stat": 0.0, "p_value": 1.0, "expected": n_obs * p}
    p_hat = np.clip(exceptions / n_obs, 1e-9, 1.0 - 1e-9)
    lr = -2.0 * (
        (n_obs - exceptions) * math.log((1.0 - p) / (1.0 - p_hat))
        + exceptions * math.log(p / p_hat)
    )
    p_val = float(1.0 - chi2.cdf(lr, df=1))
    return {"lr_stat": float(lr), "p_value": p_val, "expected": float(n_obs * p)}

def simulate_portfolio_risk(
    prices_inr: pd.DataFrame,
    log_returns: pd.DataFrame,
    weights: pd.Series,
) -> tuple[dict[str, float], pd.Series, pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    tickers = list(weights.index)
    w = weights.to_numpy(dtype=float)

    ann_vols = (log_returns.std(ddof=1) * math.sqrt(252)).to_numpy(dtype=float)
    chol = nearest_psd_cholesky(log_returns.corr().to_numpy(dtype=float))
    t_years = HORIZON_DAYS / 252.0

    z = rng.standard_normal((N_PAIRS, len(tickers)))
    z_all = np.vstack([z, -z])
    corr_z = z_all @ chol.T

    ret_mc = np.exp(-0.5 * (ann_vols**2) * t_years + ann_vols * math.sqrt(t_years) * corr_z) - 1.0
    losses_inr = pd.Series(-PORTFOLIO_VALUE_INR * (ret_mc @ w), name="loss_inr")

    var_99 = float(losses_inr.quantile(ALPHA))
    tail_losses = losses_inr[losses_inr >= var_99]
    cvar_99 = float(tail_losses.mean())
    cvar_se = float(tail_losses.std(ddof=1) / math.sqrt(len(tail_losses)))

    hist_port_ret = log_returns[tickers].to_numpy() @ w
    rolling_losses = pd.Series(
        -PORTFOLIO_VALUE_INR * (np.exp(pd.Series(hist_port_ret).rolling(HORIZON_DAYS).sum()) - 1.0).dropna().to_numpy(),
        index=log_returns.index[HORIZON_DAYS - 1 :],
        name="hist_loss_inr",
    )
    exceptions = int((rolling_losses > var_99).sum())
    kupiec = kupiec_pof_test(exceptions, len(rolling_losses), alpha=ALPHA)

    summary = pd.DataFrame({
        "company": [ASSETS[t]["name"] for t in tickers],
        "currency": [ASSETS[t]["currency"] for t in tickers],
        "weight": w,
        "last_close_inr": prices_inr[tickers].iloc[-1].to_numpy(dtype=float),
        "ann_vol_inr": ann_vols,
    }, index=tickers)

    metrics = {
        "portfolio_value_inr": PORTFOLIO_VALUE_INR,
        "horizon_days": float(HORIZON_DAYS),
        "var_99_inr": var_99,
        "cvar_99_inr": cvar_99,
        "cvar_se_inr": cvar_se,
        "hist_exceptions": float(exceptions),
        "hist_obs": float(len(rolling_losses)),
        "kupiec_lr": kupiec["lr_stat"],
        "kupiec_p_value": kupiec["p_value"],
        "kupiec_expected": kupiec["expected"],
    }
    return metrics, losses_inr, rolling_losses, summary

def black_scholes_call(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    if time_to_expiry <= 0.0 or volatility <= 0.0:
        return max(spot - strike, 0.0)

    sqrt_t = math.sqrt(time_to_expiry)
    d1 = (
        math.log(spot / strike) + (rate - dividend_yield + 0.5 * volatility**2) * time_to_expiry
    ) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t

    return (
        spot * math.exp(-dividend_yield * time_to_expiry) * norm.cdf(d1)
        - strike * math.exp(-rate * time_to_expiry) * norm.cdf(d2)
    )

def mc_european_call_antithetic(s0: float, k: float, t: float, r: float, sigma: float, n_pairs: int = 100_000) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    z = rng.standard_normal(n_pairs)
    z_all = np.concatenate([z, -z])
    st = s0 * np.exp((r - 0.5 * sigma**2) * t + sigma * math.sqrt(t) * z_all)
    disc_payoff = math.exp(-r * t) * np.maximum(st - k, 0.0)
    pair_means = 0.5 * (disc_payoff[:n_pairs] + disc_payoff[n_pairs:])
    price = float(np.mean(pair_means))
    se = float(np.std(pair_means, ddof=1) / math.sqrt(n_pairs))
    return {"mc_price": price, "std_error": se, "bs_price": black_scholes_call(s0, k, t, r, sigma)}

def merton_default_probability(asset_val: float, debt_face: float, asset_vol: float, r: float = 0.06, t: float = 1.0, n_paths: int = 100_000) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    z = rng.standard_normal(n_paths)
    st = asset_val * np.exp((r - 0.5 * asset_vol**2) * t + asset_vol * math.sqrt(t) * z)
    pd_est = float(np.mean(st < debt_face))
    se = float(math.sqrt(pd_est * (1.0 - pd_est) / n_paths))
    return {"pd_1y": pd_est, "pd_se": se}

# Execute the data-loading and risk-simulation engine
prices_inr, log_returns, weights = load_market_data(period="2y")

# Run simulation
metrics, losses_inr, rolling_losses, summary = simulate_portfolio_risk(
    prices_inr=prices_inr,
    log_returns=log_returns,
    weights=weights
)

# Define output directory for reports
out_dir = Path("reports")
out_dir.mkdir(parents=True, exist_ok=True)

def generate_reports(
    prices_inr: pd.DataFrame,
    log_returns: pd.DataFrame,
    summary: pd.DataFrame,
    losses_inr: pd.Series,
    rolling_losses: pd.Series,
    metrics: dict[str, float],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", palette="crest")
    names = summary["company"].tolist()

    fig, ax = plt.subplots(figsize=(11, 5))
    pnl_lakhs = (-losses_inr / 1e5).rename("PnL_Lakhs")
    var_lakhs = metrics["var_99_inr"] / 1e5
    cvar_lakhs = metrics["cvar_99_inr"] / 1e5

    sns.histplot(pnl_lakhs, bins=85, kde=True, stat="density", color="#2b6cb0", alpha=0.45, edgecolor=None, ax=ax)
    ax.axvline(-var_lakhs, color="#dd6b20", linestyle="--", linewidth=2.2, label=f"99% VaR (-₹{var_lakhs:.2f}L)")
    ax.axvline(-cvar_lakhs, color="#c53030", linestyle="-", linewidth=2.2, label=f"99% CVaR (-₹{cvar_lakhs:.2f}L)")
    ax.set_title("Simulated 10-Day Portfolio P&L & Tail Risk (₹ Lakhs)", fontsize=13, fontweight="bold")
    ax.set_xlabel("10-Day P&L (₹ Lakhs)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "pnl_var_cvar.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    bt_df = pd.DataFrame({"Loss_Lakhs": rolling_losses / 1e5}, index=rolling_losses.index)
    sns.lineplot(data=bt_df, x=bt_df.index, y="Loss_Lakhs", label="Rolling 10D Loss (₹L)", color="#1d4ed8", linewidth=1.4, ax=ax)
    ax.axvline(var_lakhs, color="#c53030", linestyle="--", linewidth=1.8, label=f"99% MC VaR Threshold (₹{var_lakhs:.2f}L)")

    breaches = bt_df[bt_df["Loss_Lakhs"] > var_lakhs]
    if not breaches.empty:
        ax.scatter(breaches.index, breaches["Loss_Lakhs"], color="#b91c1c", s=30, zorder=5, label=f"Exceptions ({len(breaches)})")

    ax.set_title("Historical Rolling 10-Day Loss Backtest vs. Monte Carlo 99% VaR", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Loss (₹ Lakhs)", fontsize=11)
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "var_backtest.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    corr = log_returns[summary.index].corr()
    corr.index = names
    corr.columns = names
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.1, vmax=1.0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("INR-Adjusted Return Correlation Matrix", fontsize=13, fontweight="bold")
    plt.xticks(rotation=28, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    rebased = (prices_inr[summary.index] / prices_inr[summary.index].iloc[0]) * 100.0
    rebased.columns = names
    long_df = rebased.reset_index().melt(id_vars=prices_inr.index.name or "Date", var_name="Asset", value_name="Rebased_INR")
    sns.lineplot(data=long_df, x=long_df.columns[0], y="Rebased_INR", hue="Asset", linewidth=1.5, ax=ax)
    ax.set_title("Rebased Asset Trajectories in INR Terms (Base = 100, incl. AAPL)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Rebased Index Level", fontsize=11)
    ax.set_xlabel("Date", fontsize=11)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "rebased_inr_prices.png", dpi=160)
    plt.close(fig)

generate_reports(
    prices_inr=prices_inr,
    log_returns=log_returns,
    summary=summary,
    losses_inr=losses_inr,
    rolling_losses=rolling_losses,
    metrics=metrics,
    out_dir=out_dir
)

from IPython.display import Image, display
display(Image(filename='reports/pnl_var_cvar.png'))
display(Image(filename='reports/var_backtest.png'))

def main() -> None:
    reports_path = Path("reports")
    reports_path.mkdir(parents=True, exist_ok=True)

    prices_inr, log_returns, weights = load_market_data()
    metrics, losses_inr, rolling_losses, summary = simulate_portfolio_risk(prices_inr, log_returns, weights)

    aapl_spot = float(prices_inr["AAPL"].iloc[-1])
    aapl_vol = float(summary.loc["AAPL", "ann_vol_inr"])
    strike = aapl_spot * 1.05
    opt_res = mc_european_call_antithetic(s0=aapl_spot, k=strike, t=0.5, r=0.06, sigma=aapl_vol)
    credit_res = merton_default_probability(asset_val=100.0, debt_face=68.0, asset_vol=0.32)

    print("\nGenerating charts in reports/ ...")
    generate_reports(prices_inr, log_returns, summary, losses_inr, rolling_losses, metrics, reports_path)

    metrics_df = pd.DataFrame([{
        **metrics,
        "aapl_spot_inr": aapl_spot,
        "aapl_strike_inr": strike,
        "aapl_mc_call_price": opt_res["mc_price"],
        "aapl_bs_call_price": opt_res["bs_price"],
        "aapl_call_std_err": opt_res["std_error"],
        "credit_merton_pd": credit_res["pd_1y"],
        "credit_merton_pd_se": credit_res["pd_se"],
    }])
    metrics_df.to_csv(reports_path / "summary_metrics.csv", index=False)
    summary.to_csv(reports_path / "constituents.csv")

    with sqlite3.connect(reports_path / "risk_ledger.sqlite") as conn:
        metrics_df.to_sql("run_metrics", conn, if_exists="replace", index=False)
        summary.to_sql("constituents", conn, if_exists="replace")

    print("\n" + "="*50)
    print("CROSS-BORDER RISK ENGINE RUN SUMMARY")
    print("="*50)
    print(f"Portfolio Value:        ₹{PORTFOLIO_VALUE_INR:,.2f}")
    print(f"10-Day 99% VaR:         ₹{metrics['var_99_inr']:,.2f} (₹{metrics['var_99_inr']/1e5:.2f} Lakhs)")
    print(f"10-Day 99% CVaR:        ₹{metrics['cvar_99_inr']:,.2f} (₹{metrics['cvar_99_inr']/1e5:.2f} Lakhs)")
    print(f"CVaR Standard Error:    ₹{metrics['cvar_se_inr']:,.2f}")
    print(f"Backtest Exceptions:    {int(metrics['hist_exceptions'])} exceptions in {int(metrics['hist_obs'])} windows")
    print(f"Kupiec POF p-value:     {metrics['kupiec_p_value']:.4f} (Expected: {metrics['kupiec_expected']:.2f})")
    print("-"*50)
    print(f"AAPL 6M 105% Call MC:   ₹{opt_res['mc_price']:.2f} (BS analytical: ₹{opt_res['bs_price']:.2f}, SE: {opt_res['std_error']:.4f})")
    print(f"Merton 1Y Credit PD:    {credit_res['pd_1y']:.2%} (SE: {credit_res['pd_se']:.2%})")
    print("="*50)
    print("Saved outputs to reports/:")
    print("  - pnl_var_cvar.png, var_backtest.png, correlation_heatmap.png, rebased_inr_prices.png")
    print("  - summary_metrics.csv, constituents.csv, risk_ledger.sqlite")

if __name__ == "__main__":
    main()

# Prepare data for plotting
var_threshold = metrics['var_99_inr'] / 1e5
bt_df = pd.DataFrame({'Loss_Lakhs': rolling_losses / 1e5}, index=rolling_losses.index)

# Find exceptions
breaches = bt_df[bt_df['Loss_Lakhs'] > var_threshold]

# Generate Plot
plt.figure(figsize=(12, 6))
sns.set_theme(style='whitegrid')

sns.lineplot(data=bt_df, x=bt_df.index, y='Loss_Lakhs', label='Rolling 10D Loss (₹ Lakhs)', color='#1d4ed8', linewidth=1.5)
plt.axhline(var_threshold, color='#c53030', linestyle='--', linewidth=2.0, label=f'99% MC VaR Threshold (₹{var_threshold:.2f}L)')

if not breaches.empty:
    plt.scatter(breaches.index, breaches['Loss_Lakhs'], color='#b91c1c', s=50, zorder=5, label=f'VaR Breaches / Exceptions ({len(breaches)})')

plt.title('Historical Rolling 10-Day Portfolio Loss vs. 99% Monte Carlo VaR', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Loss (₹ Lakhs)', fontsize=12)
plt.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.9)
plt.tight_layout()
plt.show()

# Define a range of alphas to analyze
alphas = [0.90, 0.95, 0.975, 0.99, 0.995, 0.999]
sensitivity_results = []

# Calculate VaR and CVaR for each alpha level using our simulated losses
for a in alphas:
    var_val = float(losses_inr.quantile(a))
    tail_losses = losses_inr[losses_inr >= var_val]
    cvar_val = float(tail_losses.mean())
    
    # Convert to ₹ Lakhs for presentation
    sensitivity_results.append({
        'Alpha (Confidence)': f'{a*100:.1f}%',
        'VaR (₹ Lakhs)': var_val / 1e5,
        'CVaR (Expected Shortfall - ₹ Lakhs)': cvar_val / 1e5
    })

sens_df = pd.DataFrame(sensitivity_results)
display(sens_df)

# Visualize the sensitivity curve
plt.figure(figsize=(10, 6))
sns.set_theme(style='whitegrid')

plt.plot(sens_df['Alpha (Confidence)'], sens_df['VaR (₹ Lakhs)'], marker='o', linewidth=2.5, color='#e53e3e', label='10-Day VaR')
plt.plot(sens_df['Alpha (Confidence)'], sens_df['CVaR (Expected Shortfall - ₹ Lakhs)'], marker='s', linewidth=2.5, linestyle='--', color='#2b6cb0', label='10-Day CVaR')

plt.title('Sensitivity Analysis of VaR & CVaR to Confidence Level (Alpha)', fontsize=14, fontweight='bold')
plt.xlabel('Confidence Level (Alpha)', fontsize=12)
plt.ylabel('Risk Measure (₹ Lakhs on ₹1 Crore Portfolio)', fontsize=12)
plt.legend(frameon=True, facecolor='white')
plt.tight_layout()
plt.show()
