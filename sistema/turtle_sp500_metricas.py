#!/usr/bin/env python3
"""
Ficha completa de metricas: Turtle (S&P 500 de cada fecha) contra SPY, desde 2001. Descriptivo, sin optimizar.
Usa trades_pit_500.pkl (lo genera turtle_sp500_10pos_test.py). 36,000, 30 posiciones, costo 0.10%.
Sharpe y Sortino con tasa libre de riesgo 0; el efectivo no gana intereses.
Monte Carlo: bootstrap de bloques de 21, 63 y 126 dias, 10,000 trayectorias de 10 años.
"""
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import portafolio_turtle as pt

CAP, N, DIAS = 36000.0, 10000, 2520


def racha(mask):
    m = pd.Series(mask)
    return int(m.groupby((~m).cumsum()).sum().max())


def cartera(eq, spy):
    r, b = eq.pct_change().dropna(), spy.pct_change().dropna()
    años = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / años) - 1
    dd = eq / np.maximum(eq.cummax(), eq.iloc[0]) - 1
    m = eq.resample("ME").last().pct_change().dropna()
    a = eq.resample("YE").last()
    a = a / a.shift(1).fillna(eq.iloc[0]) - 1
    beta = r.cov(b) / b.var()
    te = (r - b).std() * 252 ** .5
    v95, v99 = r.quantile(.05), r.quantile(.01)
    return {
        "Ganancia anual (CAGR) %": cagr * 100, "Ganancia total %": (eq.iloc[-1] / eq.iloc[0] - 1) * 100,
        "Volatilidad anual %": r.std() * 252 ** .5 * 100, "Varianza anual": r.var() * 252,
        "Volatilidad a la baja %": (np.minimum(r, 0) ** 2).mean() ** .5 * 252 ** .5 * 100,
        "Sharpe": r.mean() / r.std() * 252 ** .5,
        "Sortino": r.mean() * 252 / ((np.minimum(r, 0) ** 2).mean() ** .5 * 252 ** .5),
        "Calmar": cagr / abs(dd.min()), "Caida maxima %": dd.min() * 100, "Caida media %": dd.mean() * 100,
        "Indice Ulcer": (dd ** 2).mean() ** .5 * 100, "Mayor racha bajo el maximo (años)": racha(dd < 0) / 252,
        "VaR 95% diario %": v95 * 100, "VaR 99% diario %": v99 * 100,
        "CVaR 95% diario %": r[r <= v95].mean() * 100, "CVaR 99% diario %": r[r <= v99].mean() * 100,
        "Asimetria diaria": r.skew(), "Curtosis en exceso diaria": r.kurt(), "Peor dia %": r.min() * 100,
        "Mejor dia %": r.max() * 100, "Peor mes %": m.min() * 100, "Mejor mes %": m.max() * 100,
        "Meses positivos %": (m > 0).mean() * 100, "Peor año %": a.min() * 100, "Mejor año %": a.max() * 100,
        "Años positivos %": (a > 0).mean() * 100, "Beta frente a SPY": beta, "Correlacion con SPY": r.corr(b),
        "Alfa anual (CAPM) %": (r.mean() - beta * b.mean()) * 252 * 100,
        "Error de seguimiento %": te * 100,
        "Ratio de informacion": (r - b).mean() * 252 / te if te > 0 else np.nan,
    }, a * 100


def operaciones(cerr, rng):
    t = pd.DataFrame(cerr)
    for c in ("fecha_entrada", "fecha_salida"):
        t[c] = pd.to_datetime(t[c])
    r = pd.to_numeric(t["r_backtest"], errors="coerce")
    t = t[r.notna()].assign(r=r.dropna()).sort_values("fecha_salida")
    g, p = t.r[t.r > 0], t.r[t.r <= 0]
    s = t.groupby(t.fecha_entrada.dt.to_period("M"))["r"].agg(["sum", "count"])
    k = rng.integers(0, len(s), (5000, len(s)))
    lo, hi = np.percentile(s["sum"].values[k].sum(1) / s["count"].values[k].sum(1), [2.5, 97.5])
    dur = (t.fecha_salida - t.fecha_entrada).dt.days
    return {
        "Operaciones tomadas": len(t), "Ganadoras %": (t.r > 0).mean() * 100, "Ganancia media (R)": g.mean(),
        "Perdida media (R)": p.mean(), "Ratio ganancia/perdida": g.mean() / abs(p.mean()),
        "Factor de beneficio (R)": g.sum() / abs(p.sum()), "Esperanza por operacion (R)": t.r.mean(),
        "IC95 bajo (R)": lo, "IC95 alto (R)": hi, "Mediana (R)": t.r.median(), "Varianza (R^2)": t.r.var(),
        "Desviacion (R)": t.r.std(), "Asimetria (R)": t.r.skew(), "Curtosis en exceso (R)": t.r.kurt(),
        "SQN (tope 100 operaciones)": t.r.mean() / t.r.std() * min(len(t), 100) ** .5,
        "Peor operacion (R)": t.r.min(), "Mejor operacion (R)": t.r.max(),
        "Perdidas seguidas, maximo": racha((t.r <= 0).values), "Duracion media (dias)": dur.mean(),
        "Esperanza sin el 5% mejor (R)": np.sort(t.r.values)[:-int(np.ceil(len(t) * .05))].mean(),
    }


def montecarlo(rets, rng_seed):
    T, K = rets.shape
    filas = []
    for bloque in (21, 63, 126):
        rng = np.random.default_rng(rng_seed + bloque)
        cagr, dd = np.empty((N, K)), np.empty((N, K))
        for a in range(0, N, 500):
            idx = ((rng.integers(0, T, (500, DIAS // bloque + 1))[:, :, None] + np.arange(bloque)) % T)
            idx = idx.reshape(500, -1)[:, :DIAS]
            for k in range(K):
                eq = np.cumprod(1 + rets[:, k][idx], axis=1)
                dd[a:a + 500, k] = (eq / np.maximum(np.maximum.accumulate(eq, axis=1), 1) - 1).min(1) * 100
                cagr[a:a + 500, k] = (eq[:, -1] ** (252 / DIAS) - 1) * 100
        filas.append((bloque, cagr, dd))
    return filas


def main():
    rng = np.random.default_rng(7)
    tr = pd.read_pickle("trades_pit_500.pkl")
    ohlcv = pickle.load(open("sp500_pit_ohlcv.pkl", "rb"))
    spy = pt._bajar("SPY", "1999-01-01")[1]
    cal = spy.index[spy.index >= "2001-01-01"]
    P = pd.DataFrame({k: ohlcv[k]["Close"] for k in set(tr["ticker"])}).reindex(cal).ffill()
    prio = tr["atr_pct"].fillna(-1e18).to_dict()
    curvas = {"SPY": CAP * spy.reindex(cal) / spy.reindex(cal).iloc[0]}
    ops = {}
    for rk in (0.20, 0.50):
        n = f"Turtle {rk:.2f}%"
        eq, cerr, info = pt.simular(tr, P, cal, CAP, rk, 30, 0.10, prioridad=prio)
        curvas[n], ops[n] = eq, operaciones(cerr, rng)
        print(n, "info:", {k: v for k, v in info.items() if np.isscalar(v)})
    res = {n: cartera(e, curvas["SPY"]) for n, e in curvas.items()}
    M = pd.DataFrame({n: x[0] for n, x in res.items()})
    A = pd.DataFrame({n: x[1] for n, x in res.items()})
    A.index = A.index.year
    O = pd.DataFrame(ops)
    rets = pd.DataFrame(curvas).pct_change().dropna().values
    mc = montecarlo(rets, 100)
    filas = []
    for bloque, cagr, dd in mc:
        for k, n in enumerate(curvas):
            filas.append({"bloque": bloque, "cartera": n, "CAGR p5": np.percentile(cagr[:, k], 5),
                          "CAGR p50": np.median(cagr[:, k]), "CAGR p95": np.percentile(cagr[:, k], 95),
                          "caida p50": np.median(dd[:, k]), "caida peor 5%": np.percentile(dd[:, k], 5),
                          "P(caida>20%)": (dd[:, k] < -20).mean() * 100, "P(caida>40%)": (dd[:, k] < -40).mean() * 100,
                          "P(perder)": (cagr[:, k] < 0).mean() * 100,
                          "P(superar SPY)": np.nan if k == 0 else (cagr[:, k] > cagr[:, 0]).mean() * 100})
    MC = pd.DataFrame(filas)
    for nombre, d in [("metricas_cartera", M), ("metricas_operaciones", O), ("rendimiento_anual", A)]:
        d.round(4).to_csv(f"{nombre}.csv")
        print(f"\n=== {nombre} ===\n{d.round(3).to_string()}")
    MC.round(2).to_csv("metricas_montecarlo.csv", index=False)
    print(MC.round(1).to_string(index=False))

    col = ["#555555", "#1d5fa7", "#d1495b"]
    fig, ax = plt.subplots(3, 1, figsize=(8, 12))
    A.plot.bar(ax=ax[0], color=col, width=.8)
    ax[0].set_title("Ganancia por año %")
    for n, c in zip(curvas, col):
        ax[1].plot(curvas[n].pct_change().rolling(252).std() * 252 ** .5 * 100, color=c, label=n)
    ax[1].set_title("Volatilidad anualizada (ventana de 1 año) %")
    ax[1].legend()
    x = np.linspace(5, 70, 200)
    for k, (n, c) in enumerate(zip(curvas, col)):
        ax[2].plot(x, [(mc[1][2][:, k] < -v).mean() * 100 for v in x], color=c, label=n)
    ax[2].set(title="Monte Carlo 10 años: probabilidad de caer más de X %", xlabel="X %")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig("metricas_turtle.png", dpi=130)


if __name__ == "__main__":
    main()
