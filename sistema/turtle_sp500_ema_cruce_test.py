#!/usr/bin/env python3
"""
Cruce EMA 50/200 (solo compras) en SPY y en el S&P 500 de cada fecha. Desde 2001.

Comprado mientras EMA50 > EMA200. La señal del cierre se ejecuta al cierre siguiente. Costo 0.05% por lado.
En las acciones: el dinero se reparte en partes iguales entre los miembros con señal. Efectivo sin intereses.

CRITERIOS, fijados antes de ver resultados (25/12/2026):
  SUPERA SPY : CAGR mayor y caida maxima igual o menor en 2001-2013 y en 2014-hoy.
  APORTA     : (acciones) Calmar mayor que tener TODOS los miembros a partes iguales, en los dos tramos.
"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import portafolio_turtle as pt
import turtle_sp500_pit_test as PIT

LADO = 0.0005
TRAMOS = {"2001-hoy": ("2001-01-01", "2100-01-01"), "2001-2013": ("2001-01-01", "2013-12-31"),
          "2014-hoy": ("2014-01-01", "2100-01-01")}


def señal(c):
    return c.ewm(span=50, adjust=False).mean() > c.ewm(span=200, adjust=False, min_periods=200).mean()


def cartera(mask, ret):
    w = mask.div(mask.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    bruto = (w.shift(1) * ret.fillna(0.0)).sum(axis=1)
    return bruto - w.diff().abs().sum(axis=1).shift(1).fillna(0.0) * LADO


def medir(r):
    eq = (1 + r).cumprod()
    cagr = (eq.iloc[-1] ** (365.25 / (r.index[-1] - r.index[0]).days) - 1) * 100
    dd = (eq / np.maximum(eq.cummax(), 1) - 1).min() * 100
    return {"cagr": cagr, "maxdd": dd, "sharpe": r.mean() / r.std() * 252 ** .5, "calmar": cagr / abs(dd)}


def main():
    fechas, miembros = PIT.lista_historica()
    ohlcv = pickle.load(open("sp500_pit_ohlcv.pkl", "rb"))
    spy = pt._bajar("SPY", "1993-01-01")[1]
    cal = spy.index
    C = pd.DataFrame({t: h["Close"] for t, h in ohlcv.items()}).reindex(cal)
    ret = C.ffill(limit=5) / C.ffill(limit=5).shift(1) - 1
    S = pd.DataFrame({t: señal(h["Close"]) for t, h in ohlcv.items()}).reindex(cal).eq(True)
    M = np.zeros(C.shape, bool)
    col = {t: i for i, t in enumerate(C.columns)}
    idx = np.searchsorted(fechas, cal.values, side="right") - 1
    for fila, i in enumerate(idx):
        if i >= 0:
            M[fila, [col[t] for t in miembros[i] if t in col]] = True
    M = pd.DataFrame(M, index=cal, columns=C.columns) & C.notna()

    # 0 o 1 en SPY; la señal del dia t se compra al cierre de t+1
    pos = señal(spy).astype(float).shift(1).fillna(0.0)
    r_spy = spy.pct_change().fillna(0.0)
    series = {
        "SPY comprar y mantener": r_spy,
        "SPY cruce 50/200": pos.shift(1).fillna(0.0) * r_spy - pos.diff().abs().fillna(0.0) * LADO,
        "500 cruce 50/200": cartera((M & S).shift(1, fill_value=False).astype(float), ret),
        "500 iguales (sin señal)": cartera(M.shift(1, fill_value=False).astype(float), ret),
    }
    tablas = {}
    for tn, (a, b) in TRAMOS.items():
        tablas[tn] = pd.DataFrame({n: medir(r[(r.index >= a) & (r.index <= b)]) for n, r in series.items()}).T
        print(f"\n--- {tn} ---\n{tablas[tn].round(2)}")
    mit = ["2001-2013", "2014-hoy"]
    for n in ["SPY cruce 50/200", "500 cruce 50/200"]:
        ok = all(tablas[t].loc[n, "cagr"] > tablas[t].loc["SPY comprar y mantener", "cagr"]
                 and tablas[t].loc[n, "maxdd"] >= tablas[t].loc["SPY comprar y mantener", "maxdd"] for t in mit)
        print(f"{n}: SUPERA SPY: {'SI' if ok else 'NO'}")
    ap = all(tablas[t].loc["500 cruce 50/200", "calmar"] > tablas[t].loc["500 iguales (sin señal)", "calmar"] for t in mit)
    print(f"500 cruce APORTA frente a tenerlas todas: {'SI' if ap else 'NO'}")
    cambios = pos[pos.index >= "2001-01-01"].diff().abs().sum()
    print(f"cruces en SPY desde 2001: {int(cambios)} | datos hasta {cal[-1].date()}")

    fig, ax = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    for n, r in series.items():
        r = r[r.index >= "2001-01-01"]
        eq = (1 + r).cumprod()
        ax[0].plot(eq.index, eq * 36000, label=n, lw=1.4)
        ax[1].plot(eq.index, 100 * (eq / np.maximum(eq.cummax(), 1) - 1), lw=1.1)
    ax[0].set_yscale("log")
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_title("Capital desde 2001 (36,000 iniciales, escala log)")
    ax[1].set_title("Caída desde el máximo %")
    ax[0].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig("ema_cruce_50_200.png", dpi=130)


if __name__ == "__main__":
    main()
