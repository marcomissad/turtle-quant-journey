#!/usr/bin/env python3
"""
Grafico de capital y caidas: Turtle (S&P 500 de cada fecha) contra SPY, desde 2001.
Usa trades_pit_500.pkl, que genera turtle_sp500_10pos_test.py. Cartera: 36,000, 30 posiciones, costo 0.10%.
"""
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import portafolio_turtle as pt


def main():
    tr = pd.read_pickle("trades_pit_500.pkl")
    ohlcv = pickle.load(open("sp500_pit_ohlcv.pkl", "rb"))
    spy = pt._bajar("SPY", "1999-01-01")[1]
    cal = spy.index[spy.index >= "2001-01-01"]
    P = pd.DataFrame({k: ohlcv[k]["Close"] for k in set(tr["ticker"])}).reindex(cal).ffill()
    prio = tr["atr_pct"].fillna(-1e18).to_dict()
    curvas = {"SPY": 36000 * spy.reindex(cal) / spy.reindex(cal).iloc[0]}
    for rk in (0.20, 0.50):
        curvas[f"Turtle riesgo {rk:.2f}%"] = pt.simular(tr, P, cal, 36000, rk, 30, 0.10, prioridad=prio)[0]
    fig, ax = plt.subplots(2, 1, figsize=(8, 8.5), sharex=True)
    for (n, eq), c in zip(curvas.items(), ["#555555", "#1d5fa7", "#d1495b"]):
        dd = 100 * (eq / np.maximum(eq.cummax(), 36000) - 1)
        años = (eq.index[-1] - eq.index[0]).days / 365.25
        cagr = 100 * ((eq.iloc[-1] / 36000) ** (1 / años) - 1)
        print(f"{n}: CAGR {cagr:.1f}% maxDD {dd.min():.1f}%")
        ax[0].plot(eq.index, eq, color=c, lw=1.4, label=f"{n}: {cagr:.1f}% anual")
        ax[1].plot(eq.index, dd, color=c, lw=1.1)
    ax[0].set_yscale("log")
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax[0].set_title("Capital desde 2001 (36,000 USD iniciales, escala log)")
    ax[1].set_title("Caída desde el máximo %")
    ax[0].legend()
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig("turtle_vs_spy.png", dpi=130)


if __name__ == "__main__":
    main()
