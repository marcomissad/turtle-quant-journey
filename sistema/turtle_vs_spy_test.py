#!/usr/bin/env python3
"""
Turtle contra el S&P 500 (SPY con dividendos), solos y mezclados. No modifica ningun script existente.

CARTERAS: SPY 100% | Turtle sola con riesgo 0.15%, 0.20% y 0.50% | mezclas SPY + Turtle (75/25 y 50/50,
con la Turtle a 0.20% y 0.50%), rebalanceadas cada mes. Turtle: 36,000, 30 posiciones, costo 0.10%,
prioridad ALTA_VOL, efectivo libre sin intereses.

VENTANAS: 780 acciones 2016-11 -> 2026-10 y 2000 -> 2026. Watchlist 2016-11 -> 2026-10 solo como referencia.

CRITERIO, fijado antes de ver resultados (25/12/2026): una cartera "supera al S&P" solo si, en las 780
acciones y en LAS DOS ventanas, tiene CAGR mayor que SPY y una caida maxima igual o menor.
La watchlist no decide (se eligio sabiendo que acciones subieron). Las 780 tambien son sobrevivientes,
asi que incluso ahi la Turtle sale favorecida. Se prueban 7 carteras: alguna puede pasar por azar.

Uso (en la carpeta Sectores):  python turtle_vs_spy_test.py       (varios minutos)
Guarda: turtle_vs_spy_resultados.csv
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import portafolio_turtle as pt
from turtle_skip_test import wilder_atr_pct

AQUI = Path(__file__).resolve().parent
CAPITAL, COSTO, MAX_POS = 36000.0, 0.10, 30
RIESGOS = [0.15, 0.20, 0.50]
MEZCLAS = [(0.75, 0.20), (0.50, 0.20), (0.75, 0.50), (0.50, 0.50)]   # (peso SPY, riesgo Turtle)
FECHAS = ["fecha_entrada", "fecha_parcial", "fecha_salida"]


def limpiar(h):
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    idx = pd.to_datetime(h.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    h = h.copy()
    h.index = idx.normalize()
    return h


def poner_atr(tr, ohlcv):
    atr = {t: wilder_atr_pct(ohlcv[t]) for t in set(tr["ticker"])}
    tr["atr_pct"] = [atr[t].get(f, np.nan) for t, f in zip(tr["ticker"], tr["fecha_entrada"])]
    return tr


def datos_780():
    oh = pickle.load(open(AQUI / "oos_acciones_ohlcv.pkl", "rb"))
    oh = {t: limpiar(h) for t, h in oh.items()}
    tr = pd.read_csv(AQUI / "cartera780_trades_T_780.csv")
    for c in FECHAS:
        tr[c] = pd.to_datetime(tr[c], errors="coerce")
    tr = tr.dropna(subset=["fecha_entrada", "precio_entrada", "riesgo_inicial"])
    tr = tr[(tr["riesgo_inicial"] > 0) & tr["ticker"].isin(list(oh))].reset_index(drop=True)
    tr["precio_parcial"] = tr["precio_entrada"] + pt.TARGET_R * tr["riesgo_inicial"]
    tr["riesgo_pct_precio"] = tr["riesgo_inicial"] / tr["precio_entrada"]
    precios = {t: oh[t]["Close"].astype(float) for t in set(tr["ticker"])}
    return poner_atr(tr, oh), precios


def datos_watchlist():
    oh = pickle.load(open(AQUI / "turtle_features_ohlcv.pkl", "rb"))
    oh = {t: limpiar(h) for t, h in oh.items()}
    tr = pt.cargar_trades(AQUI / "etiquetado_turtle.csv")
    tr = tr[tr["ticker"].isin(list(oh))].reset_index(drop=True)
    precios = pt.cargar_precios(tr["ticker"].unique(),
                                (tr["fecha_entrada"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    tr = tr[tr["ticker"].isin(list(precios))].reset_index(drop=True)
    return poner_atr(tr, oh), {t: precios[t] for t in set(tr["ticker"])}


def mezclar(spy, turtle, w):
    """Curva con peso w en SPY, rebalanceada al inicio de cada mes."""
    d = pd.DataFrame({"s": spy.pct_change().fillna(0), "t": turtle.pct_change().fillna(0)})
    partes, base = [], 1.0
    for _, m in d.groupby(d.index.to_period("M")):
        v = base * (w * (1 + m["s"]).cumprod() + (1 - w) * (1 + m["t"]).cumprod())
        partes.append(v)
        base = v.iloc[-1]
    return pd.concat(partes) * CAPITAL


def medir(eq):
    años = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = ((eq.iloc[-1] / CAPITAL) ** (1 / años) - 1) * 100
    dd = (eq / np.maximum(eq.cummax(), CAPITAL) - 1).min() * 100
    return round(cagr, 1), round(dd, 1)


def ventana(nombre, tr, precios, spy, desde, hasta):
    cal = spy.index[(spy.index >= desde) & (spy.index <= hasta)]
    t = tr[(tr["fecha_entrada"] >= cal[0]) & (tr["fecha_entrada"] <= cal[-1])].reset_index(drop=True)
    P = pd.DataFrame(precios).reindex(cal).ffill()
    prio = t["atr_pct"].fillna(-1e18).to_dict()
    spy_eq = CAPITAL * spy.reindex(cal) / spy.reindex(cal).iloc[0]
    curvas = {}
    for r in RIESGOS:
        eq, _, _ = pt.simular(t, P, cal, CAPITAL, r, MAX_POS, COSTO, prioridad=prio)
        curvas[r] = eq
    carteras = {"SPY 100%": spy_eq}
    carteras.update({f"Turtle {r:.2f}%": curvas[r] for r in RIESGOS})
    carteras.update({f"SPY {int(w*100)} / Turtle {r:.2f}%": mezclar(spy_eq, curvas[r], w) for w, r in MEZCLAS})
    print(f"\n--- {nombre}  ({cal[0].date()} -> {cal[-1].date()}) ---")
    print(f"{'cartera':24s} {'CAGR%':>6s} {'maxDD%':>7s} {'Calmar':>6s}")
    out = []
    for n, eq in carteras.items():
        c, d = medir(eq)
        print(f"{n:24s} {c:6.1f} {d:7.1f} {c/abs(d) if d else 0:6.2f}")
        out.append(dict(ventana=nombre, cartera=n, cagr=c, maxdd=d))
    return out


def main():
    spy = pt._bajar("SPY", "1999-12-01")[1]
    print("Preparando las 780 acciones...")
    tr7, pr7 = datos_780()
    fin = min(max(s.index[-1] for s in pr7.values()), spy.index[-1])
    d16 = pd.Timestamp("2016-11-01")
    filas = ventana("780 acciones 2016-2026", tr7, pr7, spy, d16, fin)
    filas += ventana("780 acciones 2000-2026", tr7, pr7, spy, pd.Timestamp("2000-01-03"), fin)
    trw, prw = datos_watchlist()
    filas += ventana("Watchlist 2016-2026 (referencia, sesgada)", trw, prw, spy, d16, fin)

    r = pd.DataFrame(filas)
    r.to_csv(AQUI / "turtle_vs_spy_resultados.csv", index=False)
    print("\nVEREDICTO (780 acciones, las dos ventanas):")
    dos = r[r["ventana"].str.startswith("780")]
    ref = dos[dos["cartera"] == "SPY 100%"].set_index("ventana")
    for n, g in dos[dos["cartera"] != "SPY 100%"].groupby("cartera", sort=False):
        ok = all(x.cagr > ref.loc[x.ventana, "cagr"] and x.maxdd >= ref.loc[x.ventana, "maxdd"] for x in g.itertuples())
        print(f"  {n:24s} {'SUPERA al S&P' if ok else 'no lo supera'}")


if __name__ == "__main__":
    main()
