#!/usr/bin/env python3
"""
Rotacion mensual de lideres del S&P 500 (composicion de cada fecha). Sin reglas Turtle.

Cada fin de mes: entre los miembros de ese dia, comprar a partes iguales las K que mas subieron en el ultimo
mes, mantener un mes y rotar. Costo 0.10% ida y vuelta sobre lo que cambia. Desde 2001.

CRITERIOS, fijados antes de ver resultados (25/12/2026). Decide SOLO K=50 con 1 mes (la idea original).
K=10 y los plazos de 6 y 12 meses (saltando el ultimo mes) son informativos.
  SELECCION  : percentil >= 95 en Calmar y en Sharpe frente a 1,000 carteras de 50 al azar.
  SUPERA SPY : CAGR mayor y caida maxima igual o menor en 2001-2013 y en 2014-hoy.

LIMITES: faltan precios de muchas empresas retiradas; se compra al mismo cierre que da la señal;
caidas medidas a fin de mes; sin impuestos ni comision minima.
"""
import pickle
import numpy as np
import pandas as pd
import portafolio_turtle as pt
import turtle_sp500_pit_test as PIT

COSTO, AZAR = 0.001, 1000
TRAMOS = {"2001-hoy": ("2001-01", "2100-01"), "2001-2013": ("2001-01", "2013-12"), "2014-hoy": ("2014-01", "2100-01")}


def medir(r):
    eq = np.r_[1.0, np.cumprod(1 + r.values)]
    cagr = (eq[-1] ** (12 / len(r)) - 1) * 100
    dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    return {"cagr": cagr, "maxdd": dd, "sharpe": r.mean() / r.std() * 12 ** .5, "calmar": cagr / abs(dd)}


def main():
    fechas, miembros = PIT.lista_historica()
    ohlcv = pickle.load(open("sp500_pit_ohlcv.pkl", "rb"))
    spy = pt._bajar("SPY", "1999-01-01")[1]
    fin_mes = spy.index.to_series().groupby(spy.index.to_period("M")).last()
    if spy.index[-1].day < 27:          # ultimo mes incompleto
        fin_mes = fin_mes.iloc[:-1]
    cierres = pd.DataFrame({t: h["Close"] for t, h in ohlcv.items()})
    cierres = cierres.reindex(cierres.index.union(spy.index)).ffill(limit=5)
    M = cierres.loc[fin_mes.values]
    M.index = fin_mes.index
    ultimo = pd.DataFrame({t: h["Close"] for t, h in ohlcv.items()}).ffill().reindex(cierres.index).ffill().loc[fin_mes.values]
    ultimo.index = fin_mes.index
    señales = {"1m": M / M.shift(1) - 1, "6-1m": M.shift(1) / M.shift(6) - 1, "12-1m": M.shift(1) / M.shift(12) - 1}
    col = {t: i for i, t in enumerate(M.columns)}
    rng = np.random.default_rng(7)

    meses = [p for p in M.index if p >= pd.Period("2000-12", "M")]
    nombres = [f"{s} top{k}" for s in señales for k in (10, 50)] + ["Todas iguales", "SPY"]
    ret = {n: [] for n in nombres}
    azar = np.zeros((AZAR, len(meses) - 1))
    antes = {n: set() for n in nombres}
    antes_az = [set() for _ in range(AZAR)]
    cobertura, idx = [], []
    for j, (m, sig) in enumerate(zip(meses[:-1], meses[1:])):
        d = fin_mes[m]
        i = np.searchsorted(fechas, np.datetime64(d), side="right") - 1
        base = M.loc[m]
        eleg = [t for t in miembros[i] if t in col and not np.isnan(base[t]) and not np.isnan(señales["12-1m"].at[m, t])]
        cobertura.append((m.year, len(eleg), len(miembros[i])))
        r = (ultimo.loc[sig, eleg] / base[eleg] - 1).values
        pos = {t: k for k, t in enumerate(eleg)}

        def paso(sel, prev):
            nuevo = 1 - len(prev & sel) / len(sel)
            return np.mean([r[pos[t]] for t in sel]) - nuevo * COSTO

        for s, tabla in señales.items():
            orden = tabla.loc[m, eleg].dropna().sort_values(ascending=False).index
            for k in (10, 50):
                n = f"{s} top{k}"
                sel = set(orden[:k])
                ret[n].append(paso(sel, antes[n]))
                antes[n] = sel
        ret["Todas iguales"].append(r.mean())
        ret["SPY"].append(spy[fin_mes[sig]] / spy[d] - 1)
        for a in range(AZAR):
            ks = rng.choice(len(eleg), 50, replace=False)
            sel = {eleg[x] for x in ks}
            nuevo = 1 - len(antes_az[a] & sel) / 50
            azar[a, j] = r[ks].mean() - nuevo * COSTO
            antes_az[a] = sel
        idx.append(sig)

    R = pd.DataFrame(ret, index=pd.PeriodIndex(idx))
    AZ = pd.DataFrame(azar.T, index=R.index)
    cob = pd.DataFrame(cobertura, columns=["año", "con", "total"]).groupby("año").mean()
    print("cobertura media:", {a: f"{int(100 * x.con / x.total)}%" for a, x in cob.iloc[::5].iterrows()})
    print("datos hasta", R.index[-1], "| mayor retorno mensual de una accion:", round(float((ultimo / M.shift(1) - 1).max().max()), 2))
    tablas = {}
    for tn, (a, b) in TRAMOS.items():
        X = R.loc[pd.Period(a, "M"):pd.Period(min(b, str(R.index[-1])), "M")]
        tablas[tn] = pd.DataFrame({n: medir(X[n]) for n in X}).T
        print(f"\n--- {tn} ---\n{tablas[tn].round(2)}")
    am = pd.DataFrame([medir(AZ[c]) for c in AZ])
    print("\nazar 50 (2001-hoy): mediana", am.median().round(2).to_dict())
    for s in señales:
        f = tablas["2001-hoy"].loc[f"{s} top50"]
        pc, ps = 100 * (am.calmar < f.calmar).mean(), 100 * (am.sharpe < f.sharpe).mean()
        sup = all(tablas[t].loc[f"{s} top50", "cagr"] > tablas[t].loc["SPY", "cagr"]
                  and tablas[t].loc[f"{s} top50", "maxdd"] >= tablas[t].loc["SPY", "maxdd"] for t in ("2001-2013", "2014-hoy"))
        print(f"{s} top50: percentil Calmar {pc:.0f} Sharpe {ps:.0f} | SUPERA SPY: {'SI' if sup else 'NO'}")
    R.to_csv("rotacion_mensual.csv")


if __name__ == "__main__":
    main()
