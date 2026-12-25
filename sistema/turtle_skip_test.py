#!/usr/bin/env python3
"""
Prueba de la regla de skip del Sistema 1 (Dennis/Eckhardt) en tus datos
=========================================================================

La regla: si la ultima señal S1 de una accion termino ganadora, se salta la siguiente
señal S1 de esa accion (el S2 de 55 dias toma todo). Tu backtest la aplica
(APLICAR_REGLA_SKIP_S1 = True) pero nunca medimos si ayuda. Aqui se mide.

El script regenera los trades del backtest dos veces, con la MISMA logica de entrada y
de gestion de backtest_turtle_hibrido.py y turtle_gestion_salida.py:
    CON skip (como el backtest validado)  |  SIN skip (el S1 toma todas sus rupturas)
usando 10 años de historia desde el cache de OHLCV, y compara:

  1. REPRODUCCION: cuantos trades con skip coinciden con etiquetado_turtle.csv (control
     de que el script replica tu backtest).
  2. NIVEL TRADE: R medio, mediana, profit factor y % con R >= 3 de cada conjunto, y las
     señales S1 que el skip OMITE contra las que TOMA (R medio con intervalo por bootstrap
     de semanas). Si las omitidas rinden peor, la regla tiene sentido; si rinden igual o
     mejor, esta quitando buenas señales.
  3. NIVEL CARTERA: la cartera de siempre (36,000, riesgo 0.5%, 30 posiciones, costo 0.10%,
     prioridad ALTA_VOL y ordenes aleatorios compartidos entre ambos conjuntos para que la
     comparacion sea pareada) en TRAIN, TEST y todo el periodo.

La regla SIRVE si: las señales omitidas rinden peor que las tomadas (intervalo del 95% de
la diferencia por debajo de cero) Y la cartera CON skip mejora el Calmar en >= 75% de los
ordenes en TRAIN y en TEST. Si no, no aporta y se puede dejar como esta o quitar.

Uso:
    python turtle_skip_test.py                 (~8-12 min la primera vez)
    python turtle_skip_test.py --n-random 100
Requiere: backtest_turtle_hibrido.py, turtle_gestion_salida.py, portafolio_turtle.py,
turtle_features_ohlcv.pkl, portafolio_turtle_precios.pkl, etiquetado_turtle.csv
Guarda: turtle_skip_trades_conskip.csv, turtle_skip_trades_sinskip.csv
"""

import argparse
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_turtle_hibrido as bt
import portafolio_turtle as pt

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent
G = {}


def trades_ticker(args_):
    t, hist = args_
    out = {"con": [], "sin": []}
    for nombre, flag in (("con", True), ("sin", False)):
        bt.APLICAR_REGLA_SKIP_S1 = flag
        for sistema in bt.SISTEMAS_ENTRADA:
            out[nombre].extend(bt.backtest_ticker_sistema(t, hist, sistema))
    return t, out


def wilder_atr_pct(h):
    c, hi, lo = h["Close"], h["High"], h["Low"]
    pc = c.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 20, adjust=False, min_periods=20).mean() / c


def init_worker(sets, P, cal, corte, args):
    G.update(sets=sets, P=P, cal=cal, corte=corte, args=args)


def job(x):
    nombre, ventana, tipo, semilla = x
    a = G["args"]
    t = G["sets"][nombre]["trades"]
    cal = G["cal"]
    corte = G["corte"]
    if ventana == "TRAIN":
        t, c = t[t["fecha_entrada"] < corte], cal[cal < corte]
    elif ventana == "TEST":
        t, c = t[t["fecha_entrada"] >= corte], cal[cal >= corte]
    else:
        c = cal
    if tipo == "ALTA":
        pr = G["sets"][nombre]["alta"]
    else:
        u = np.random.default_rng(semilla).random(G["sets"]["n_claves"])
        pos = G["sets"][nombre]["pos"]
        pr = {i: u[p] for i, p in pos.items()}
    eq, cerr, info = pt.simular(t, G["P"], c, a.capital, a.riesgo, a.max_pos, a.costo, prioridad=pr)
    m = pt.metricas(eq, a.capital)
    return nombre, ventana, tipo, semilla, m["cagr_pct"], m["max_dd_pct"], m["calmar"], len(cerr)


def resumen_trades(nombre, d):
    c = d["r_combinado"].astype(float)
    gan, per = c[c > 0].sum(), -c[c < 0].sum()
    return {"conjunto": nombre, "trades": len(c), "R_medio": round(c.mean(), 3), "R_mediana": round(c.median(), 2),
            "win_%": round((c > 0).mean() * 100, 1), "PF": round(gan / per, 2) if per > 0 else np.nan,
            "%R>=3": round((c >= 3).mean() * 100, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etiquetado", default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--ohlcv", default=str(CARPETA / "turtle_features_ohlcv.pkl"))
    ap.add_argument("--capital", type=float, default=36000.0)
    ap.add_argument("--riesgo", type=float, default=0.5)
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--costo", type=float, default=0.10)
    ap.add_argument("--n-random", type=int, default=60)
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1))
    ap.add_argument("--tickers", default=None, help="prueba rapida")
    args = ap.parse_args()

    ohlcv = pickle.load(open(args.ohlcv, "rb"))
    et = pd.read_csv(args.etiquetado, parse_dates=["fecha_entrada"])
    tickers = sorted(set(et["ticker"]))
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    corte = et.loc[et["periodo"] == "TEST", "fecha_entrada"].min()
    et = et[et["ticker"].isin(tickers)]

    fin = max(h.index[-1] for h in ohlcv.values())
    ini = fin - pd.DateOffset(years=10)
    tareas = [(t, ohlcv[t][ohlcv[t].index >= ini]) for t in tickers if t in ohlcv]
    print(f"Regenerando trades CON y SIN skip para {len(tareas)} tickers ({ini.date()} -> {fin.date()})...")
    t0 = time.time()
    res = {"con": [], "sin": []}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (t, out) in enumerate(ex.map(trades_ticker, tareas, chunksize=2)):
            res["con"].extend(out["con"])
            res["sin"].extend(out["sin"])
            if (i + 1) % max(len(tareas) // 6, 1) == 0:
                print(f"  {i + 1}/{len(tareas)} tickers ({time.time() - t0:.0f}s)")
    dfs = {}
    for nombre in ("con", "sin"):
        d = pd.DataFrame(res[nombre])
        d = d[(d["direccion"] == "ALCISTA") & d["r_combinado"].notna() & ~d["abierta_al_final"]]
        d.to_csv(CARPETA / f"turtle_skip_trades_{nombre}skip.csv", index=False)
        dfs[nombre] = d
    claves = ["ticker", "sistema", "fecha_entrada"]
    con_k = dfs["con"].assign(fecha_entrada=pd.to_datetime(dfs["con"]["fecha_entrada"]))
    sin_k = dfs["sin"].assign(fecha_entrada=pd.to_datetime(dfs["sin"]["fecha_entrada"]))

    print("\n" + "=" * 100)
    print("1. REPRODUCCION: trades CON skip de este script contra etiquetado_turtle.csv")
    print("=" * 100)
    hasta = et["fecha_entrada"].max()
    a_ = set(map(tuple, con_k[con_k["fecha_entrada"] <= hasta][claves].values))
    b_ = set(map(tuple, et[claves].values))
    print(f"  etiquetado: {len(b_)} trades | regenerados: {len(a_)} | coinciden: {len(a_ & b_)} "
          f"({len(a_ & b_) / max(len(b_), 1) * 100:.1f}% de los del etiquetado)")
    print("  (pequeñas diferencias son normales: el etiquetado se genero con el historial de yfinance de ese dia)")

    print("\n" + "=" * 100)
    print("2. NIVEL TRADE: ¿las señales S1 que el skip OMITE rinden peor que las que TOMA?")
    print("=" * 100)
    print(pd.DataFrame([resumen_trades("CON skip (backtest validado)", con_k),
                        resumen_trades("SIN skip (S1 toma todo)", sin_k)]).to_string(index=False))
    s1 = sin_k[sin_k["sistema"] == "S1"].copy()
    tomadas = set(map(tuple, con_k[con_k["sistema"] == "S1"][claves].values))
    s1["omitida"] = [tuple(x) not in tomadas for x in s1[claves].values]
    s1["semana"] = s1["fecha_entrada"].dt.to_period("W").astype(str)
    om, tm = s1[s1["omitida"]]["r_combinado"].astype(float), s1[~s1["omitida"]]["r_combinado"].astype(float)
    print(f"\n  Señales S1 en el conjunto SIN skip: {len(s1)} | tomadas por el backtest con skip: {len(tm)} | omitidas por el skip: {len(om)}")
    print(f"  R medio  TOMADAS {tm.mean():+.3f} (mediana {tm.median():+.2f}, %R>=3 {(tm >= 3).mean() * 100:.1f}) | "
          f"OMITIDAS {om.mean():+.3f} (mediana {om.median():+.2f}, %R>=3 {(om >= 3).mean() * 100:.1f})")
    rng = np.random.default_rng(0)
    semanas = s1["semana"].unique()
    grp = {w: g for w, g in s1.groupby("semana")}
    difs = []
    for _ in range(1000):
        muestra = pd.concat([grp[w] for w in rng.choice(semanas, len(semanas))])
        a1, b1 = muestra[muestra["omitida"]]["r_combinado"].astype(float), muestra[~muestra["omitida"]]["r_combinado"].astype(float)
        if len(a1) and len(b1):
            difs.append(a1.mean() - b1.mean())
    lo, hi = np.percentile(difs, [2.5, 97.5])
    print(f"  Diferencia de R medio (omitidas - tomadas): {om.mean() - tm.mean():+.3f}  intervalo 95% por bootstrap de semanas "
          f"[{lo:+.3f}, {hi:+.3f}]")
    print("  -> " + ("las omitidas rinden PEOR (el intervalo esta por debajo de 0): la regla tiene sustento." if hi < 0 else
                     "el intervalo incluye 0 o es positivo: NO hay evidencia de que las omitidas sean peores."))

    # ---------------- cartera
    sets = {}
    union = pd.concat([con_k[claves], sin_k[claves]]).drop_duplicates().reset_index(drop=True)
    pos_k = {tuple(r): i for i, r in enumerate(union.values.tolist())}
    atr = {t: wilder_atr_pct(ohlcv[t]) for t in tickers if t in ohlcv}
    for nombre, d in (("con", dfs["con"]), ("sin", dfs["sin"])):
        path = CARPETA / f"turtle_skip_trades_{nombre}skip.csv"
        tr_ = pt.cargar_trades(str(path))
        keys = list(zip(tr_["ticker"], tr_["sistema"], tr_["fecha_entrada"]))
        tr_["atr_pct"] = [atr[t].get(f, np.nan) if t in atr else np.nan for t, s, f in keys]
        sets[nombre] = {"trades": tr_,
                        "alta": tr_["atr_pct"].fillna(-1e18).to_dict(),
                        "pos": {i: pos_k[(t, s, pd.Timestamp(f))] for i, (t, s, f) in zip(tr_.index, keys)}}
    sets["n_claves"] = len(union)
    precios = pt.cargar_precios(sorted(set(tickers)), (pd.Timestamp(ini) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    spy = precios["SPY"]
    cal = spy.index[spy.index >= min(sets["con"]["trades"]["fecha_entrada"].min(), sets["sin"]["trades"]["fecha_entrada"].min())]
    P = pd.DataFrame({t: s for t, s in precios.items() if t in set(tickers)}).reindex(cal).ffill()

    tareas = []
    for v in ("TRAIN", "TEST", "TODO"):
        for nombre in ("con", "sin"):
            tareas.append((nombre, v, "ALTA", 0))
            tareas += [(nombre, v, "RAND", s) for s in range(args.n_random)]
    print(f"\nSimulaciones de cartera: {len(tareas)}, {args.workers} procesos...")
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(sets, P, cal, corte, args)) as ex:
        for i, r in enumerate(ex.map(job, tareas, chunksize=2)):
            out.append(r)
            if (i + 1) % max(len(tareas) // 6, 1) == 0:
                print(f"  {i + 1}/{len(tareas)} ({time.time() - t0:.0f}s)")
    R = pd.DataFrame(out, columns=["conjunto", "ventana", "tipo", "semilla", "CAGR", "DD", "Calmar", "trades"])

    print("\n" + "=" * 100)
    print("3. NIVEL CARTERA: CON skip contra SIN skip (pareado en los mismos ordenes aleatorios)")
    print("=" * 100)
    filas = []
    ok = True
    for v in ("TRAIN", "TEST", "TODO"):
        d_ = R[R["ventana"] == v]
        ac, as_ = [d_[(d_["conjunto"] == n) & (d_["tipo"] == "ALTA")].iloc[0] for n in ("con", "sin")]
        rc = d_[(d_["conjunto"] == "con") & (d_["tipo"] == "RAND")].set_index("semilla")
        rs = d_[(d_["conjunto"] == "sin") & (d_["tipo"] == "RAND")].set_index("semilla")
        dk = rc["Calmar"] - rs["Calmar"]
        filas.append({"ventana": v,
                      "ALTA_CON_CAGR": round(ac["CAGR"], 1), "ALTA_SIN_CAGR": round(as_["CAGR"], 1),
                      "ALTA_CON_DD": round(ac["DD"], 1), "ALTA_SIN_DD": round(as_["DD"], 1),
                      "ALTA_CON_Calmar": round(ac["Calmar"], 2), "ALTA_SIN_Calmar": round(as_["Calmar"], 2),
                      "azar_CON_CAGR_med": round(rc["CAGR"].median(), 1), "azar_SIN_CAGR_med": round(rs["CAGR"].median(), 1),
                      "dCalmar_med(CON-SIN)": round(dk.mean(), 3), "CON_mejor_%": round((dk > 0).mean() * 100),
                      "trades_CON": int(ac["trades"]), "trades_SIN": int(as_["trades"])})
        if v in ("TRAIN", "TEST"):
            ok &= (dk > 0).mean() >= 0.75
    print(pd.DataFrame(filas).T.to_string(header=False))
    print("\n  CON_mejor_% = en que % de los ordenes aleatorios la cartera CON skip tiene mejor Calmar que SIN skip.")
    print("\n" + "=" * 100)
    print("VEREDICTO de la regla de skip: " + ("SIRVE en cartera (CON skip mejora el Calmar en >= 75% de los ordenes en TRAIN y TEST)."
                                                if ok else "NO se demuestra que ayude en cartera (no mejora el Calmar en >= 75% de los ordenes en TRAIN y TEST)."))
    print("Combina este veredicto con el de la seccion 2: la regla solo tiene sustento si ambos coinciden.")
    print("Recordatorio: sesgo de supervivencia (watchlist = ganadoras de hoy); misma cartera 36,000, riesgo 0.5%, 30 posiciones.")


if __name__ == "__main__":
    main()
