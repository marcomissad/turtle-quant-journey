#!/usr/bin/env python3
"""
CONJUNTO DE PLAZOS (ENSEMBLE) DE RUPTURAS DONCHIAN: ¿combinar 20/55/100/200 baja el drawdown del Turtle?
=======================================================================================================

Idea (Zarattini, Pagani y Barbon, "Catching Crypto Trends", 2025: un conjunto de modelos Donchian con plazos distintos reduce la
sensibilidad a un solo parametro; Lempériere et al. 2014: las tendencias largas no se han deteriorado y las cortas si).

SISTEMAS (cada uno es un sistema Donchian de tendencia, long-only, con el mismo diseño del Turtle sin la toma parcial):
  H20  : entra al cierre si cierre > maximo de 20 ruedas previas; sale al cierre < minimo de 10 ruedas previas
  H55  : 55 / 20          H100 : 100 / 40          H200 : 200 / 80
  Todos: stop inicial 2N (ATR20 de Wilder) desde la entrada, gap respetado, max 252 ruedas, costo 0.10% ida y vuelta,
         una posicion por ticker (por plazo).
CONJUNTOS (la mitad de capital por plazo, rebalanceo diario = promedio de los retornos diarios de las carteras de cada plazo,
           cada una simulada con el simulador de siempre: $36,000, 0.5% de riesgo, 30 posiciones, 0.10%):
  B4      = promedio de H20, H55, H100, H200        (el conjunto)
  B_LARGO = promedio de H55, H100, H200
  B_TURTLE= promedio de H20, H55                    (los dos plazos del Turtle)
  Nota: con pesos lineales, el conjunto de señales binarias equivale al promedio de las carteras de cada plazo; el beneficio, si
  existe, viene de la diversificacion entre plazos (se muestra la correlacion diaria entre plazos).

CRITERIOS (fijados ANTES de correr; ordenes de prioridad ALEATORIOS pareados, la misma semilla para todos los sistemas):
  Cb1 = Calmar de B4 mayor que el de H20 Y el de H55 en >= 75% de los ordenes, en TRAIN y en TEST (corte del Turtle).
  Cb3 = max DD mediano de B4 no peor que el menos profundo de H20 y H55 (es decir, B4 con menos DD que ambos), en TRAIN y TEST.
  Cb4 = Calmar de B4 mayor que el del Turtle (con toma parcial, ordenes aleatorios) en >= 75% de los ordenes, en TRAIN y TEST.
  VEREDICTO: MEJORA DE ROBUSTEZ = Cb1 y Cb3 | REEMPLAZA AL TURTLE = Cb1 y Cb3 y Cb4 | NO en otro caso.
  Informativo: B_LARGO y B_TURTLE con los mismos criterios, correlaciones diarias, y el nivel trade de cada plazo contra monos
  (780 acciones, 2000-2007 / 2008-2015 / 2016-2026; y watchlist TRAIN/TEST).

Uso:
    python ensamble_plazos_test.py                                    (~20-40 min)
    python ensamble_plazos_test.py --sin-780                          (solo watchlist y cartera, mas rapido)
    python ensamble_plazos_test.py --max-tickers 40 --workers 1 --n-perm 50 --n-random 2   (prueba)
Requiere: turtle_features_ohlcv.pkl, etiquetado_turtle.csv, portafolio_turtle_precios.pkl, oos_acciones_ohlcv.pkl (para 780),
          familias_sistemas_test.py, rule_mining_simulacion.py, rsi2_tendencia_test.py, portafolio_turtle.py
Guarda: ensamble_trades_<universo>_<plazo>.csv
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import familias_sistemas_test as fs
import portafolio_turtle as pt
import rsi2_tendencia_test as rt
import rule_mining_simulacion as rs

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent
HS = {"H20": (20, 10), "H55": (55, 20), "H100": (100, 40), "H200": (200, 80)}
CONJUNTOS = {"B4": ["H20", "H55", "H100", "H200"], "B_LARGO": ["H55", "H100", "H200"], "B_TURTLE": ["H20", "H55"]}
COLS = ["ticker", "fecha_entrada", "fecha_salida", "precio_entrada", "precio_salida", "riesgo_inicial", "R_bruto", "r_combinado",
        "dias", "stop", "rsi2"]


def procesar(args_):
    t, h, fecha_min = args_
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    p = rt.preparar(h)
    if p is None or len(h) < 330:
        return t, None
    c, hi, atr, idx = p["c"], p["hi"], p["atr"], p["idx"]
    fin = np.isfinite
    iv = idx.values
    recientes = iv >= np.datetime64(pd.Timestamp(fecha_min))
    with np.errstate(invalid="ignore"):
        tend = fin(p["sma200"]) & (c > p["sma200"])
        sen, pool = {}, {}
        for nombre, (L, Xn) in HS.items():
            mx = fs.max_prev(hi, L)
            sig = fin(mx) & (c > mx)
            rr = fs.resultados_tend(p, Xn)
            sidx = rt.extraer_señales(p, rr, sig & recientes, 0)
            filas = []
            for i in sidx:
                k = int(rr["k"][i])
                filas.append((t, idx[i], idx[i + k], rr["ent"][i], rr["sal"][i], rr["riesgo"][i], rr["R"][i], rr["Rn"][i], k,
                              bool(rr["stop"][i]), p["rsi"][i]))
            sen[nombre] = pd.DataFrame(filas, columns=COLS)
            pm = rr["valido"] & fin(atr) & recientes
            pool[nombre] = {"fechas": iv[pm], "Rn": rr["Rn"][pm], "ctx": {nombre: tend[pm]}}
    return t, {"sen": sen, "pool": pool}


def correr(nombre, ohlcv, fecha_min, workers):
    tareas = [(t, h, fecha_min) for t, h in ohlcv.items()]
    t0 = time.time()
    out = None
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                out = list(ex.map(procesar, tareas, chunksize=4))
        except Exception as e:
            print(f"  AVISO: fallo el calculo en paralelo ({type(e).__name__}); se reintenta en un solo proceso...")
    if out is None:
        out = [procesar(x) for x in tareas]
    banco = {t: r for t, r in out if r is not None}
    sen = {}
    for n in HS:
        dfs = [r["sen"][n] for r in banco.values() if len(r["sen"][n])]
        sen[n] = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=COLS)
    bancos = {n: {t: {"pool": r["pool"][n]} for t, r in banco.items()} for n in HS}
    print(f"{nombre}: {len(banco)} tickers | señales " + ", ".join(f"{n} {len(s):,}" for n, s in sen.items()) + f" | {time.time() - t0:.0f}s")
    return bancos, sen


def cartera(args, tickers, sens, corte):
    print("\n" + "=" * 100)
    print("3. CARTERA (watchlist): plazos solos, conjuntos y Turtle (ordenes aleatorios pareados)")
    print("=" * 100)
    trT = pt.cargar_trades(args.etiquetado, tickers)
    inicio = trT["fecha_entrada"].min()
    precios = pt.cargar_precios(tickers, (inicio - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    spy = precios["SPY"]
    cal = spy.index[spy.index >= inicio]
    P = pd.DataFrame({t: s for t, s in precios.items() if t in set(tickers)}).reindex(cal).ffill()
    sc = set(cal)
    trT = trT[trT["fecha_entrada"].isin(sc) & (trT["fecha_salida"].isna() | trT["fecha_salida"].isin(sc))].reset_index(drop=True)
    sets = {"T": trT}
    for n, s in sens.items():
        m = s[s["ticker"].isin(P.columns) & s["fecha_entrada"].isin(sc) & s["fecha_salida"].isin(sc)].copy().reset_index(drop=True)
        m["sistema"] = n
        m["fecha_parcial"] = pd.NaT
        m["precio_parcial"] = np.nan
        m["riesgo_pct_precio"] = m["riesgo_inicial"] / m["precio_entrada"]
        sets[n] = m
    tareas = [(n, s) for n in sets for s in range(args.n_random)]
    print(f"Simulaciones: {len(tareas)} (Turtle {len(trT):,} trades; " + ", ".join(f"{n} {len(sets[n]):,}" for n in HS) + f"), {args.workers} procesos...")
    t0 = time.time()
    out = None
    if args.workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=rs.init_worker, initargs=(sets, P, cal, args)) as ex:
                out = list(ex.map(rs.job, tareas, chunksize=2))
        except Exception as e:
            print(f"  AVISO: fallo en paralelo ({type(e).__name__}); se reintenta en un solo proceso...")
    if out is None:
        rs.init_worker(sets, P, cal, args)
        out = [rs.job(x) for x in tareas]
    print(f"  listo ({time.time() - t0:.0f}s)")
    S = range(args.n_random)
    R = {(n, s): eq.pct_change().fillna(0.0) for n, s, eq, inv in out}
    for s in S:
        for b, comp in CONJUNTOS.items():
            R[(b, s)] = sum(R[(h, s)] for h in comp) / len(comp)
    inv = {n: np.mean([i for nn, s, eq, i in out if nn == n]) for n in sets}
    ventanas = {"TRAIN": cal < corte, "TEST": cal >= corte, "TODO": np.ones(len(cal), bool)}
    nombres = ["T"] + list(HS) + list(CONJUNTOS)
    res = {b: {"Cb1": True, "Cb3": True, "Cb4": True} for b in CONJUNTOS}
    med = lambda lst, k: round(float(np.median([x[k] for x in lst])), 2)
    for v, mask in ventanas.items():
        idx = cal[mask]
        M = {n: {s: rs.met_ret(R[(n, s)][idx]) for s in S} for n in nombres}
        filas = {}
        for n in nombres:
            fila = {"CAGR": med(M[n].values(), 0), "maxDD": med(M[n].values(), 1), "Calmar": med(M[n].values(), 2)}
            for ref in ("H20", "H55", "T"):
                fila[f"Calmar > {ref} %"] = "-" if n == ref else round(np.mean([M[n][s][2] > M[ref][s][2] for s in S]) * 100)
            filas["Turtle (con parcial)" if n == "T" else n] = fila
        print(f"\n--- {v} ---")
        print(pd.DataFrame(filas).T.to_string())
        if v in ("TRAIN", "TEST"):
            for b in CONJUNTOS:
                p20 = np.mean([M[b][s][2] > M["H20"][s][2] for s in S]) * 100
                p55 = np.mean([M[b][s][2] > M["H55"][s][2] for s in S]) * 100
                pT = np.mean([M[b][s][2] > M["T"][s][2] for s in S]) * 100
                dd_b = np.median([M[b][s][1] for s in S])
                dd_ref = max(np.median([M["H20"][s][1] for s in S]), np.median([M["H55"][s][1] for s in S]))
                res[b]["Cb1"] &= bool(p20 >= 75 and p55 >= 75)
                res[b]["Cb3"] &= bool(dd_b >= dd_ref)
                res[b]["Cb4"] &= bool(pT >= 75)
    print("\nCapital invertido promedio (%): " + ", ".join(f"{n} {inv[n]:.1f}" for n in sets))
    r0 = pd.DataFrame({n: R[(n, 0)] for n in ["T"] + list(HS)})
    print("\nCorrelacion diaria entre plazos y con el Turtle (orden 0):")
    print(r0.corr().round(2).to_string())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ohlcv-acciones", default=str(CARPETA / "oos_acciones_ohlcv.pkl"))
    ap.add_argument("--ohlcv", default=str(CARPETA / "turtle_features_ohlcv.pkl"))
    ap.add_argument("--etiquetado", default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--capital", type=float, default=36000.0)
    ap.add_argument("--riesgo", type=float, default=0.5)
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--costo", type=float, default=0.10)
    ap.add_argument("--n-perm", type=int, default=300)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(min((os.cpu_count() or 2) - 1, 4), 1))
    ap.add_argument("--max-tickers", type=int, default=None)
    ap.add_argument("--sin-780", action="store_true")
    ap.add_argument("--sin-cartera", action="store_true")
    args = ap.parse_args()

    et = pd.read_csv(args.etiquetado, parse_dates=["fecha_entrada"])
    corte = et.loc[et["periodo"] == "TEST", "fecha_entrada"].min()
    fecha_min_w = et["fecha_entrada"].min()

    if not args.sin_780 and Path(args.ohlcv_acciones).exists():
        print("=" * 100)
        print("1. NIVEL TRADE, 780 ACCIONES FUERA DE LA WATCHLIST (informativo: cada plazo contra monos)")
        print("=" * 100)
        oh = pickle.load(open(args.ohlcv_acciones, "rb"))
        if args.max_tickers:
            oh = dict(list(oh.items())[:args.max_tickers])
        bancos, sen = correr("acciones", oh, pd.Timestamp("2000-01-01"), args.workers)
        del oh
        for n in HS:
            d, _ = rs.tabla("acciones", n, sen[n], bancos[n], fs.CORTES, fs.NOMBRES, list(fs.NOMBRES), args.n_perm)
            d.to_csv(CARPETA / f"ensamble_trades_acciones_{n}.csv", index=False)
        del bancos, sen

    print("\n" + "=" * 100)
    print("2. NIVEL TRADE, WATCHLIST (TRAIN/TEST al corte del Turtle)")
    print("=" * 100)
    oh = pickle.load(open(args.ohlcv, "rb"))
    oh = {t: h for t, h in oh.items() if t in set(et["ticker"])}
    if args.max_tickers:
        oh = dict(list(oh.items())[:args.max_tickers])
    bancos, sen = correr("watchlist", oh, fecha_min_w, args.workers)
    tickers = list(oh.keys())
    sens = {}
    for n in HS:
        d, _ = rs.tabla("watchlist", n, sen[n], bancos[n], [np.datetime64(corte)], np.array(["TRAIN", "TEST"]), ["TRAIN", "TEST"], args.n_perm)
        d.to_csv(CARPETA / f"ensamble_trades_watchlist_{n}.csv", index=False)
        sens[n] = d
    del bancos

    if args.sin_cartera:
        return
    res = cartera(args, tickers, sens, corte)
    print("\n" + "=" * 100)
    print("VEREDICTO del conjunto de plazos")
    print("=" * 100)
    sf = lambda x: "SI" if x else "NO"
    for b in CONJUNTOS:
        r = res[b]
        if r["Cb1"] and r["Cb3"] and r["Cb4"]:
            v = "REEMPLAZA AL TURTLE: mejor Calmar que H20, H55 y el Turtle, con menos DD"
        elif r["Cb1"] and r["Cb3"]:
            v = "MEJORA DE ROBUSTEZ: mejor que sus plazos solos, pero no se demuestra mejor que el Turtle"
        else:
            v = "NO se demuestra"
        print(f"  {b:9s} Cb1 (Calmar > H20 y H55 en >=75% de ordenes, TRAIN y TEST): {sf(r['Cb1'])} | Cb3 (DD menor que ambos): {sf(r['Cb3'])} | "
              f"Cb4 (Calmar > Turtle): {sf(r['Cb4'])}\n      -> {v}")
    print("Recordatorio: el conjunto es el promedio de las carteras de cada plazo (capital repartido en partes iguales); las salidas son "
          "cierre bajo el minimo de N ruedas (aproximacion al toque intradia) y sin la toma parcial a 3R, asi que H20/H55 no replican el "
          "Turtle exacto, que se incluye aparte; universo de sobrevivientes; 4 plazos fijos y no optimizados.")


if __name__ == "__main__":
    main()
