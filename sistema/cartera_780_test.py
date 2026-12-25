#!/usr/bin/env python3
"""
PRUEBA B: CARTERA EN LAS 780 ACCIONES. ¿Algo reemplaza o complementa al Turtle? (con un control mas exigente que la dilucion)
==========================================================================================================================

Pregunta: los candidatos que se vieron bien en la watchlist (E0, M1, M3, C_D20, los plazos Donchian y su conjunto B4), ¿superan al
Turtle EXACTO (S1/S2, regla de skip, toma parcial 50% a 3R, canal de salida 10/20) en un universo que no se uso para elegirlos:
780 acciones fuera de la watchlist, 2000-2026, con capital, cupo y costos reales, en TRES periodos (2000-2007, 2008-2015, 2016-2026)?

SISTEMAS (cada uno simulado con el simulador de siempre: $36,000, 0.5% de riesgo, 30 posiciones, 0.10% ida y vuelta, ordenes de
prioridad ALEATORIOS pareados: la misma semilla para todos los sistemas):
  T      Turtle exacto (backtest_turtle_hibrido.py + turtle_gestion_salida.py, con toma parcial).
  TSP    Turtle SIN la toma parcial a 3R (mismas entradas S1/S2, skip, stop 2N, canal de salida; la parcial desactivada).
         Aisla el efecto de la parcial. Su skip y sus salidas se recalculan sin parcial, asi que es un sistema coherente.
  C_D20, E0 (max 120), M1 (alineacion de medias), M3 (cruce SMA20/50 con cierre sobre SMA200): salida = stop 2N, cierre < minimo de
         10 ruedas previas, max 252 ruedas, sin parcial (como en familias_sistemas_test.py).
  H20, H55, H100, H200: plazos Donchian (entrada/salida 20/10, 55/20, 100/40, 200/80). B4 = promedio de los cuatro.
  MIX_X  = 50% Turtle + 50% X (retornos diarios promedio), para X en C_D20, E0, M1, M3, B4: prueba si X COMPLEMENTA al Turtle.
Las entradas de todos los sistemas empiezan en la rueda 260 de cada ticker (misma calidad de datos para todos).

CONTROL EXIGENTE (frontera del Turtle): el Turtle se corre tambien con distinto riesgo por operacion (0.15% a 2%). Para cada
candidato se toma SU max drawdown y se busca el CAGR que el Turtle habria dado con ese mismo drawdown (interpolando entre los
niveles de riesgo). Asi un candidato no gana solo por ser mas conservador: tiene que dar mas retorno por el mismo drawdown.
Si el drawdown del candidato es mas profundo que el del Turtle de mayor riesgo, ese orden NO cuenta como ganado.

CRITERIOS (fijados ANTES de correr; ordenes aleatorios pareados, en cada uno de los 3 periodos):
  D1 = Calmar del candidato > Calmar del Turtle (T) en >= 75% de los ordenes.
  D2 = CAGR del candidato > CAGR del Turtle con el MISMO max drawdown (frontera) en >= 75% de los ordenes.
  Un periodo "pasa" si cumple D1 y D2. VEREDICTO por candidato:
      3 de 3 periodos  -> SUPERA AL TURTLE (sistemas solos) / COMPLEMENTA AL TURTLE (MIX)
      2 de 3 periodos  -> INDICIO (no alcanza; hay que replicar en otro universo)
      0 o 1            -> NO se demuestra
  TSP se lee al reves: si pasa 3 de 3, la toma parcial perjudica; si no, no se puede decir que estorbe.
  Informativo: TEST (desde el corte del Turtle, 2022-05-18), TODO, % invertido, correlacion diaria con el Turtle.

Uso:
    python cartera_780_test.py                                       (30-60 min)
    python cartera_780_test.py --n-random 20
    python cartera_780_test.py --max-tickers 40 --workers 1 --n-random 2 --riesgos 0.25,1.0     (prueba)
Requiere: oos_acciones_ohlcv.pkl, etiquetado_turtle.csv (solo para el corte), backtest_turtle_hibrido.py, turtle_gestion_salida.py,
          familias_sistemas_test.py, ensamble_plazos_test.py, portafolio_turtle.py, rule_mining_simulacion.py, rsi2_tendencia_test.py
Guarda: cartera780_resumen.csv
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

import backtest_turtle_hibrido as bt
import ensamble_plazos_test as ep
import familias_sistemas_test as fs
import portafolio_turtle as pt
import rule_mining_simulacion as rs
import turtle_gestion_salida as tg

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent
TARGET_ORIG = tg.TARGET_PARCIAL_MULT_RIESGO   # 3.0 (se lee antes de cualquier modificacion)
WARMUP = 260
FAMILIAS = ["C_D20", "E0_MAX120", "M1_ALINEACION", "M3_CRUCE20_50"]
ALIAS = {"C_D20": "C_D20", "E0_MAX120": "E0", "M1_ALINEACION": "M1", "M3_CRUCE20_50": "M3"}
HORIZONTES = list(ep.HS)
MIX_DE = ["C_D20", "E0", "M1", "M3", "B4"]
PERIODOS = {"P1 2000-2007": (None, "2008-01-01"), "P2 2008-2015": ("2008-01-01", "2016-01-01"), "P3 2016-2026": ("2016-01-01", None)}
COLS_SET = ["ticker", "sistema", "fecha_entrada", "fecha_parcial", "precio_parcial", "fecha_salida", "precio_entrada",
            "precio_salida", "riesgo_inicial", "riesgo_pct_precio", "r_combinado"]


def limpiar(h):
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    idx = pd.to_datetime(h.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    h = h.copy()
    h.index = idx.normalize()
    return h


# ----------------------------------------------------------------------------------------------- Turtle exacto
def turtle_job(x):
    t, h, sin_parcial = x
    tg.TARGET_PARCIAL_MULT_RIESGO = 1e9 if sin_parcial else TARGET_ORIG
    bt.APLICAR_REGLA_SKIP_S1 = True
    filas = []
    for sis in bt.SISTEMAS_ENTRADA:
        for r in bt.backtest_ticker_sistema(t, h, sis):
            if r["direccion"] != "ALCISTA":
                continue
            filas.append({"ticker": t, "sistema": sis, "fecha_entrada": r["fecha_entrada"], "precio_entrada": r["precio_entrada"],
                          "riesgo_inicial": r["riesgo_inicial"], "fecha_parcial": r["fecha_parcial"], "fecha_salida": r["fecha_salida"],
                          "precio_salida": r["precio_salida"], "r_combinado": r["r_combinado"]})
    return t, filas


def turtle_trades(ohlcv, sin_parcial, workers, rehacer=False, etiqueta=""):
    # el calculo exacto del Turtle es lento (~25 ms por trade): se guarda y se reutiliza si el universo es el mismo
    cache = CARPETA / f"cartera780_trades_{etiqueta}{'TSP' if sin_parcial else 'T'}_{len(ohlcv)}.csv"
    if cache.exists() and not rehacer:
        d = pd.read_csv(cache)
        print(f"Turtle {'SIN parcial' if sin_parcial else 'exacto'}: {len(d):,} trades (leidos de {cache.name}; --rehacer para recalcular)")
        return d
    tareas = [(t, h, sin_parcial) for t, h in ohlcv.items()]
    t0 = time.time()
    out = None
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                out = list(ex.map(turtle_job, tareas, chunksize=4))
        except Exception as e:
            print(f"  AVISO: fallo el calculo en paralelo ({type(e).__name__}); se reintenta en un solo proceso...")
    if out is None:
        out = [turtle_job(x) for x in tareas]
    filas = [f for _, fl in out for f in fl]
    d = pd.DataFrame(filas)
    print(f"Turtle {'SIN parcial' if sin_parcial else 'exacto'}: {len(d):,} trades | {time.time() - t0:.0f}s")
    d.to_csv(cache, index=False)
    return d


# ----------------------------------------------------------------------------------------------- armado de carteras
def armar(df, nombre, cal_set, first_ok):
    d = df.copy()
    if "fecha_parcial" not in d:
        d["fecha_parcial"] = pd.NaT
    for c in ("fecha_entrada", "fecha_parcial", "fecha_salida"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d["sistema"] = nombre
    d = d.dropna(subset=["fecha_entrada", "precio_entrada", "riesgo_inicial"])
    d = d[d["riesgo_inicial"] > 0]
    d = d[d["fecha_entrada"] >= d["ticker"].map(first_ok)]
    d = d[d["fecha_entrada"].isin(cal_set) & (d["fecha_salida"].isna() | d["fecha_salida"].isin(cal_set))]
    d["precio_parcial"] = np.where(d["fecha_parcial"].notna(), d["precio_entrada"] + TARGET_ORIG * d["riesgo_inicial"], np.nan)
    d["riesgo_pct_precio"] = d["riesgo_inicial"] / d["precio_entrada"]
    if "r_combinado" not in d:
        d["r_combinado"] = np.nan
    return d[COLS_SET].sort_values("fecha_entrada").reset_index(drop=True)


G = {}


def init_b(sets, P, cal, capital, max_pos, costo):
    G.update(sets=sets, P=P, cal=cal, capital=capital, max_pos=max_pos, costo=costo)


def job_b(x):
    nombre, semilla, riesgo = x
    t = G["sets"][nombre]
    u = np.random.default_rng(semilla).random(len(t))
    pr = {i: u[i] for i in range(len(t))}
    eq, cerr, info = pt.simular(t, G["P"], G["cal"], G["capital"], riesgo, G["max_pos"], G["costo"], prioridad=pr)
    return nombre, semilla, riesgo, eq, info["invertido_prom"]


def frontera(pts, dd_cand):
    """CAGR del Turtle con el mismo max drawdown (interpolacion). pts = [(dd %, cagr %)]. None si el candidato es mas profundo que todos."""
    pts = [(-dd, c) for dd, c in pts if np.isfinite(dd) and np.isfinite(c)]
    if len(pts) < 2:
        return None
    pts.sort()
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    x = -dd_cand
    if not np.isfinite(x) or x > xs[-1]:
        return None
    return float(np.interp(x, xs, ys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ohlcv-acciones", default=str(CARPETA / "oos_acciones_ohlcv.pkl"))
    ap.add_argument("--etiquetado", default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--corte", default=None, help="fecha de corte TRAIN/TEST del Turtle (default: la de etiquetado_turtle.csv, o 2022-05-18)")
    ap.add_argument("--capital", type=float, default=36000.0)
    ap.add_argument("--riesgo", type=float, default=0.5)
    ap.add_argument("--riesgos", default="0.15,0.25,0.35,0.75,1.0,1.5,2.0", help="otros niveles de riesgo del Turtle para la frontera")
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--costo", type=float, default=0.10)
    ap.add_argument("--n-random", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(min((os.cpu_count() or 2) - 1, 4), 1))
    ap.add_argument("--max-tickers", type=int, default=None)
    ap.add_argument("--rehacer", action="store_true", help="recalcula los trades del Turtle aunque exista el archivo guardado")
    args = ap.parse_args()

    corte = args.corte
    if corte is None:
        try:
            et = pd.read_csv(args.etiquetado, parse_dates=["fecha_entrada"])
            corte = et.loc[et["periodo"] == "TEST", "fecha_entrada"].min()
        except Exception:
            corte = "2022-05-18"
    corte = pd.Timestamp(corte)

    oh = pickle.load(open(args.ohlcv_acciones, "rb"))
    if args.max_tickers:
        oh = dict(list(oh.items())[:args.max_tickers])
    oh = {t: limpiar(h) for t, h in oh.items()}
    oh = {t: h for t, h in oh.items() if len(h) >= 330}
    first_ok = {t: h.index[WARMUP] for t, h in oh.items()}
    print(f"{len(oh)} acciones | corte TRAIN/TEST {corte.date()}")

    print("\n" + "=" * 100)
    print("1. TRADES DE CADA SISTEMA")
    print("=" * 100)
    crudos = {"T": turtle_trades(oh, False, args.workers, args.rehacer), "TSP": turtle_trades(oh, True, args.workers, args.rehacer)}
    thr = pd.DataFrame({"m121": np.nan, "r126": np.nan}, index=[pd.Timestamp("2000-01-01")])
    bancos, sen = fs.correr("familias", oh, pd.Timestamp("2000-01-01"), args.workers, thr, FAMILIAS)
    del bancos
    for n in FAMILIAS:
        crudos[ALIAS[n]] = sen[n]
    bancos, sen = ep.correr("plazos", oh, pd.Timestamp("2000-01-01"), args.workers)
    del bancos
    for n in HORIZONTES:
        crudos[n] = sen[n]

    cal_full = pd.DatetimeIndex(sorted(set().union(*[set(h.index) for h in oh.values()])))
    P_full = pd.DataFrame({t: h["Close"].astype(float) for t, h in oh.items()}).reindex(cal_full).ffill()
    sc = set(cal_full)
    sets = {n: armar(d, n, sc, first_ok) for n, d in crudos.items()}
    inicio = min(s["fecha_entrada"].min() for s in sets.values() if len(s))
    cal = cal_full[cal_full >= inicio]
    P = P_full.reindex(cal)
    print("Trades usados: " + ", ".join(f"{n} {len(s):,}" for n, s in sets.items()) + f" | calendario {cal[0].date()} -> {cal[-1].date()}")

    print("\n" + "=" * 100)
    print("2. SIMULACIONES DE CARTERA (ordenes aleatorios pareados)")
    print("=" * 100)
    niveles_T = sorted({args.riesgo} | {float(x) for x in args.riesgos.split(",") if x.strip()})
    S = range(args.n_random)
    tareas = [(n, s, args.riesgo) for n in sets for s in S]
    tareas += [("T", s, r) for r in niveles_T if r != args.riesgo for s in S]
    print(f"Simulaciones: {len(tareas)} ({len(sets)} sistemas x {args.n_random} ordenes + Turtle con riesgo {niveles_T}), {args.workers} procesos...")
    t0 = time.time()
    out = None
    if args.workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_b,
                                     initargs=(sets, P, cal, args.capital, args.max_pos, args.costo)) as ex:
                out = list(ex.map(job_b, tareas, chunksize=2))
        except Exception as e:
            print(f"  AVISO: fallo en paralelo ({type(e).__name__}); se reintenta en un solo proceso...")
    if out is None:
        init_b(sets, P, cal, args.capital, args.max_pos, args.costo)
        out = [job_b(x) for x in tareas]
    print(f"  listo ({time.time() - t0:.0f}s)")

    R = {(n, r, s): eq.pct_change().fillna(0.0) for n, s, r, eq, inv in out}
    inv = {n: float(np.mean([i for nn, s, r, eq, i in out if nn == n and r == args.riesgo])) for n in sets}
    rb = args.riesgo
    base = {n: {s: R[(n, rb, s)] for s in S} for n in sets}
    base["B4"] = {s: sum(base[h][s] for h in HORIZONTES) / len(HORIZONTES) for s in S}
    for x in MIX_DE:
        base[f"MIX_{x}"] = {s: 0.5 * base["T"][s] + 0.5 * base[x][s] for s in S}
    nombres = ["T", "TSP"] + [ALIAS[n] for n in FAMILIAS] + HORIZONTES + ["B4"] + [f"MIX_{x}" for x in MIX_DE]
    nombres = list(dict.fromkeys(nombres))

    ventanas = {}
    for nom, (a, b) in PERIODOS.items():
        m = np.ones(len(cal), bool)
        if a:
            m &= cal >= pd.Timestamp(a)
        if b:
            m &= cal < pd.Timestamp(b)
        ventanas[nom] = m
    ventanas["TEST (desde el corte)"] = cal >= corte
    ventanas["TODO"] = np.ones(len(cal), bool)

    med = lambda lst, k: round(float(np.nanmedian([x[k] for x in lst])), 2)
    pasa = {n: {} for n in nombres}
    filas_csv = []
    print("\n" + "=" * 100)
    print("3. RESULTADOS (medianas sobre los ordenes; Turtle = exacto con toma parcial, riesgo 0.5%)")
    print("=" * 100)
    for v, mask in ventanas.items():
        idx = cal[mask]
        if len(idx) < 60:
            continue
        M = {n: {s: rs.met_ret(base[n][s][idx]) for s in S} for n in nombres}
        MT = {r: {s: rs.met_ret(R[("T", r, s)][idx]) for s in S} for r in niveles_T}
        filas = {}
        for n in nombres:
            if n == "T":
                filas[n] = {"CAGR": med(M[n].values(), 0), "maxDD": med(M[n].values(), 1), "Calmar": med(M[n].values(), 2),
                            "D1 Calmar>T %": "-", "D2 CAGR>frontera T %": "-"}
                continue
            d1 = round(np.mean([M[n][s][2] > M["T"][s][2] for s in S]) * 100)
            gan = []
            for s in S:
                f = frontera([(MT[r][s][1], MT[r][s][0]) for r in niveles_T], M[n][s][1])
                gan.append(f is not None and np.isfinite(M[n][s][0]) and M[n][s][0] > f)
            d2 = round(np.mean(gan) * 100)
            filas[n] = {"CAGR": med(M[n].values(), 0), "maxDD": med(M[n].values(), 1), "Calmar": med(M[n].values(), 2),
                        "D1 Calmar>T %": d1, "D2 CAGR>frontera T %": d2}
            pasa[n][v] = bool(d1 >= 75 and d2 >= 75)
        tabla = pd.DataFrame(filas).T
        print(f"\n--- {v} ({idx[0].date()} -> {idx[-1].date()}) ---")
        print(tabla.to_string())
        for n, r in filas.items():
            filas_csv.append({"ventana": v, "sistema": n, **r})
        if v == "TODO":
            ref = ("Turtle con riesgo " + ", ".join(f"{r:g}%: CAGR {med(MT[r].values(), 0)} / DD {med(MT[r].values(), 1)}" for r in niveles_T))
            print("\nFrontera del Turtle (TODO): " + ref)

    print("\nCapital invertido promedio (%): " + ", ".join(f"{n} {inv[n]:.1f}" for n in sets))
    r0 = pd.DataFrame({n: base[n][0] for n in nombres if not n.startswith("MIX_")})
    print("\nCorrelacion diaria con el Turtle (orden 0, TODO): " + ", ".join(f"{n} {r0[n].corr(r0['T']):+.2f}" for n in r0 if n != "T"))

    print("\n" + "=" * 100)
    print("VEREDICTO (D1 y D2 >= 75% en cada periodo; un periodo pasa si cumple ambos)")
    print("=" * 100)
    per = list(PERIODOS)
    for n in nombres:
        if n == "T":
            continue
        k = sum(bool(pasa[n].get(p, False)) for p in per)
        mezcla = n.startswith("MIX_")
        if k == 3:
            v = "COMPLEMENTA AL TURTLE" if mezcla else ("LA TOMA PARCIAL PERJUDICA" if n == "TSP" else "SUPERA AL TURTLE")
        elif k == 2:
            v = "INDICIO (2 de 3 periodos): replicar en otro universo antes de concluir"
        else:
            v = "NO se demuestra"
        det = " | ".join(f"{p[:2]} {'SI' if pasa[n].get(p, False) else 'NO'}" for p in per)
        print(f"  {n:10s} {k}/3 periodos ({det}) -> {v}")
    print("\nRecordatorio: universo de sobrevivientes (acciones que existen hoy); las salidas de los sistemas distintos del Turtle son al "
          "cierre bajo el minimo de N ruedas (aproximacion) y sin parcial; la frontera supone que el Turtle escala con el riesgo por "
          "operacion (tope 25% por posicion y 30 posiciones); un orden con drawdown mas profundo que el Turtle de 2% cuenta como NO ganado.")
    pd.DataFrame(filas_csv).to_csv(CARPETA / "cartera780_resumen.csv", index=False)
    print("Guardado: cartera780_resumen.csv")


if __name__ == "__main__":
    main()
