#!/usr/bin/env python3
"""
FAMILIAS DE SISTEMAS PROPIOS: estructura, relaciones entre medias, momentum y reversion (caida fuerte)
======================================================================================================

Cada familia se prueba como SISTEMA DE ENTRADA PROPIO (no como selector del Turtle: eso ya se probo con 7+ features y nada paso),
con la misma vara de siempre. Umbrales y parametros FIJADOS ANTES de correr (no se optimizan):

FAMILIAS TENDENCIALES (salida de tendencia: stop 2N desde la entrada, o cierre < minimo de las 10 ruedas previas, o 252 ruedas)
  Controles (breakout de Donchian, sin mas):  C_D20 = cierre > maximo de 20 ruedas previas ; C_D55 = idem 55
  ESTRUCTURA  E0_MAX120            : cierre > maximo (High) de las 120 ruedas previas (nuevo maximo de ~6 meses, cualquier edad)
              E1_RESIST120_EDAD40  : E0 y el maximo roto tiene >= 40 ruedas de edad (resistencia "madura", camino largo a maximos)
              E2_MAX252_EDAD60     : cierre > maximo de 252 ruedas previas (52 semanas) y el maximo tiene >= 60 ruedas de edad
  MEDIAS      M1_ALINEACION        : SMA20>SMA50>SMA100>SMA200 y cierre>SMA20, primer dia de la alineacion
              M2_CRUCE50_200       : SMA50 cruza por encima de SMA200 (cruce dorado)
              M3_CRUCE20_50        : SMA20 cruza por encima de SMA50 con cierre > SMA200
  MOMENTUM    K1_MOM12_1_TOP10     : primer dia en que el retorno 12-1 meses (cierre[-21]/cierre[-252]-1) entra al decil superior
                                     del universo ese dia (corte = percentil 90 de las 780 acciones) y cierre > SMA200
              K2_ROC126_TOP10      : idem con el retorno de 126 ruedas

FAMILIA DE REVERSION (salida de reversion de rsi2_tendencia_test.py: cierre > SMA5, 10 ruedas, stop 2N)
  Control: C_RSI2_SMA200 (RSI(2)<10 y cierre>SMA200)
  R1_CAIDA3_TEND   : caida de 3 ruedas >= 3 ATR (cierre[-3]-cierre)/ATR20 y cierre > SMA200
  R2_CAIDA3        : lo mismo sin filtro de tendencia
  R3_CAIDA10_TEND  : (maximo de cierres de 10 ruedas - cierre)/ATR20 >= 4 y cierre > SMA200

R = (salida - entrada) / (2N), N = ATR20 de Wilder; R NETO = R - costo (0.10% ida y vuelta) / (2N/precio). Entrada al CIERRE de la
señal; una posicion por ticker. Gap respetado en el stop. Si la serie termina antes, se cierra en la ultima rueda.

PRUEBAS (criterios fijados ANTES de correr):
  C1 = NIVEL TRADE, 780 acciones (fuera de la watchlist), periodos 2000-2007 / 2008-2015 / 2016-2026: R neto > 0 y percentil del PF
       contra monos (mismo ticker y periodo, dias del CONTEXTO cierre>SMA200, misma salida) >= 95 en LOS TRES, con n >= 200.
  C2 = WATCHLIST (TRAIN/TEST al corte del Turtle): R neto > 0 y percentil del PF >= 95 en TRAIN y TEST.
  C5 = CARTERA ($36,000, 0.5% de riesgo, 30 posiciones, 0.10%), ordenes de prioridad ALEATORIOS pareados: Calmar de la regla mayor
       que el del CONTROL de su familia (C_D20 o C_RSI2_SMA200) en >= 75% de los ordenes, en TRAIN y TEST.
  C4 = combinacion 70% Turtle + 30% regla: Calmar mayor que el de la DILUCION (70% Turtle + 30% efectivo) en >= 75% de los ordenes
       y max DD mediano no peor que el del Turtle solo, en TRAIN y TEST.
  VEREDICTO:  SISTEMA = C1 y C2 y C5 | COMPLEMENTO = C4 | NO en cualquier otro caso.
  Informativo: E1 y E2 contra E0 (¿suma la "edad" de la resistencia?), solape y correlacion diaria con el control y con el Turtle.

Uso:
    python familias_sistemas_test.py                               (estructura + reversion, ~30-60 min)
    python familias_sistemas_test.py --familias medias,momentum
    python familias_sistemas_test.py --familias estructura,medias,momentum,reversion
    python familias_sistemas_test.py --max-tickers 40 --workers 1 --n-perm 50 --n-random 2   (prueba)
Requiere: oos_acciones_ohlcv.pkl, turtle_features_ohlcv.pkl, etiquetado_turtle.csv, portafolio_turtle_precios.pkl,
          rsi2_tendencia_test.py, rule_mining_simulacion.py (usa sus tablas y su simulador), portafolio_turtle.py
Guarda: familias_trades_<universo>_<sistema>.csv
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
from numpy.lib.stride_tricks import sliding_window_view

import portafolio_turtle as pt
import rsi2_tendencia_test as rt
import rule_mining_simulacion as rs

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent

MAX_T = 252
SALIDA_MIN = 10
CORTES = [np.datetime64("2008-01-01"), np.datetime64("2016-01-01")]
NOMBRES = np.array(["2000-2007", "2008-2015", "2016-2026"])
N_MIN = 200

FAMILIAS = {
    "estructura": ["E0_MAX120", "E1_RESIST120_EDAD40", "E2_MAX252_EDAD60"],
    "medias": ["M1_ALINEACION", "M2_CRUCE50_200", "M3_CRUCE20_50"],
    "momentum": ["K1_MOM12_1_TOP10", "K2_ROC126_TOP10"],
    "reversion": ["R1_CAIDA3_TEND", "R2_CAIDA3", "R3_CAIDA10_TEND"],
}
CTRL_T = ["C_D20", "C_D55"]
CTRL_R = ["C_RSI2_SMA200"]
CONTROL = {"T": "C_D20", "R": "C_RSI2_SMA200"}


def grupo(n):
    return "R" if (n.startswith("R") or n in CTRL_R) else "T"


# ------------------------------------------------------------------ utilidades de features
def sma(a, n):
    return pd.Series(a).rolling(n).mean().values


def max_prev(a, n):
    return pd.Series(a).rolling(n).max().shift(1).values


def edad_max(hi, n):
    """Dias desde el maximo de las n ruedas previas (ventana [i-n, i-1]) hasta la rueda i."""
    m = len(hi)
    out = np.full(m, np.nan)
    if m <= n:
        return out
    w = sliding_window_view(hi, n)
    am = w.argmax(axis=1)
    out[n:] = (n - am)[: m - n]
    return out


def cruce(a, b):
    ap = np.r_[np.nan, a[:-1]]
    bp = np.r_[np.nan, b[:-1]]
    with np.errstate(invalid="ignore"):
        return np.isfinite(a) & np.isfinite(b) & (a > b) & (ap <= bp)


def evento(m):
    return m & ~np.r_[False, m[:-1]]


def resultados_tend(p, salida_n=SALIDA_MIN):
    """Para CADA dia i como dia de señal: entra al cierre, stop 2N, sale al cierre si cierre < minimo de las `salida_n` ruedas previas."""
    c, o, lo, atr = p["c"], p["o"], p["lo"], p["atr"]
    n = len(c)
    ent = c.copy()
    riesgo = rt.STOP_N * atr
    stop = ent - riesgo
    low10 = pd.Series(lo).rolling(salida_n).min().shift(1).values
    vivo = np.isfinite(ent) & np.isfinite(riesgo) & (riesgo > 0)
    salida = np.full(n, np.nan)
    k_sal = np.zeros(n, dtype=int)
    por_stop = np.zeros(n, dtype=bool)
    base = np.arange(n)
    for k in range(1, MAX_T + 1):
        if not vivo.any():
            break
        ok = (base + k) < n
        ik = np.minimum(base + k, n - 1)
        lo_k, o_k, c_k, l10_k = lo[ik], o[ik], c[ik], low10[ik]
        sh = vivo & ok & (lo_k <= stop)
        px = np.where(o_k < stop, o_k, stop)
        salida[sh] = px[sh]
        k_sal[sh] = k
        por_stop |= sh
        vivo &= ~sh
        with np.errstate(invalid="ignore"):
            fin = vivo & ok & ((c_k < l10_k) | (k == MAX_T) | (ik == n - 1))
        salida[fin] = c_k[fin]
        k_sal[fin] = k
        vivo &= ~fin
    valido = np.isfinite(salida)
    R = (salida - ent) / riesgo
    Rn = R - rt.COSTO * ent / riesgo
    return {"ent": ent, "sal": salida, "k": k_sal, "stop": por_stop, "R": R, "Rn": Rn, "riesgo": riesgo, "valido": valido}


# ------------------------------------------------------------------ fase 1: momentum del universo
def _limpiar(h):
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    idx = pd.to_datetime(h.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return h, idx.normalize()


def fase1(args_):
    t, h = args_
    h, idx = _limpiar(h)
    if len(h) < 330:
        return t, None
    c = pd.Series(h["Close"].astype(float).values, index=idx)
    return t, pd.DataFrame({"m121": c.shift(21) / c.shift(252) - 1, "r126": c / c.shift(126) - 1})


def umbrales(ohlcv, workers, min_n):
    out = None
    tareas = list(ohlcv.items())
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                out = list(ex.map(fase1, tareas, chunksize=8))
        except Exception as e:
            print(f"  AVISO: fallo el calculo en paralelo ({type(e).__name__}); se reintenta en un solo proceso...")
    if out is None:
        out = [fase1(x) for x in tareas]
    dfs = {t: d for t, d in out if d is not None}
    res = {}
    for col in ("m121", "r126"):
        ancho = pd.concat({t: d[col][~d.index.duplicated()] for t, d in dfs.items()}, axis=1)
        q = ancho.quantile(0.9, axis=1)
        q[ancho.notna().sum(axis=1) < min_n] = np.nan
        res[col] = q
    return pd.DataFrame(res)


# ------------------------------------------------------------------ por ticker
def procesar(args_):
    t, h, fecha_min, thr, activos = args_
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    p = rt.preparar(h)
    if p is None or len(h) < 330:
        return t, None
    c, hi, atr, idx = p["c"], p["hi"], p["atr"], p["idx"]
    n = len(c)
    fin = np.isfinite
    s200 = p["sma200"]
    with np.errstate(invalid="ignore"):
        tend = fin(s200) & (c > s200)
        sig, ctx = {}, {}
        mx20, mx55 = max_prev(hi, 20), max_prev(hi, 55)
        sig["C_D20"] = fin(mx20) & (c > mx20)
        sig["C_D55"] = fin(mx55) & (c > mx55)
        mx120, mx252 = max_prev(hi, 120), max_prev(hi, 252)
        e0 = fin(mx120) & (c > mx120)
        sig["E0_MAX120"] = e0
        sig["E1_RESIST120_EDAD40"] = e0 & (edad_max(hi, 120) >= 40)
        sig["E2_MAX252_EDAD60"] = fin(mx252) & (c > mx252) & (edad_max(hi, 252) >= 60)
        s20, s50, s100 = sma(c, 20), sma(c, 50), sma(c, 100)
        alin = fin(s200) & (s20 > s50) & (s50 > s100) & (s100 > s200) & (c > s20)
        sig["M1_ALINEACION"] = evento(alin)
        sig["M2_CRUCE50_200"] = cruce(s50, s200)
        sig["M3_CRUCE20_50"] = cruce(s20, s50) & tend
        th = thr.reindex(idx).ffill()
        cs = pd.Series(c)
        m121 = (cs.shift(21) / cs.shift(252) - 1).values
        r126 = (cs / cs.shift(126) - 1).values
        t1, t2 = th["m121"].values, th["r126"].values
        sig["K1_MOM12_1_TOP10"] = evento(fin(m121) & fin(t1) & (m121 >= t1) & tend)
        sig["K2_ROC126_TOP10"] = evento(fin(r126) & fin(t2) & (r126 >= t2) & tend)
        caida3 = (cs.shift(3).values - c) / atr
        caida10 = (cs.rolling(10).max().values - c) / atr
        r2 = fin(caida3) & (caida3 >= 3.0)
        sig["R2_CAIDA3"] = r2
        sig["R1_CAIDA3_TEND"] = r2 & tend
        sig["R3_CAIDA10_TEND"] = fin(caida10) & (caida10 >= 4.0) & tend
        sig["C_RSI2_SMA200"] = fin(p["rsi"]) & (p["rsi"] < rt.RSI_UMBRAL) & tend
    for nombre in sig:
        ctx[nombre] = np.ones(n, dtype=bool) if nombre == "R2_CAIDA3" else tend
    res = {}
    if any(grupo(s) == "T" for s in activos):
        res["T"] = resultados_tend(p)
    if any(grupo(s) == "R" for s in activos):
        res["R"] = rt.resultados(p, "close")
    iv = idx.values
    recientes = iv >= np.datetime64(pd.Timestamp(fecha_min))
    sen, pool = {}, {}
    for nombre in activos:
        g = grupo(nombre)
        rr = res[g]
        sidx = rt.extraer_señales(p, rr, sig[nombre] & recientes, 0)
        filas = []
        for i in sidx:
            k = int(rr["k"][i])
            filas.append((t, idx[i], idx[i + k], rr["ent"][i], rr["sal"][i], rr["riesgo"][i], rr["R"][i], rr["Rn"][i], k,
                          bool(rr["stop"][i]), p["rsi"][i]))
        sen[nombre] = pd.DataFrame(filas, columns=["ticker", "fecha_entrada", "fecha_salida", "precio_entrada", "precio_salida",
                                                   "riesgo_inicial", "R_bruto", "r_combinado", "dias", "stop", "rsi2"])
    for g in res:
        rr = res[g]
        pm = rr["valido"] & fin(atr) & recientes
        nombres_g = [s for s in activos if grupo(s) == g]
        pool[g] = {"fechas": iv[pm], "Rn": rr["Rn"][pm], "ctx": {s: ctx[s][pm] for s in nombres_g}}
    return t, {"sen": sen, "pool": pool}


def correr(nombre, ohlcv, fecha_min, workers, thr, activos):
    tareas = [(t, h, fecha_min, thr, activos) for t, h in ohlcv.items()]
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
    cols = ["ticker", "fecha_entrada", "fecha_salida", "precio_entrada", "precio_salida", "riesgo_inicial", "R_bruto", "r_combinado",
            "dias", "stop", "rsi2"]
    sen = {}
    for n in activos:
        dfs = [r["sen"][n] for r in banco.values() if len(r["sen"][n])]
        sen[n] = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=cols)
    bancos = {g: {t: {"pool": r["pool"][g]} for t, r in banco.items() if g in r["pool"]} for g in ("T", "R")}
    print(f"{nombre}: {len(banco)} tickers | señales " + ", ".join(f"{n} {len(s):,}" for n, s in sen.items()) + f" | {time.time() - t0:.0f}s")
    return bancos, sen


# ------------------------------------------------------------------ cartera
def cartera(args, tickers, sens, corte, reglas_g, control, titulo):
    print("\n" + "=" * 100)
    print(f"3. CARTERA (watchlist) {titulo}: controles, reglas y combinacion 70% Turtle + 30% regla (ordenes aleatorios pareados)")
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
    print(f"Simulaciones: {len(tareas)} (Turtle {len(trT):,} trades; " + ", ".join(f"{n} {len(sets[n]):,}" for n in sens) + f"), {args.workers} procesos...")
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
    R = {(n, s): eq.pct_change().fillna(0.0) for n, s, eq, inv in out}
    inv = {n: np.mean([i for nn, s, eq, i in out if nn == n]) for n in sets}
    ventanas = {"TRAIN": cal < corte, "TEST": cal >= corte, "TODO": np.ones(len(cal), bool)}
    S = range(args.n_random)
    ok = {n: {"C5": True, "C4": True} for n in reglas_g}
    W = 0.7
    nombres = list(sens.keys())
    lab = f"mejor que {control} %"
    for v, mask in ventanas.items():
        idx = cal[mask]
        filas = {}
        tm = {s: rs.met_ret(R[("T", s)][idx]) for s in S}
        med = lambda lst, k: round(float(np.median([x[k] for x in lst])), 2)
        filas["Turtle solo"] = {"CAGR": med(tm.values(), 0), "maxDD": med(tm.values(), 1), "Calmar": med(tm.values(), 2), lab: "-", "mejor que dilucion %": "-", "mejor que Turtle %": "-"}
        dil = {s: rs.met_ret(W * R[("T", s)][idx]) for s in S}
        filas["70% Turtle + 30% efectivo (dilucion)"] = {"CAGR": med(dil.values(), 0), "maxDD": med(dil.values(), 1), "Calmar": med(dil.values(), 2), lab: "-", "mejor que dilucion %": "-", "mejor que Turtle %": "-"}
        solo = {n: {s: rs.met_ret(R[(n, s)][idx]) for s in S} for n in nombres}
        for n in nombres:
            vs = "-" if n == control else round(np.mean([solo[n][s][2] > solo[control][s][2] for s in S]) * 100)
            filas[f"{n} solo"] = {"CAGR": med(solo[n].values(), 0), "maxDD": med(solo[n].values(), 1), "Calmar": med(solo[n].values(), 2),
                                  lab: vs, "mejor que dilucion %": "-", "mejor que Turtle %": "-"}
            if n in reglas_g and v in ("TRAIN", "TEST"):
                ok[n]["C5"] &= bool(vs >= 75)
        for n in nombres:
            cb = {s: rs.met_ret(W * R[("T", s)][idx] + (1 - W) * R[(n, s)][idx]) for s in S}
            p_dil = round(np.mean([cb[s][2] > dil[s][2] for s in S]) * 100)
            p_tur = round(np.mean([cb[s][2] > tm[s][2] for s in S]) * 100)
            filas[f"70% Turtle + 30% {n}"] = {"CAGR": med(cb.values(), 0), "maxDD": med(cb.values(), 1), "Calmar": med(cb.values(), 2),
                                              lab: "-", "mejor que dilucion %": p_dil, "mejor que Turtle %": p_tur}
            if n in reglas_g and v in ("TRAIN", "TEST"):
                ok[n]["C4"] &= bool((p_dil >= 75) and (np.median([x[1] for x in cb.values()]) >= np.median([x[1] for x in tm.values()])))
        print(f"\n--- {v} ---")
        print(pd.DataFrame(filas).T.to_string())
    print("\nCapital invertido promedio (%): " + ", ".join(f"{n} {inv[n]:.1f}" for n in sets))
    r0 = {n: R[(n, 0)] for n in sets}
    for n in reglas_g:
        print(f"Correlacion diaria {n}-Turtle {r0[n].corr(r0['T']):+.2f} | {n}-{control} {r0[n].corr(r0[control]):+.2f}")
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--familias", default="estructura,reversion", help="estructura,medias,momentum,reversion")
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
    ap.add_argument("--sin-cartera", action="store_true")
    args = ap.parse_args()

    fams = [f.strip() for f in args.familias.split(",") if f.strip()]
    for f in fams:
        if f not in FAMILIAS:
            raise SystemExit(f"familia desconocida: {f} (opciones: {', '.join(FAMILIAS)})")
    reglas = [s for f in fams for s in FAMILIAS[f]]
    activos = []
    if any(grupo(s) == "T" for s in reglas):
        activos += CTRL_T
    if any(grupo(s) == "R" for s in reglas):
        activos += CTRL_R
    activos += reglas
    print("Sistemas: " + ", ".join(activos))

    et = pd.read_csv(args.etiquetado, parse_dates=["fecha_entrada"])
    corte = et.loc[et["periodo"] == "TEST", "fecha_entrada"].min()
    fecha_min_w = et["fecha_entrada"].min()
    C1 = {n: None for n in reglas}
    C2 = {n: None for n in reglas}
    res780 = {}
    thr = None

    # ---- 1. 780 acciones
    print("=" * 100)
    print("1. NIVEL TRADE, 780 ACCIONES FUERA DE LA WATCHLIST (periodos 2000-2007 / 2008-2015 / 2016-2026)")
    print("=" * 100)
    ruta = args.ohlcv_acciones
    if Path(ruta).exists():
        oh = pickle.load(open(ruta, "rb"))
        if args.max_tickers:
            oh = dict(list(oh.items())[:args.max_tickers])
        min_n = 30 if not args.max_tickers else max(3, int(0.3 * len(oh)))
        thr = umbrales(oh, args.workers, min_n)
        bancos, sen = correr("acciones", oh, pd.Timestamp("2000-01-01"), args.workers, thr, activos)
        del oh
        for n in activos:
            d, rsm = rs.tabla("acciones", n, sen[n], bancos[grupo(n)], CORTES, NOMBRES, list(NOMBRES), args.n_perm)
            d.to_csv(CARPETA / f"familias_trades_acciones_{n}.csv", index=False)
            res780[n] = rsm
            if n in reglas:
                C1[n] = all(rsm.get(p, {}).get("mu", np.nan) > 0 and rsm.get(p, {}).get("pct", 0) >= 95 and rsm.get(p, {}).get("n", 0) >= N_MIN
                            for p in NOMBRES)
        del bancos, sen
    else:
        print(f"no existe {ruta}, se omite (los umbrales de momentum se calcularan con la watchlist)")

    # ---- 2. watchlist
    print("\n" + "=" * 100)
    print("2. NIVEL TRADE, WATCHLIST (otros tickers; TRAIN/TEST al corte del Turtle)")
    print("=" * 100)
    oh = pickle.load(open(args.ohlcv, "rb"))
    oh = {t: h for t, h in oh.items() if t in set(et["ticker"])}
    if args.max_tickers:
        oh = dict(list(oh.items())[:args.max_tickers])
    if thr is None:
        thr = umbrales(oh, args.workers, 10)
    bancos, sen = correr("watchlist", oh, fecha_min_w, args.workers, thr, activos)
    tickers = list(oh.keys())
    sens = {}
    for n in activos:
        d, rsm = rs.tabla("watchlist", n, sen[n], bancos[grupo(n)], [np.datetime64(corte)], np.array(["TRAIN", "TEST"]), ["TRAIN", "TEST"], args.n_perm)
        d.to_csv(CARPETA / f"familias_trades_watchlist_{n}.csv", index=False)
        sens[n] = d
        if n in reglas:
            C2[n] = all(rsm.get(p, {}).get("mu", np.nan) > 0 and rsm.get(p, {}).get("pct", 0) >= 95 for p in ("TRAIN", "TEST"))
    del bancos

    okc = {}
    if not args.sin_cartera:
        for g, titulo in (("T", "FAMILIAS TENDENCIALES (control C_D20)"), ("R", "REVERSION (control C_RSI2_SMA200)")):
            reglas_g = [s for s in reglas if grupo(s) == g]
            if not reglas_g:
                continue
            ctl = [s for s in activos if grupo(s) == g and s not in reglas]
            sens_g = {n: sens[n] for n in ctl + reglas_g}
            okc.update(cartera(args, tickers, sens_g, corte, reglas_g, CONTROL[g], titulo))

    print("\n" + "=" * 100)
    print("VEREDICTO de las familias como sistemas propios")
    print("=" * 100)
    sf = lambda x: "SI" if x else ("NO" if x is not None else "no evaluado")
    for n in reglas:
        c5 = okc[n]["C5"] if n in okc else None
        c4 = okc[n]["C4"] if n in okc else None
        print(f"  {n:22s} C1 (780 acciones, monkey>=95 en los 3 periodos): {sf(C1[n])} | C2 (watchlist): {sf(C2[n])} | "
              f"C5 (mejor que {CONTROL[grupo(n)]}): {sf(c5)} | C4 (complemento vs dilucion): {sf(c4)}")
        if C1[n] and C2[n] and c5:
            v = "SISTEMA: tiene edge con salida y aporta mas que su control"
        elif c4:
            v = "COMPLEMENTO: mejora la cartera con el Turtle mas alla de la dilucion"
        else:
            v = "NO se demuestra como sistema ni como complemento"
        print(f"      -> {v}")
    if "estructura" in fams and res780:
        print("\n¿Suma la edad de la resistencia? R neto medio en 780 acciones (E0 cualquier edad vs E1/E2):")
        for n in ("E0_MAX120", "E1_RESIST120_EDAD40", "E2_MAX252_EDAD60"):
            if n in res780:
                print(f"  {n:22s} " + " | ".join(f"{p}: {res780[n].get(p, {}).get('mu', np.nan):+.3f} (n {res780[n].get(p, {}).get('n', 0):,})" for p in NOMBRES))
    print("Recordatorio: universo de sobrevivientes; parametros fijos y no optimizados, pero cada variante suma a las pruebas multiples "
          f"({len(reglas)} reglas x 3 periodos); entrada al cierre de la señal; la salida de tendencia usa el cierre bajo el minimo de 10 ruedas "
          "(aproximacion al toque intradia del Turtle) y no incluye la toma parcial a 3R, asi que los controles C_D20/C_D55 NO replican el Turtle exacto; "
          "los umbrales de momentum (percentil 90 diario) salen de las 780 acciones.")


if __name__ == "__main__":
    main()
