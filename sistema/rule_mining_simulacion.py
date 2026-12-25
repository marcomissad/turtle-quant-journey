#!/usr/bin/env python3
"""
SIMULACION DE LAS REGLAS QUE SOBREVIVIERON A LA MINERIA (particion normal) -- con salidas, stop, costos y cartera
================================================================================================================

Las reglas salieron de rule_mining_prototipo.py (--particion normal): objetivo bruto a 5 ruedas, SIN stop. Aqui se les da
una salida de verdad y la misma vara de siempre. Umbrales tomados tal cual del resultado de la mineria (NO se ajustan):

  F1_RETROCESO : rsi14 < 42.3  Y  roc60_atr >= 2.8      (retroceso dentro de una tendencia fuerte)
                 contexto del monkey: roc60_atr >= 2.8
  F2_REV_VOL   : stoch5 < 0.207  Y  vol_ratio20 < 0.645  (reversion con volumen bajo)
                 contexto del monkey: vol_ratio20 < 0.645
  Controles    : C_RSI2 = RSI(2) < 10 (sin filtro)       contexto: todos los dias
                 C_RSI2_SMA200 = RSI(2) < 10 y cierre > SMA200 (Connors)     contexto: cierre > SMA200

SALIDA (igual a la de rsi2_tendencia_test.py para que sea comparable): compra al CIERRE de la señal; sale cuando el cierre
supera la SMA(5), a las 10 ruedas, o por stop a 2N (ATR20 de Wilder, gap respetado). R = (salida - entrada) / (2N);
R NETO = R - costo (0.10% ida y vuelta) / (2N/precio). Una posicion por ticker.

PRUEBAS (criterios fijados ANTES de correr):
  1. NIVEL TRADE, 780 acciones (fuera de la watchlist), con los periodos de la mineria: TRAIN < 2017, TEST 2017-2024-09,
     FORWARD >= 2024-10 (el unico tramo no usado para escoger las reglas). Por periodo: R neto medio (IC95 por semanas),
     mediana, win%, PF, dias, % stop, y MONKEY: entradas al azar del mismo ticker y periodo entre los dias del CONTEXTO de la
     regla (asi el contexto no se acredita a la parte de sobreventa), con la misma salida.
       C1 = R neto > 0 y percentil del PF >= 95 en TRAIN y TEST, y R neto > 0 en FORWARD (con n >= 200).
  2. NIVEL TRADE, WATCHLIST (otros tickers, mismas fechas; TRAIN/TEST al corte del Turtle):
       C2 = R neto > 0 y percentil del PF >= 95 en TRAIN y TEST.
  3. CARTERA en la watchlist ($36,000, 0.5% de riesgo, 30 posiciones, 0.10%), ordenes de prioridad ALEATORIOS pareados
     (la misma semilla para todos los conjuntos):
       C5 = Calmar de la regla mayor que el del control RSI2+SMA200 en >= 75% de los ordenes, en TRAIN y TEST.
       C4 = combinacion 70% Turtle + 30% regla: Calmar mayor que el de la DILUCION (70% Turtle + 30% efectivo) en >= 75% de
            los ordenes y max DD mediano no peor que el del Turtle solo, en TRAIN y TEST.
  VEREDICTO por regla:  SISTEMA = C1 y C2 y C5 | COMPLEMENTO = C4 | NO en cualquier otro caso.
  Informativo: solape de las señales con RSI(2) < 10, correlacion diaria con el control RSI2 y con el Turtle.

Uso:
    python rule_mining_simulacion.py                              (~10-20 min)
    python rule_mining_simulacion.py --max-tickers 60 --workers 1 --n-perm 100 --n-random 2   (prueba)
Requiere: oos_acciones_ohlcv.pkl, turtle_features_ohlcv.pkl, etiquetado_turtle.csv, portafolio_turtle_precios.pkl,
          rule_mining_prototipo.py, rsi2_tendencia_test.py, portafolio_turtle.py
Guarda: reglas_sim_trades_<universo>.csv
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

import portafolio_turtle as pt
import rsi2_tendencia_test as rt
import rule_mining_prototipo as rm

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent
G = {}

SISTEMAS = ["F1_RETROCESO", "F2_REV_VOL", "C_RSI2", "C_RSI2_SMA200"]
REGLAS = ["F1_RETROCESO", "F2_REV_VOL"]
CONTROL = "C_RSI2_SMA200"
CORTES_ACC = [np.datetime64("2017-01-01"), np.datetime64("2024-10-01")]
NOMBRES_ACC = np.array(["TRAIN", "TEST", "FORWARD"])
N_MIN_FWD = 200


def etiquetar(fechas, cortes, nombres):
    return nombres[np.searchsorted(np.array(cortes, dtype="datetime64[ns]"), np.asarray(fechas, dtype="datetime64[ns]"), side="right")]


# ------------------------------------------------------------------ por ticker
def procesar(args_):
    t, h, fecha_min = args_
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    p = rt.preparar(h)
    if p is None or len(h) < 330:
        return t, None
    X = rm.calc_features(h, 5)[0]
    g = {c: X[c].values for c in ("rsi14", "roc60_atr", "stoch5", "vol_ratio20")}
    res = rt.resultados(p, "close")
    c = p["c"]
    fin = lambda a: np.isfinite(a)
    tend = fin(p["sma200"]) & (c > p["sma200"])
    sobre2 = fin(p["rsi"]) & (p["rsi"] < 10.0)
    ctx = {
        "F1_RETROCESO": fin(g["roc60_atr"]) & (g["roc60_atr"] >= 2.8),
        "F2_REV_VOL": fin(g["vol_ratio20"]) & (g["vol_ratio20"] < 0.645),
        "C_RSI2": np.ones(len(c), dtype=bool),
        "C_RSI2_SMA200": tend,
    }
    sig = {
        "F1_RETROCESO": ctx["F1_RETROCESO"] & fin(g["rsi14"]) & (g["rsi14"] < 42.3),
        "F2_REV_VOL": ctx["F2_REV_VOL"] & fin(g["stoch5"]) & (g["stoch5"] < 0.207),
        "C_RSI2": sobre2,
        "C_RSI2_SMA200": sobre2 & tend,
    }
    idx = p["idx"]
    iv = idx.values
    fmin = np.datetime64(pd.Timestamp(fecha_min))
    recientes = iv >= fmin
    sen = {}
    for nombre in SISTEMAS:
        sidx = rt.extraer_señales(p, res, sig[nombre] & recientes, 0)
        filas = []
        for i in sidx:
            k = int(res["k"][i])
            filas.append((t, idx[i], idx[i + k], res["ent"][i], res["sal"][i], res["riesgo"][i], res["R"][i], res["Rn"][i], k,
                          bool(res["stop"][i]), p["rsi"][i], g["rsi14"][i], g["stoch5"][i]))
        sen[nombre] = pd.DataFrame(filas, columns=["ticker", "fecha_entrada", "fecha_salida", "precio_entrada", "precio_salida",
                                                   "riesgo_inicial", "R_bruto", "r_combinado", "dias", "stop", "rsi2", "rsi14", "stoch5"])
    pm = res["valido"] & fin(p["atr"]) & recientes
    pool = {"fechas": iv[pm], "Rn": res["Rn"][pm], "ctx": {n: ctx[n][pm] for n in SISTEMAS}}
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
    sen = {n: pd.concat([r["sen"][n] for r in banco.values() if len(r["sen"][n])], ignore_index=True) for n in SISTEMAS}
    print(f"{nombre}: {len(banco)} tickers | señales " + ", ".join(f"{n} {len(s):,}" for n, s in sen.items()) + f" | {time.time() - t0:.0f}s")
    return banco, sen


# ------------------------------------------------------------------ tabla por sistema
def tabla(universo, sistema, sen, banco, cortes, nombres, periodos, n_perm):
    d_all = sen.copy()
    d_all["periodo"] = etiquetar(d_all["fecha_entrada"].values, cortes, nombres)
    bancos, bancos_t = {}, {}
    for t, r in banco.items():
        per = etiquetar(r["pool"]["fechas"], cortes, nombres)
        m = r["pool"]["ctx"][sistema]
        bancos[t] = {"pool_Rn": r["pool"]["Rn"][m], "periodos": per[m]}
        bancos_t[t] = {"pool_Rn": r["pool"]["Rn"], "periodos": per}
    filas, resumen = [], {}
    for per in periodos:
        d = d_all[d_all["periodo"] == per]
        if len(d) < 30:
            filas.append({"periodo": per, "n": len(d)})
            resumen[per] = {"n": len(d), "mu": np.nan, "pct": np.nan}
            continue
        r = d["r_combinado"].values
        lo_, hi_ = rt.ic_semanas(d)
        (pf_r, pct_pf, mu, pct_mu), pf_med = rt.monkey(d, bancos, per, n_perm)
        (_, pct_t, _, _), _ = rt.monkey(d, bancos_t, per, max(n_perm // 2, 50), seed=2)
        filas.append({"periodo": per, "n": len(d), "R_neto": round(mu, 3), "IC95": f"[{lo_:+.2f}, {hi_:+.2f}]",
                      "mediana": round(np.median(r), 2), "win_%": round((r > 0).mean() * 100, 1), "PF": round(pf_r, 2),
                      "dias": round(d["dias"].mean(), 1), "stop_%": round(d["stop"].mean() * 100, 1),
                      "PF_monos": round(pf_med, 2), "pct_PF": round(pct_pf, 1), "pct_PF_todos_los_dias": round(pct_t, 1)})
        resumen[per] = {"n": len(d), "mu": mu, "pct": pct_pf}
    print(f"\n[{universo}] {sistema}   (solape con RSI(2)<10: {(d_all['rsi2'] < 10).mean() * 100:.0f}% de las señales)")
    print(pd.DataFrame(filas).to_string(index=False))
    return d_all, resumen


# ------------------------------------------------------------------ cartera
def init_worker(sets, P, cal, args):
    G.update(sets=sets, P=P, cal=cal, args=args)


def job(x):
    nombre, semilla = x
    a = G["args"]
    t = G["sets"][nombre]
    u = np.random.default_rng(semilla).random(len(t))
    pr = {i: u[i] for i in range(len(t))}
    eq, cerr, info = pt.simular(t, G["P"], G["cal"], a.capital, a.riesgo, a.max_pos, a.costo, prioridad=pr)
    return nombre, semilla, eq, info["invertido_prom"]


def met_ret(r):
    r = r.fillna(0.0)
    eq = (1 + r).cumprod()
    años = (r.index[-1] - r.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / años) - 1 if eq.iloc[-1] > 0 and años > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    return cagr * 100, dd * 100, (cagr / abs(dd) if dd < 0 else np.nan)


def cartera(args, tickers, sens, corte):
    print("\n" + "=" * 100)
    print("3. CARTERA (watchlist): reglas solas, controles y combinacion 70% Turtle + 30% regla (ordenes aleatorios pareados)")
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
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(sets, P, cal, args)) as ex:
                out = list(ex.map(job, tareas, chunksize=2))
        except Exception as e:
            print(f"  AVISO: fallo en paralelo ({type(e).__name__}); se reintenta en un solo proceso...")
    if out is None:
        init_worker(sets, P, cal, args)
        out = [job(x) for x in tareas]
    print(f"  listo ({time.time() - t0:.0f}s)")
    R = {(n, s): eq.pct_change().fillna(0.0) for n, s, eq, inv in out}
    inv = {n: np.mean([i for nn, s, eq, i in out if nn == n]) for n in sets}
    ventanas = {"TRAIN": cal < corte, "TEST": cal >= corte, "TODO": np.ones(len(cal), bool)}
    S = range(args.n_random)
    ok = {n: {"C5": True, "C4": True} for n in REGLAS}
    W = 0.7

    def ventana(serie, mask):
        return serie[mask]

    for v, mask in ventanas.items():
        idx = cal[mask]
        filas = {}
        tm = {s: met_ret(R[("T", s)][idx]) for s in S}
        med = lambda lst, k: round(float(np.median([x[k] for x in lst])), 2)
        filas["Turtle solo"] = {"CAGR": med(tm.values(), 0), "maxDD": med(tm.values(), 1), "Calmar": med(tm.values(), 2), "mejor que RSI2+SMA200 %": "-", "mejor que dilucion %": "-", "mejor que Turtle %": "-"}
        dil = {s: met_ret(W * R[("T", s)][idx]) for s in S}
        filas["70% Turtle + 30% efectivo (dilucion)"] = {"CAGR": med(dil.values(), 0), "maxDD": med(dil.values(), 1), "Calmar": med(dil.values(), 2), "mejor que RSI2+SMA200 %": "-", "mejor que dilucion %": "-", "mejor que Turtle %": "-"}
        solo = {n: {s: met_ret(R[(n, s)][idx]) for s in S} for n in SISTEMAS}
        for n in SISTEMAS:
            vs = "-" if n == CONTROL else round(np.mean([solo[n][s][2] > solo[CONTROL][s][2] for s in S]) * 100)
            filas[f"{n} solo"] = {"CAGR": med(solo[n].values(), 0), "maxDD": med(solo[n].values(), 1), "Calmar": med(solo[n].values(), 2),
                                  "mejor que RSI2+SMA200 %": vs, "mejor que dilucion %": "-", "mejor que Turtle %": "-"}
            if n in REGLAS and v in ("TRAIN", "TEST"):
                ok[n]["C5"] &= (vs >= 75)
        for n in SISTEMAS:
            cb = {s: met_ret(W * R[("T", s)][idx] + (1 - W) * R[(n, s)][idx]) for s in S}
            p_dil = round(np.mean([cb[s][2] > dil[s][2] for s in S]) * 100)
            p_tur = round(np.mean([cb[s][2] > tm[s][2] for s in S]) * 100)
            filas[f"70% Turtle + 30% {n}"] = {"CAGR": med(cb.values(), 0), "maxDD": med(cb.values(), 1), "Calmar": med(cb.values(), 2),
                                              "mejor que RSI2+SMA200 %": "-", "mejor que dilucion %": p_dil, "mejor que Turtle %": p_tur}
            if n in REGLAS and v in ("TRAIN", "TEST"):
                ok[n]["C4"] &= (p_dil >= 75) and (np.median([x[1] for x in cb.values()]) >= np.median([x[1] for x in tm.values()]))
        print(f"\n--- {v} ---")
        print(pd.DataFrame(filas).T.to_string())
    print("\nCapital invertido promedio (%): " + ", ".join(f"{n} {inv[n]:.1f}" for n in sets))
    r0 = {n: R[(n, 0)] for n in sets}
    for n in REGLAS:
        j = r0[n].index
        print(f"Correlacion diaria {n}-Turtle {r0[n].corr(r0['T']):+.2f} | {n}-{CONTROL} {r0[n].corr(r0[CONTROL]):+.2f}")
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ohlcv-acciones", default=str(CARPETA / "oos_acciones_ohlcv.pkl"))
    ap.add_argument("--ohlcv", default=str(CARPETA / "turtle_features_ohlcv.pkl"))
    ap.add_argument("--etiquetado", default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--capital", type=float, default=36000.0)
    ap.add_argument("--riesgo", type=float, default=0.5)
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--costo", type=float, default=0.10)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(min((os.cpu_count() or 2) - 1, 4), 1))
    ap.add_argument("--max-tickers", type=int, default=None)
    ap.add_argument("--sin-cartera", action="store_true")
    args = ap.parse_args()

    et = pd.read_csv(args.etiquetado, parse_dates=["fecha_entrada"])
    corte = et.loc[et["periodo"] == "TEST", "fecha_entrada"].min()
    fecha_min_w = et["fecha_entrada"].min()
    C1 = {n: None for n in REGLAS}
    C2 = {n: None for n in REGLAS}
    ok_cart = None

    # ---- 1. 780 acciones
    print("=" * 100)
    print("1. NIVEL TRADE, 780 ACCIONES FUERA DE LA WATCHLIST (periodos de la mineria: TRAIN <2017, TEST 2017-2024-09, FORWARD >=2024-10)")
    print("=" * 100)
    ruta = args.ohlcv_acciones
    if Path(ruta).exists():
        oh = pickle.load(open(ruta, "rb"))
        if args.max_tickers:
            oh = dict(list(oh.items())[:args.max_tickers])
        banco, sen = correr("acciones", oh, pd.Timestamp("2000-01-01"), args.workers)
        del oh
        for n in SISTEMAS:
            d, rs = tabla("acciones", n, sen[n], banco, CORTES_ACC, NOMBRES_ACC, ["TRAIN", "TEST", "FORWARD"], args.n_perm)
            d.to_csv(CARPETA / f"reglas_sim_trades_acciones_{n}.csv", index=False)
            if n in REGLAS:
                f = rs.get("FORWARD", {"n": 0, "mu": np.nan})
                C1[n] = (all(rs.get(p, {}).get("mu", np.nan) > 0 and rs.get(p, {}).get("pct", 0) >= 95 for p in ("TRAIN", "TEST"))
                         and f["n"] >= N_MIN_FWD and f["mu"] > 0)
        del banco, sen
    else:
        print(f"no existe {ruta}, se omite")

    # ---- 2. watchlist
    print("\n" + "=" * 100)
    print("2. NIVEL TRADE, WATCHLIST (otros tickers, mismas fechas; TRAIN/TEST al corte del Turtle)")
    print("=" * 100)
    oh = pickle.load(open(args.ohlcv, "rb"))
    oh = {t: h for t, h in oh.items() if t in set(et["ticker"])}
    if args.max_tickers:
        oh = dict(list(oh.items())[:args.max_tickers])
    banco, sen = correr("watchlist", oh, fecha_min_w, args.workers)
    tickers = list(oh.keys())
    sens = {}
    for n in SISTEMAS:
        d, rs = tabla("watchlist", n, sen[n], banco, [np.datetime64(corte)], np.array(["TRAIN", "TEST"]), ["TRAIN", "TEST"], args.n_perm)
        d.to_csv(CARPETA / f"reglas_sim_trades_watchlist_{n}.csv", index=False)
        sens[n] = d
        if n in REGLAS:
            C2[n] = all(rs.get(p, {}).get("mu", np.nan) > 0 and rs.get(p, {}).get("pct", 0) >= 95 for p in ("TRAIN", "TEST"))
    del banco
    if not args.sin_cartera:
        ok_cart = cartera(args, tickers, sens, corte)

    print("\n" + "=" * 100)
    print("VEREDICTO de las reglas de la mineria con salidas, stop, costos y cartera")
    print("=" * 100)
    for n in REGLAS:
        c5 = ok_cart[n]["C5"] if ok_cart else None
        c4 = ok_cart[n]["C4"] if ok_cart else None
        sf = lambda x: "SI" if x else ("NO" if x is not None else "no evaluado")
        print(f"  {n:14s} C1 (780 acciones, monkey>=95 TRAIN y TEST, FORWARD>0): {sf(C1[n])} | C2 (watchlist): {sf(C2[n])} | "
              f"C5 (mejor que RSI2+SMA200 en cartera): {sf(c5)} | C4 (complemento del Turtle vs dilucion): {sf(c4)}")
        if C1[n] and C2[n] and c5:
            v = "SISTEMA: tiene edge con salidas y aporta mas que RSI(2)"
        elif c4:
            v = "COMPLEMENTO: mejora la cartera con el Turtle mas alla de la dilucion"
        else:
            v = "NO se demuestra como sistema ni como complemento"
        print(f"      -> {v}")
    print("Recordatorio: los umbrales vienen de una mineria sobre las mismas 780 acciones (TRAIN y TEST NO son fuera de muestra; "
          "solo FORWARD y la watchlist lo son de forma parcial); universo de sobrevivientes; entrada al cierre de la señal; "
          "suma a las pruebas multiples (2 particiones x reglas probadas).")


if __name__ == "__main__":
    main()
