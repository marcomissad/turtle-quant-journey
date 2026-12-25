#!/usr/bin/env python3
"""
Prueba de RSI(2) con tendencia alcista (Connors) -- mean reversion, con la misma vara de siempre
================================================================================================

SISTEMA (parametros CONVENCIONALES de Connors; NO se ajustan):
  Filtro  : cierre > SMA(200)                       (tendencia alcista)
  Entrada : RSI(2) < 10, compra al CIERRE de ese dia (Wilder, igual que mean_reversion_scanner.py)
  Salida  : cierre > SMA(5)   o   10 ruedas   o   stop catastrofico a 2N (ATR20 de Wilder, gap respetado)
  R       : (salida - entrada) / (2N); R NETO = R - costo (0.10% ida y vuelta) / (2N/precio)
  Una posicion por ticker (una nueva señal solo despues de cerrar la anterior).

PRUEBAS (criterio fijado ANTES de correr):
  1. NIVEL TRADE por periodo: R neto medio (IC95 bootstrap de semanas), mediana, win%, PF, dias, % stop.
  2. MONKEY: entradas al azar el MISMO ticker y periodo, entre los dias con cierre > SMA200 (asi el filtro de tendencia
     no se acredita a RSI(2)), con la MISMA salida. Percentil del PF (y del R medio) contra --n-perm permutaciones.
     Universos: watchlist (TRAIN/TEST al corte del Turtle), ETFs 2000-2026 y las 780 acciones fuera de la watchlist
     (2000-2007 / 2008-2015 / 2016-2026).
     ROBUSTO = percentil PF >= 95 y R neto medio > 0 en TODOS los periodos del universo; PARCIAL = en la mitad o mas.
  3. SENSIBILIDAD (informativa, watchlist): entrar en la apertura del dia siguiente en vez del cierre de la señal.
  4. CARTERA (watchlist, $36,000, 0.5% riesgo, 30 pos, 0.10%): RSI(2) solo (prioridad = RSI2 mas bajo) contra ordenes
     aleatorios; correlacion con el Turtle (diaria, y en los dias en que el Turtle esta >10% bajo su maximo);
     COMBINACION por sleeves (w% Turtle + (1-w)% RSI(2), rebalanceo diario) en TRAIN, TEST y todo.
     La combinacion SIRVE solo si con w = 70% Turtle: Calmar mayor Y max DD menos profundo que el Turtle solo en TRAIN y
     TEST, y Calmar mejor en >= 75% de los ordenes aleatorios pareados (Turtle y RSI2 con la misma semilla) en ambos.

Uso:
    python rsi2_tendencia_test.py                       (todos los universos + cartera, ~10-15 min)
    python rsi2_tendencia_test.py --universos watchlist --workers 1
    python rsi2_tendencia_test.py --n-perm 500 --n-random 30
Requiere: portafolio_turtle.py, turtle_features_ohlcv.pkl, etiquetado_turtle.csv, portafolio_turtle_precios.pkl,
          oos_etfs_ohlcv.pkl y oos_acciones_ohlcv.pkl (descargar_universos_oos.py)
Guarda: rsi2_trades_<universo>.csv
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

import portafolio_turtle as pt

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent
G = {}

RSI_UMBRAL, SMA_TEND, SMA_SAL, MAX_DIAS, ATR_P, STOP_N, COSTO = 10.0, 200, 5, 10, 20, 2.0, 0.001


def pf(rs):
    rs = np.asarray(rs, dtype=float)
    g, p = rs[rs > 0].sum(), -rs[rs < 0].sum()
    return g / p if p > 0 else (np.inf if g > 0 else 0.0)


# ------------------------------------------------------------------ datos y simulacion de TODOS los dias
def preparar(h):
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    if len(h) < SMA_TEND + 30:
        return None
    idx = pd.to_datetime(h.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    c = h["Close"].astype(float).values
    o = h["Open"].astype(float).values if "Open" in h else c.copy()
    hi = h["High"].astype(float).values if "High" in h else c.copy()
    lo = h["Low"].astype(float).values if "Low" in h else c.copy()
    o = np.where(np.isfinite(o), o, c)
    hi = np.where(np.isfinite(hi), hi, c)
    lo = np.where(np.isfinite(lo), lo, c)
    s = pd.Series(c)
    d = s.diff()
    ag = d.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    al = (-d.clip(upper=0)).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    rsi = (100 - 100 / (1 + ag / al)).values
    pc = s.shift(1).values
    tr = np.nanmax(np.vstack([hi - lo, np.abs(hi - pc), np.abs(lo - pc)]), axis=0)
    atr = pd.Series(tr).ewm(alpha=1 / ATR_P, adjust=False, min_periods=ATR_P).mean().values
    return {"idx": idx, "c": c, "o": o, "hi": hi, "lo": lo, "rsi": rsi, "atr": atr,
            "sma200": s.rolling(SMA_TEND).mean().values, "sma5": s.rolling(SMA_SAL).mean().values}


def resultados(p, modo="close"):
    """Para CADA dia i como dia de señal calcula la salida del sistema. modo 'close': entra al cierre de i;
    modo 'open': entra a la apertura de i+1. Devuelve arrays alineados con el indice."""
    c, o, lo, sma5, atr = p["c"], p["o"], p["lo"], p["sma5"], p["atr"]
    n = len(c)
    if modo == "close":
        ent = c.copy()
    else:
        ent = np.full(n, np.nan)
        ent[:-1] = o[1:]
    riesgo = STOP_N * atr
    stop = ent - riesgo
    vivo = np.isfinite(ent) & np.isfinite(riesgo) & (riesgo > 0)
    salida = np.full(n, np.nan)
    k_sal = np.zeros(n, dtype=int)
    por_stop = np.zeros(n, dtype=bool)
    base = np.arange(n)
    for k in range(1, MAX_DIAS + 1):
        ok = (base + k) < n
        ik = np.minimum(base + k, n - 1)
        lo_k, o_k, c_k, s5_k = lo[ik], o[ik], c[ik], sma5[ik]
        sh = vivo & ok & (lo_k <= stop)
        px = np.where(o_k < stop, o_k, stop)
        salida[sh] = px[sh]
        k_sal[sh] = k
        por_stop |= sh
        vivo &= ~sh
        fin = vivo & ok & ((c_k > s5_k) | (k == MAX_DIAS))
        salida[fin] = c_k[fin]
        k_sal[fin] = k
        vivo &= ~fin
    valido = np.isfinite(salida)
    R = (salida - ent) / riesgo
    Rn = R - COSTO * ent / riesgo
    return {"ent": ent, "sal": salida, "k": k_sal, "stop": por_stop, "R": R, "Rn": Rn, "riesgo": riesgo, "valido": valido}


def extraer_señales(p, res, mascara_sig, desplaz):
    """Señales sin solape (una posicion por ticker). Devuelve lista de indices de señal."""
    out, ultimo = [], -1
    for i in np.flatnonzero(mascara_sig & res["valido"]):
        if i > ultimo:
            out.append(i)
            ultimo = i + int(res["k"][i]) + (desplaz if desplaz else 0)
    return out


def procesar_ticker(args_):
    t, h, fecha_min, modo = args_
    p = preparar(h)
    if p is None:
        return t, None
    res = resultados(p, modo)
    c = p["c"]
    tend = np.isfinite(p["sma200"]) & (c > p["sma200"])
    sig = tend & np.isfinite(p["rsi"]) & (p["rsi"] < RSI_UMBRAL)
    desplaz = 1 if modo == "open" else 0
    sidx = extraer_señales(p, res, sig, desplaz)
    idx = p["idx"]
    de = (lambda i: idx[i]) if modo == "close" else (lambda i: idx[i + 1])
    filas = []
    for i in sidx:
        if modo == "open" and i + 1 >= len(idx):
            continue
        fe = de(i)
        if fe < fecha_min:
            continue
        filas.append((t, fe, idx[i + int(res["k"][i]) if modo == "close" else i + int(res["k"][i])],
                      res["ent"][i], res["sal"][i], res["riesgo"][i], res["R"][i], res["Rn"][i], int(res["k"][i]),
                      bool(res["stop"][i]), p["rsi"][i]))
    sen = pd.DataFrame(filas, columns=["ticker", "fecha_entrada", "fecha_salida", "precio_entrada", "precio_salida",
                                       "riesgo_inicial", "R_bruto", "r_combinado", "dias", "stop", "rsi2"])
    # banco para monkey: todos los dias de tendencia validos
    pool = tend & res["valido"] & np.isfinite(p["atr"])
    iv = idx.values
    fe_all = iv if modo == "close" else np.append(iv[1:], iv[-1:])
    pool &= fe_all >= np.datetime64(pd.Timestamp(fecha_min))
    return t, {"señales": sen, "pool_fechas": fe_all[pool], "pool_Rn": res["Rn"][pool]}


# ------------------------------------------------------------------ estadistica
def periodo_fn(universo, corte):
    if universo == "watchlist":
        return lambda f: "TRAIN" if f < corte else "TEST"
    return lambda f: "2000-2007" if f.year < 2008 else ("2008-2015" if f.year < 2016 else "2016-2026")


def ic_semanas(d, n=500, seed=0):
    if len(d) < 30:
        return (np.nan, np.nan)
    sem = d["fecha_entrada"].dt.to_period("W").astype(str)
    g = d.groupby(sem)["r_combinado"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    m = []
    for _ in range(n):
        j = rng.integers(0, len(g), len(g))
        m.append(s[j].sum() / c[j].sum())
    return tuple(np.percentile(m, [2.5, 97.5]))


def monkey(sub, banco, per, n_perm, seed=1):
    """Percentil del PF y del R medio de las señales reales vs entradas al azar del mismo ticker y periodo."""
    grupos = []
    for t, b in banco.items():
        s = sub[sub["ticker"] == t]
        if len(s) == 0:
            continue
        pool = b["pool_Rn"][b["periodos"] == per]
        pool = pool[np.isfinite(pool)]
        if len(pool) == 0:
            continue
        grupos.append((len(s), pool))
    if not grupos:
        return np.nan, np.nan, np.nan, np.nan
    ns = np.array([g[0] for g in grupos])
    L = np.array([len(g[1]) for g in grupos])
    off = np.concatenate([[0], np.cumsum(L)[:-1]])
    plano = np.concatenate([g[1] for g in grupos])
    quien = np.repeat(np.arange(len(grupos)), ns)
    rng = np.random.default_rng(seed)
    pfs, mus = np.empty(n_perm), np.empty(n_perm)
    for k in range(n_perm):
        j = off[quien] + (rng.random(len(quien)) * L[quien]).astype(int)
        x = plano[j]
        pfs[k], mus[k] = pf(x), x.mean()
    real = sub["r_combinado"].values
    real = real[np.isfinite(real)]
    return (pf(real), (pfs < pf(real)).mean() * 100, real.mean(), (mus < real.mean()).mean() * 100), np.median(pfs)


def tabla_universo(nombre, banco, sen, per_f, periodos, n_perm):
    sen = sen.copy()
    sen["periodo"] = sen["fecha_entrada"].map(per_f)
    for t, b in banco.items():
        b["periodos"] = np.array([per_f(pd.Timestamp(f)) for f in b["pool_fechas"]])
    filas, ok_n = [], 0
    for per in periodos:
        d = sen[sen["periodo"] == per]
        if len(d) < 30:
            filas.append({"periodo": per, "n": len(d)})
            continue
        r = d["r_combinado"].values
        lo_, hi_ = ic_semanas(d)
        (pf_r, pct_pf, mu, pct_mu), pf_med = monkey(d, banco, per, n_perm)
        ok = (pct_pf >= 95) and mu > 0
        ok_n += ok
        filas.append({"periodo": per, "n": len(d), "R_neto": round(mu, 3), "IC95": f"[{lo_:+.2f}, {hi_:+.2f}]",
                      "mediana": round(np.median(r), 2), "win_%": round((r > 0).mean() * 100, 1), "PF": round(pf_r, 2),
                      "dias": round(d["dias"].mean(), 1), "stop_%": round(d["stop"].mean() * 100, 1),
                      "PF_monos": round(pf_med, 2), "pct_PF": round(pct_pf, 1), "pct_R": round(pct_mu, 1)})
    print(f"\n[{nombre}]")
    print(pd.DataFrame(filas).to_string(index=False))
    evalu = [f for f in filas if "PF" in f]
    veredicto = ("ROBUSTO" if evalu and ok_n == len(periodos) else
                 "PARCIAL" if evalu and ok_n >= len(periodos) / 2 and ok_n > 0 else "SIN EVIDENCIA")
    print(f"  -> {ok_n} de {len(periodos)} periodos con percentil PF >= 95 y R neto > 0: {veredicto}")
    return sen, veredicto


def correr_universo(nombre, ohlcv, fecha_min, corte, workers, n_perm, modo="close"):
    tareas = [(t, h, fecha_min, modo) for t, h in ohlcv.items()]
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(procesar_ticker, tareas, chunksize=8))
    else:
        out = [procesar_ticker(x) for x in tareas]
    banco = {t: r for t, r in out if r is not None}
    sen = pd.concat([r["señales"] for r in banco.values() if len(r["señales"])], ignore_index=True)
    print(f"{nombre}: {len(banco)} tickers, {len(sen)} señales, {time.time() - t0:.0f}s")
    return banco, sen


# ------------------------------------------------------------------ cartera
def wilder_atr_pct(h):
    c, hi, lo = h["Close"], h["High"], h["Low"]
    pc = c.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 20, adjust=False, min_periods=20).mean() / c


def init_worker(sets, P, cal, args):
    G.update(sets=sets, P=P, cal=cal, args=args)


def job(x):
    nombre, tipo, semilla = x
    a = G["args"]
    s = G["sets"][nombre]
    t = s["trades"]
    if tipo == "ALTA":
        pr = s["alta"]
    else:
        u = np.random.default_rng(semilla).random(len(t))
        pr = {i: u[i] for i in range(len(t))}
    eq, cerr, info = pt.simular(t, G["P"], G["cal"], a.capital, a.riesgo, a.max_pos, a.costo, prioridad=pr)
    return nombre, tipo, semilla, eq, info["invertido_prom"], len(cerr)


def met_ventana(eq, mask, capital):
    e = eq[mask]
    e = e / e.iloc[0] * capital
    m = pt.metricas(e, capital)
    return m["cagr_pct"], m["max_dd_pct"], m["calmar"]


def combo(eqT, eqM, w, mask, capital):
    rT = eqT[mask].pct_change().fillna(0.0)
    rM = eqM[mask].pct_change().fillna(0.0)
    e = (1 + w * rT + (1 - w) * rM).cumprod() * capital
    return e


def cartera(args, ohlcv, tickers, sen, corte):
    print("\n" + "=" * 100)
    print("4. CARTERA (watchlist): Turtle solo, RSI(2) solo y COMBINACION por sleeves")
    print("=" * 100)
    trT = pt.cargar_trades(args.etiquetado, tickers)
    inicio = trT["fecha_entrada"].min()
    precios = pt.cargar_precios(tickers, (inicio - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    spy = precios["SPY"]
    cal = spy.index[spy.index >= inicio]
    P = pd.DataFrame({t: s for t, s in precios.items() if t in set(tickers)}).reindex(cal).ffill()
    sc = set(cal)
    atr = {}
    for t in tickers:
        a_ = wilder_atr_pct(ohlcv[t])
        if a_.index.tz is not None:
            a_.index = a_.index.tz_localize(None)
        atr[t] = a_
    trT = trT[trT["fecha_entrada"].isin(sc) & (trT["fecha_salida"].isna() | trT["fecha_salida"].isin(sc))].reset_index(drop=True)
    trT["atr_pct"] = [atr[t].get(f, np.nan) for t, f in zip(trT["ticker"], trT["fecha_entrada"])]
    m = sen[sen["ticker"].isin(P.columns) & sen["fecha_entrada"].isin(sc) & sen["fecha_salida"].isin(sc)].copy().reset_index(drop=True)
    m["sistema"] = "RSI2"
    m["fecha_parcial"] = pd.NaT
    m["precio_parcial"] = np.nan
    m["riesgo_pct_precio"] = m["riesgo_inicial"] / m["precio_entrada"]
    sets = {"T": {"trades": trT, "alta": trT["atr_pct"].fillna(-1e18).to_dict()},
            "M": {"trades": m, "alta": (-m["rsi2"]).to_dict()}}
    tareas = [("T", "ALTA", 0), ("M", "ALTA", 0)]
    for s in range(args.n_random):
        tareas += [("T", "RAND", s), ("M", "RAND", s)]
    print(f"Simulaciones: {len(tareas)} (Turtle {len(trT)} trades, RSI2 {len(m)} trades), {args.workers} procesos...")
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(sets, P, cal, args)) as ex:
            out = list(ex.map(job, tareas, chunksize=2))
    else:
        init_worker(sets, P, cal, args)
        out = [job(x) for x in tareas]
    print(f"  listo ({time.time() - t0:.0f}s)")
    eqs = {(n, ti, s): eq for n, ti, s, eq, inv, nc in out}
    info = {(n, ti, s): (inv, nc) for n, ti, s, eq, inv, nc in out}
    eqT, eqM = eqs[("T", "ALTA", 0)], eqs[("M", "ALTA", 0)]
    ventanas = {"TRAIN": cal < corte, "TEST": cal >= corte, "TODO": np.ones(len(cal), bool)}
    ws = (1.0, 0.8, 0.7, 0.6, 0.5)
    ok = True
    for v, mask in ventanas.items():
        filas = {}
        base = met_ventana(eqT, mask, args.capital)
        filas["Turtle solo"] = {"CAGR": round(base[0], 1), "maxDD": round(base[1], 1), "Calmar": round(base[2], 2), "pareado_%": "-"}
        mm = met_ventana(eqM, mask, args.capital)
        filas["RSI2 solo"] = {"CAGR": round(mm[0], 1), "maxDD": round(mm[1], 1), "Calmar": round(mm[2], 2), "pareado_%": "-"}
        for w in ws[1:]:
            e = combo(eqT, eqM, w, mask, args.capital)
            mt = pt.metricas(e, args.capital)
            mejores = []
            for s in range(args.n_random):
                eT, eM = eqs[("T", "RAND", s)], eqs[("M", "RAND", s)]
                cb = pt.metricas(combo(eT, eM, w, mask, args.capital), args.capital)["calmar"]
                tb = met_ventana(eT, mask, args.capital)[2]
                mejores.append(cb > tb)
            par = np.mean(mejores) * 100
            filas[f"{int(w * 100)}% Turtle + {int(round((1 - w) * 100))}% RSI2"] = {
                "CAGR": round(mt["cagr_pct"], 1), "maxDD": round(mt["max_dd_pct"], 1), "Calmar": round(mt["calmar"], 2), "pareado_%": round(par)}
            if w == 0.7 and v in ("TRAIN", "TEST"):
                ok &= (mt["calmar"] > base[2]) and (mt["max_dd_pct"] > base[1]) and par >= 75
        print(f"\n--- {v} ---")
        print(pd.DataFrame(filas).T.to_string())
    # solo RSI2 vs orden aleatorio
    cal_alta = met_ventana(eqM, ventanas["TODO"], args.capital)[2]
    cal_rand = [met_ventana(eqs[("M", "RAND", s)], ventanas["TODO"], args.capital)[2] for s in range(args.n_random)]
    print(f"\nRSI2 solo (TODO): Calmar con prioridad RSI2 mas bajo {cal_alta:.2f} vs ordenes aleatorios mediana {np.median(cal_rand):.2f}; "
          f"capital invertido promedio {info[('M', 'ALTA', 0)][0]:.1f}% (Turtle {info[('T', 'ALTA', 0)][0]:.1f}%); trades cerrados "
          f"{info[('M', 'ALTA', 0)][1]}")
    # correlaciones
    rT, rM = eqT.pct_change().dropna(), eqM.pct_change().dropna()
    j = rT.index.intersection(rM.index)
    ddT = eqT / eqT.cummax() - 1
    en_dd = ddT.reindex(j) < -0.10
    print(f"Correlacion diaria Turtle-RSI2: {rT[j].corr(rM[j]):+.2f}")
    if en_dd.sum() > 20:
        print(f"Dias con Turtle >10% bajo su maximo: {int(en_dd.sum())} | retorno diario medio RSI2 en esos dias {rM[j][en_dd].mean() * 100:+.3f}% "
              f"vs resto {rM[j][~en_dd].mean() * 100:+.3f}% | correlacion en esos dias {rT[j][en_dd].corr(rM[j][en_dd]):+.2f}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universos", default="watchlist,etfs,acciones")
    ap.add_argument("--ohlcv", default=str(CARPETA / "turtle_features_ohlcv.pkl"))
    ap.add_argument("--etiquetado", default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--capital", type=float, default=36000.0)
    ap.add_argument("--riesgo", type=float, default=0.5)
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--costo", type=float, default=0.10)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1))
    ap.add_argument("--max-tickers", type=int, default=None)
    ap.add_argument("--sin-cartera", action="store_true")
    args = ap.parse_args()

    et = pd.read_csv(args.etiquetado, parse_dates=["fecha_entrada"])
    corte = et.loc[et["periodo"] == "TEST", "fecha_entrada"].min()
    fecha_min_w = et["fecha_entrada"].min()
    veredictos = {}
    ok_combo = None
    for u in [x.strip() for x in args.universos.split(",")]:
        ruta = args.ohlcv if u == "watchlist" else str(CARPETA / f"oos_{u}_ohlcv.pkl")
        if not Path(ruta).exists():
            print(f"[{u}] no existe {ruta}, se omite")
            continue
        ohlcv = pickle.load(open(ruta, "rb"))
        if u == "watchlist":
            ohlcv = {t: h for t, h in ohlcv.items() if t in set(et["ticker"])}
        if args.max_tickers:
            ohlcv = dict(list(ohlcv.items())[:args.max_tickers])
        print("\n" + "=" * 100)
        print(f"UNIVERSO {u.upper()}")
        print("=" * 100)
        fmin = fecha_min_w if u == "watchlist" else pd.Timestamp("2000-01-01")
        banco, sen = correr_universo(u, ohlcv, fmin, corte, args.workers, args.n_perm)
        pf_ = periodo_fn(u, corte)
        periodos = ["TRAIN", "TEST"] if u == "watchlist" else ["2000-2007", "2008-2015", "2016-2026"]
        sen2, ver = tabla_universo(u, banco, sen, pf_, periodos, args.n_perm)
        veredictos[u] = ver
        sen2.to_csv(CARPETA / f"rsi2_trades_{u}.csv", index=False)
        if u == "watchlist":
            _, sen_o = correr_universo("watchlist (entrada apertura siguiente)", ohlcv, fmin, corte, args.workers, 0, modo="open")
            sen_o["periodo"] = sen_o["fecha_entrada"].map(pf_)
            print("\n  Sensibilidad: entrada en la apertura del dia siguiente (informativo)")
            filas = [{"periodo": p_, "n": len(d), "R_neto": round(d["r_combinado"].mean(), 3), "PF": round(pf(d["r_combinado"]), 2),
                      "win_%": round((d["r_combinado"] > 0).mean() * 100, 1)} for p_, d in sen_o.groupby("periodo")]
            print(pd.DataFrame(filas).to_string(index=False))
            if not args.sin_cartera:
                ok_combo = cartera(args, ohlcv, list(ohlcv.keys()), sen2, corte)

    print("\n" + "=" * 100)
    print("VEREDICTO RSI(2) con tendencia alcista")
    print("=" * 100)
    for u, v in veredictos.items():
        print(f"  Edge de entrada, monkey por periodo, {u:10s}: {v}")
    if ok_combo is not None:
        print(f"  Combinacion 70% Turtle + 30% RSI2 mejora Calmar y DD (TRAIN y TEST, pareado >=75%): {'SI' if ok_combo else 'NO'}")
    print("Recordatorio: parametros de Connors sin ajustar; entrada al cierre de la señal (ver sensibilidad); sesgo de supervivencia; "
          "monkey sin control de solape; suma a las pruebas multiples.")


if __name__ == "__main__":
    main()
