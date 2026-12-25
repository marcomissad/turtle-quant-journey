#!/usr/bin/env python3
"""
PROTOTIPO DE MINERIA DE REGLAS (inspirado en Jaume Antoli, rule extraction) con nuestra vara de validacion
==========================================================================================================

Descubre reglas LARGAS de dos condiciones sobre ~35 indicadores diarios en las 780 acciones fuera de la watchlist (2000-2026),
y las valida con las ideas de la charla mas nuestras correcciones. NO es un sistema operable todavia: si algo sobrevive, el
paso siguiente es simularlo con salidas, stop y cartera.

DISEÑO (todo fijado ANTES de correr; nada se ajusta despues):
  Objetivo continuo (no binario): R neto a H=5 ruedas = (cierre[t+H]-cierre[t]) / (2*ATR20[t]) - 0.10%/(2*ATR20/precio), entrando al cierre
     de la señal. Regla "en bruto": sin stop, sin objetivo, sin filtro de regimen.
  Particion INVERTIDA y PROPORCION INVERTIDA (--particion invertida, por defecto):  TRAIN = 2021-01-01..2024-09-30 (reciente y corto, donde se
     descubre), TEST = 2000-01-01..2020-12-31 (antiguo y 5 veces mas largo, donde se valida), FORWARD = 2024-10-01.. (ultimos ~2 años, puro fuera de muestra).
  Particion NORMAL (--particion normal, para comparar; mismos umbrales, minimo de años con señales 6 en vez de 8): TRAIN = 2000-01-01..2016-12-31
     (antiguo y largo, ~70%), TEST = 2017-01-01..2024-09-30 (reciente, ~30%), mismo FORWARD. Cada particion tiene su propio nulo.
  Variables: 36 indicadores (RSI 2/3/5/14, ROC, distancia a medias en ATR, estocastico, IBS, ADX/DI, volumen relativo, gaps, canales
     20/55/252, ER, CHOP, dias bajistas, MACD...). Cada una se parte en 5 cuantiles calculados SOLO con TRAIN.
  Seleccion de variables (sin correlacion con el objetivo): utilidad = mejor z de la variable SOLA (mejor cuantil) en TRAIN; se queda con
     las --k-features mejores quitando redundancias (|Spearman| > 0.90 con una ya elegida).
  Reglas: una variable en un cuantil, o DOS variables (cada una en un cuantil) = todas las combinaciones de las elegidas.
  Monkey test sin simular miles de monos: el exceso de cada señal sobre la media de SU ticker en ese periodo (= entrada al azar del mismo
     ticker y periodo), z = exceso medio / error estandar con CLUSTERS POR SEMANA (las señales de un mismo dia no son independientes).
     z >= 2.326 equivale a superar el 99% de los monos; z >= 1.2816 al 90%.
  Una regla SOBREVIVE solo si cumple TODO:
     TRAIN : n >= 800, z >= 2.326 y R neto medio >= +0.05
     TEST  : n >= 2000, z >= 1.2816, R neto medio >= +0.05, y exceso positivo en >= 60% de los años con >= 50 señales (minimo 8 años)
     FORWARD: n >= 100, R neto medio > 0 y exceso medio > 0
  Reglas "independientes": se agrupan las que comparten >50% de sus señales de TRAIN (Jaccard).
  CORRECCION POR MULTIPLICIDAD (lo que la charla no hace): se repite TODO el proceso (incluida la seleccion de variables) con el objetivo
     DESPLAZADO en el tiempo una cantidad aleatoria comun a todos los tickers (rompe la relacion variables-objetivo pero conserva la
     estructura temporal y entre acciones). Si las reglas independientes reales no superan a las de TODAS las repeticiones nulas
     (p <= 1/(n_null+1)), NO hay evidencia.
  Control externo (informativo): las reglas que sobreviven se aplican a la watchlist (159 tickers, 2016-2026) con los mismos cortes.

Uso:
    python rule_mining_prototipo.py                        (~25-40 min con --n-null 20)
    python rule_mining_prototipo.py --n-null 5             (mas rapido)
    python rule_mining_prototipo.py --max-tickers 80 --n-null 2 --workers 1   (prueba)
Requiere: oos_acciones_ohlcv.pkl, turtle_features_ohlcv.pkl, etiquetado_turtle.csv
Guarda: rule_mining_sobrevivientes.csv, rule_mining_nulos.csv
"""

import os

# Un solo hilo de BLAS por proceso: evita el error "OpenBLAS: Memory allocation failed" al usar varios procesos en Windows.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent

COSTO = 0.001
TRAIN_A, TRAIN_B = np.datetime64("2021-01-01"), np.datetime64("2024-10-01")   # TRAIN: [A, B)
TEST_FIN = np.datetime64("2021-01-01")                                         # TEST: < 2021-01-01
Z_TRAIN, Z_TEST = 2.326, 1.2816
PISO_Y = 0.05
N_MIN_TRAIN, N_MIN_TEST, N_MIN_FWD = 800, 2000, 100
ANIOS_POS, ANIOS_MIN_FILAS, ANIOS_MIN = 0.6, 50, 8
NB = 5            # cuantiles
NAN_BIN = 255


# ------------------------------------------------------------------ variables
def calc_features(h, H):
    c = h["Close"].astype(float)
    o = h["Open"].astype(float) if "Open" in h else c
    hi = h["High"].astype(float) if "High" in h else c
    lo = h["Low"].astype(float) if "Low" in h else c
    v = h["Volume"].astype(float) if "Volume" in h else pd.Series(1.0, index=c.index)
    pc = c.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr20 = tr.ewm(alpha=1 / 20, adjust=False, min_periods=20).mean()
    d = c.diff()
    F = {}
    for n in (3, 5, 10, 20, 60):
        F[f"roc{n}_atr"] = (c - c.shift(n)) / atr14
    for n in (2, 3, 5, 14):
        ag = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
        al = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
        F[f"rsi{n}"] = 100 - 100 / (1 + ag / al)
    for n in (5, 10, 20, 50, 200):
        F[f"dist_sma{n}_atr"] = (c - c.rolling(n).mean()) / atr14
    F["atr_pct"] = atr14 / c * 100
    F["z20"] = (c - c.rolling(20).mean()) / c.rolling(20).std()
    for n in (5, 14):
        ll, hh = lo.rolling(n).min(), hi.rolling(n).max()
        F[f"stoch{n}"] = (c - ll) / (hh - ll)
    F["ibs"] = (c - lo) / (hi - lo)
    up, dn = hi - hi.shift(1), lo.shift(1) - lo
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
    trs = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / trs
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / trs
    dx = (pdi - mdi).abs() / (pdi + mdi) * 100
    F["adx14"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    F["di_diff"] = pdi - mdi
    F["vol_ratio20"] = (v / v.rolling(20).mean()).replace([np.inf, -np.inf], np.nan)
    F["gap_atr"] = (o - pc) / atr14
    F["dist_hh20_atr"] = (c - hi.rolling(20).max().shift(1)) / atr14
    F["dist_hh55_atr"] = (c - hi.rolling(55).max().shift(1)) / atr14
    F["dist_ll20_atr"] = (c - lo.rolling(20).min().shift(1)) / atr14
    F["dist_hh252"] = c / hi.rolling(252).max() - 1
    F["range_atr"] = (hi - lo) / atr14
    F["cvo_atr"] = (c - o) / atr14
    F["er14"] = d.rolling(14).sum().abs() / d.abs().rolling(14).sum()
    chop = 100 * np.log10(tr.rolling(14).sum() / (hi.rolling(14).max() - lo.rolling(14).min())) / np.log10(14)
    F["chop14"] = chop.replace([np.inf, -np.inf], np.nan)
    dwn = (d < 0).astype(float)
    F["down5"] = dwn.rolling(5).sum()
    grp = (dwn == 0).cumsum()
    F["consec_down"] = dwn.groupby(grp).cumsum()
    ml = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    F["macd_hist_atr"] = (ml - ml.ewm(span=9, adjust=False).mean()) / atr14
    F["atr_ratio5_14"] = tr.rolling(5).mean() / atr14
    X = pd.DataFrame(F).replace([np.inf, -np.inf], np.nan)
    y = (c.shift(-H) - c) / (2 * atr20) - COSTO * c / (2 * atr20)
    return X, y.replace([np.inf, -np.inf], np.nan)


def job_features(x):
    t, h, H = x
    h = h[h["Close"].notna()]
    h = h[~h.index.duplicated()]
    if len(h) < 330:
        return t, None
    idx = pd.to_datetime(h.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    h = h.copy()
    h.index = idx.normalize()
    X, y = calc_features(h, H)
    X = X.iloc[260:]
    y = y.iloc[260:]
    return t, (X.index.values, X.values.astype(np.float32), y.values.astype(np.float32), list(X.columns))


def construir(ohlcv, H, workers):
    tareas = [(t, h, H) for t, h in ohlcv.items()]
    res = None
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(job_features, tareas, chunksize=2))
        except Exception as e:   # memoria insuficiente en algun proceso: se reintenta en serie
            print(f"  AVISO: fallo el calculo en paralelo ({type(e).__name__}); se reintenta en un solo proceso (mas lento, ~5-8 min)...")
            res = None
    if res is None:
        res = [job_features(x) for x in tareas]
    res = [(t, r) for t, r in res if r is not None]
    names = res[0][1][3]
    fechas = np.concatenate([r[0] for t, r in res])
    X = np.concatenate([r[1] for t, r in res])
    y = np.concatenate([r[2] for t, r in res])
    tick = np.concatenate([np.full(len(r[0]), i, dtype=np.int32) for i, (t, r) in enumerate(res)])
    tickers = [t for t, r in res]
    return tickers, names, fechas, X, y, tick


# ------------------------------------------------------------------ estadistica de grupos
def group_stats(code, ngroups, wk, K, e, y):
    ok = code < NAN_BIN
    cc = code[ok].astype(np.int64) * K + wk[ok]
    sz = ngroups * K
    n = np.bincount(cc, minlength=sz).reshape(ngroups, K).astype(float)
    S = np.bincount(cc, weights=e[ok], minlength=sz).reshape(ngroups, K)
    Sy = np.bincount(cc, weights=y[ok], minlength=sz).reshape(ngroups, K)
    N = n.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        me = S.sum(1) / N
        my = Sy.sum(1) / N
        se = np.sqrt(((S - n * me[:, None]) ** 2).sum(1)) / N
        z = me / se
    return N, me, my, z


def excess(y, tick, ntick):
    ok = np.isfinite(y)
    cnt = np.bincount(tick[ok], minlength=ntick)
    sm = np.bincount(tick[ok], weights=y[ok], minlength=ntick)
    mu = np.where(cnt > 0, sm / np.maximum(cnt, 1), 0.0)
    return np.where(ok, y - mu[tick], np.nan)


def rank_corr_prune(Xs, orden, umbral=0.90):
    R = np.apply_along_axis(lambda c: pd.Series(c).rank().values, 0, Xs)
    C = np.corrcoef(R, rowvar=False)
    keep = []
    for f in orden:
        if all(abs(C[f, k]) < umbral for k in keep):
            keep.append(f)
    return keep


# ------------------------------------------------------------------ pipeline completo (real o nulo)
def pipeline(ctx, y, k_features, verbose=False):
    B, tick, didx, wk_all, anio, ntick = ctx["B"], ctx["tick"], ctx["didx"], ctx["wk"], ctx["anio"], ctx["ntick"]
    per = ctx["per"]
    fin = np.isfinite(y)
    idx = {k: np.flatnonzero(per[k] & fin) for k in ("tr", "te", "fw")}
    out = {}
    E = {}
    for k in idx:
        yy = np.where(per[k] & fin, y, np.nan)
        E[k] = excess(yy, tick, ntick)
    # --- TRAIN: semana -> cluster
    i_tr = idx["tr"]
    wk_tr = wk_all[i_tr] - wk_all[i_tr].min()
    K_tr = int(wk_tr.max()) + 1
    e_tr, y_tr = E["tr"][i_tr], y[i_tr]
    nf = B.shape[1]
    cols_tr = [np.ascontiguousarray(B[i_tr, f]) for f in range(nf)]
    # variables solas
    util = np.full(nf, -np.inf)
    n_reglas = 0
    for f in range(nf):
        N, me, my, z = group_stats(cols_tr[f], NB, wk_tr, K_tr, e_tr, y_tr)
        ok = (N >= N_MIN_TRAIN) & np.isfinite(z)
        n_reglas += NB
        if ok.any():
            util[f] = np.max(z[ok])
    orden = [f for f in np.argsort(-util) if np.isfinite(util[f])]
    sub = np.random.default_rng(0).choice(len(i_tr), size=min(150000, len(i_tr)), replace=False)
    Xs = ctx["Xraw"][i_tr[sub]]
    Xs = np.where(np.isfinite(Xs), Xs, np.nanmedian(Xs, axis=0))
    keep = rank_corr_prune(Xs, orden)[:k_features]
    # reglas: singles y pares entre las elegidas
    cand = []
    for f in keep:
        N, me, my, z = group_stats(cols_tr[f], NB, wk_tr, K_tr, e_tr, y_tr)
        for b in range(NB):
            if N[b] >= N_MIN_TRAIN and z[b] >= Z_TRAIN and my[b] >= PISO_Y:
                cand.append((f, b, -1, -1, N[b], z[b], my[b]))
    for a in range(len(keep)):
        for bb in range(a + 1, len(keep)):
            f1, f2 = keep[a], keep[bb]
            c1, c2 = cols_tr[f1], cols_tr[f2]
            code = np.where((c1 < NAN_BIN) & (c2 < NAN_BIN), c1.astype(np.int16) * NB + c2, NAN_BIN).astype(np.int16)
            N, me, my, z = group_stats(code, NB * NB, wk_tr, K_tr, e_tr, y_tr)
            n_reglas += NB * NB
            ok = (N >= N_MIN_TRAIN) & (z >= Z_TRAIN) & (my >= PISO_Y)
            for g in np.flatnonzero(ok):
                cand.append((f1, g // NB, f2, g % NB, N[g], z[g], my[g]))
    out["reglas_probadas"] = n_reglas
    out["pasa_train"] = len(cand)
    if not cand:
        out.update(pasa_test=0, pasa_anios=0, pasa_fwd=0, independientes=0, sobrevivientes=[])
        return out
    # --- TEST
    i_te = idx["te"]
    wk_te = wk_all[i_te] - wk_all[i_te].min()
    K_te = int(wk_te.max()) + 1
    e_te, y_te, an_te = E["te"][i_te], y[i_te], anio[i_te]
    usados = sorted({c[0] for c in cand} | {c[2] for c in cand if c[2] >= 0})
    cols_te = {f: np.ascontiguousarray(B[i_te, f]) for f in usados}
    i_fw = idx["fw"]
    wk_fw = wk_all[i_fw] - wk_all[i_fw].min()
    K_fw = int(wk_fw.max()) + 1 if len(i_fw) else 1
    e_fw, y_fw = E["fw"][i_fw], y[i_fw]
    cols_fw = {f: np.ascontiguousarray(B[i_fw, f]) for f in usados}
    pas_te, pas_an, surv = 0, 0, []
    for (f1, b1, f2, b2, ntr, ztr, mytr) in cand:
        m = cols_te[f1] == b1
        if f2 >= 0:
            m &= cols_te[f2] == b2
        n = int(m.sum())
        if n < N_MIN_TEST:
            continue
        ee, yy = e_te[m], y_te[m]
        c_ = np.bincount(wk_te[m], minlength=K_te).astype(float)
        S = np.bincount(wk_te[m], weights=ee, minlength=K_te)
        me = ee.mean()
        z = me / (np.sqrt(((S - c_ * me) ** 2).sum()) / n)
        if not (z >= Z_TEST and yy.mean() >= PISO_Y):
            continue
        pas_te += 1
        a_ = an_te[m]
        yrs = np.unique(a_)
        pos = tot = 0
        for yr in yrs:
            mm = a_ == yr
            if mm.sum() >= ANIOS_MIN_FILAS:
                tot += 1
                pos += ee[mm].mean() > 0
        if tot < ANIOS_MIN or pos / tot < ANIOS_POS:
            continue
        pas_an += 1
        mf = cols_fw[f1] == b1
        if f2 >= 0:
            mf &= cols_fw[f2] == b2
        nf_ = int(mf.sum())
        if nf_ < N_MIN_FWD or not (e_fw[mf].mean() > 0 and y_fw[mf].mean() > 0):
            continue
        surv.append({"f1": f1, "b1": b1, "f2": f2, "b2": b2, "n_train": int(ntr), "z_train": ztr, "R_train": mytr,
                     "n_test": n, "z_test": z, "R_test": float(yy.mean()), "anios_pos": f"{pos}/{tot}",
                     "n_fwd": nf_, "R_fwd": float(y_fw[mf].mean()), "exc_fwd": float(e_fw[mf].mean())})
    out.update(pasa_test=pas_te, pasa_anios=pas_an, pasa_fwd=len(surv))
    # --- independientes (Jaccard sobre señales de TRAIN)
    surv.sort(key=lambda s: -s["z_test"])
    masks, keep_s = [], []
    for s in surv:
        m = cols_tr[s["f1"]] == s["b1"]
        if s["f2"] >= 0:
            m = m & (cols_tr[s["f2"]] == s["b2"])
        if any((m & mk).sum() / max((m | mk).sum(), 1) > 0.5 for mk in masks):
            continue
        masks.append(m)
        keep_s.append(s)
    out["independientes"] = len(keep_s)
    out["sobrevivientes"] = surv
    out["independientes_lista"] = keep_s
    return out


def describir(s, nombres, edges):
    def cond(f, b):
        lo = "-inf" if b == 0 else f"{edges[f][b - 1]:.3g}"
        hi = "+inf" if b == NB - 1 else f"{edges[f][b]:.3g}"
        return f"{nombres[f]} en [{lo}, {hi})"
    return cond(s["f1"], s["b1"]) + ("" if s["f2"] < 0 else " Y " + cond(s["f2"], s["b2"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ohlcv", default=str(CARPETA / "oos_acciones_ohlcv.pkl"))
    ap.add_argument("--watchlist", default=str(CARPETA / "turtle_features_ohlcv.pkl"))
    ap.add_argument("--etiquetado", default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--particion", choices=["invertida", "normal"], default="invertida")
    ap.add_argument("--horizonte", type=int, default=5)
    ap.add_argument("--k-features", type=int, default=24)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--workers", type=int, default=min(max((os.cpu_count() or 2) - 1, 1), 4))
    ap.add_argument("--max-tickers", type=int, default=None)
    args = ap.parse_args()

    ohlcv = pickle.load(open(args.ohlcv, "rb"))
    if args.max_tickers:
        ohlcv = dict(list(ohlcv.items())[:args.max_tickers])
    t0 = time.time()
    print(f"Calculando variables y objetivo (H={args.horizonte}) en {len(ohlcv)} tickers...")
    tickers, names, fechas, X, y, tick = construir(ohlcv, args.horizonte, args.workers)
    del ohlcv
    print(f"  {len(fechas):,} filas x {len(names)} variables ({time.time() - t0:.0f}s)")
    fin = np.isfinite(y)
    global ANIOS_MIN
    if args.particion == "invertida":
        per = {"tr": (fechas >= TRAIN_A) & (fechas < TRAIN_B), "te": fechas < TEST_FIN, "fw": fechas >= TRAIN_B}
    else:   # NORMAL (clasica ~70/30): TRAIN antiguo y largo 2000-2016, TEST reciente 2017-sep 2024, mismo FORWARD
        per = {"tr": fechas < np.datetime64("2017-01-01"),
               "te": (fechas >= np.datetime64("2017-01-01")) & (fechas < TRAIN_B), "fw": fechas >= TRAIN_B}
        ANIOS_MIN = 6
    print(f"Particion {args.particion.upper()}")
    for k in per:
        print(f"  {k.upper()}: {int((per[k] & fin).sum()):,} filas con objetivo")
    # cuantiles SOLO con TRAIN
    edges = []
    B = np.full(X.shape, NAN_BIN, dtype=np.uint8)
    for f in range(X.shape[1]):
        xt = X[per["tr"] & fin, f]
        e_ = np.nanquantile(xt, np.linspace(0, 1, NB + 1)[1:-1])
        edges.append(e_)
        ok = np.isfinite(X[:, f])
        B[ok, f] = np.searchsorted(e_, X[ok, f], side="right").astype(np.uint8)
    cal = np.unique(fechas)
    didx = np.searchsorted(cal, fechas)
    semanas = pd.Series(pd.DatetimeIndex(cal).to_period("W").astype(str))
    wk_cal = pd.factorize(semanas)[0]
    ctx = {"B": B, "Xraw": X, "tick": tick, "didx": didx, "wk": wk_cal[didx].astype(np.int64),
           "anio": pd.DatetimeIndex(fechas).year.values, "ntick": len(tickers), "per": per}

    print("\n" + "=" * 100)
    print("REAL: descubrimiento en TRAIN, validacion en TEST, confirmacion en FORWARD")
    print("=" * 100)
    t1 = time.time()
    real = pipeline(ctx, y, args.k_features)
    print(f"  ({time.time() - t1:.0f}s) reglas probadas {real['reglas_probadas']:,} | pasan TRAIN {real['pasa_train']} | pasan TEST {real['pasa_test']} | "
          f"consistencia por años {real['pasa_anios']} | pasan FORWARD {real['pasa_fwd']} | independientes {real['independientes']}")
    surv = real.get("independientes_lista", [])
    if surv:
        print("\nReglas independientes que sobreviven (ordenadas por z en TEST):")
        filas = []
        for s in surv:
            filas.append({"regla": describir(s, names, edges), "n_tr": s["n_train"], "R_tr": round(s["R_train"], 3), "z_tr": round(s["z_train"], 1),
                          "n_te": s["n_test"], "R_te": round(s["R_test"], 3), "z_te": round(s["z_test"], 1), "años+": s["anios_pos"],
                          "n_fw": s["n_fwd"], "R_fw": round(s["R_fwd"], 3)})
        df = pd.DataFrame(filas)
        with pd.option_context("display.max_colwidth", 90, "display.width", 250):
            print(df.head(25).to_string(index=False))
        df.to_csv(CARPETA / f"rule_mining_sobrevivientes_{args.particion}.csv", index=False)

    # control: RSI(2) en el quintil mas bajo (sanity)
    if "rsi2" in names:
        f = names.index("rsi2")
        for k in ("tr", "te", "fw"):
            m = per[k] & fin & (B[:, f] == 0)
            ee = excess(np.where(per[k] & fin, y, np.nan), tick, len(tickers))[m]
            print(f"  Control RSI2 en el quintil mas bajo, {k.upper()}: n={int(m.sum()):,} R neto {y[m].mean():+.3f} exceso {np.nanmean(ee):+.3f}")

    # --- nulos
    nulos = []
    if args.n_null > 0:
        print("\n" + "=" * 100)
        print(f"NULOS: {args.n_null} repeticiones con el objetivo desplazado en el tiempo (misma desplazamiento para todos los tickers)")
        print("=" * 100)
        D = len(cal)
        Y = np.full((D, len(tickers)), np.nan, dtype=np.float32)
        Y[didx, tick] = y
        rng = np.random.default_rng(123)
        for r in range(args.n_null):
            off = int(rng.integers(500, D - 500))
            yn = np.roll(Y, off, axis=0)[didx, tick]
            t1 = time.time()
            o = pipeline(ctx, yn, args.k_features)
            nulos.append({"rep": r, "desplazamiento": off, "pasa_train": o["pasa_train"], "pasa_test": o["pasa_test"], "pasa_anios": o["pasa_anios"],
                          "pasa_fwd": o["pasa_fwd"], "independientes": o["independientes"]})
            print(f"  nulo {r + 1}/{args.n_null} ({time.time() - t1:.0f}s): TRAIN {o['pasa_train']} | TEST {o['pasa_test']} | años {o['pasa_anios']} | "
                  f"FORWARD {o['pasa_fwd']} | independientes {o['independientes']}")
        N = pd.DataFrame(nulos)
        N.to_csv(CARPETA / f"rule_mining_nulos_{args.particion}.csv", index=False)

    print("\n" + "=" * 100)
    print("COMPARACION REAL vs NULOS (cuantas reglas sobreviven cada etapa)")
    print("=" * 100)
    fila = {"REAL": [real["pasa_train"], real["pasa_test"], real["pasa_anios"], real["pasa_fwd"], real["independientes"]]}
    if nulos:
        N = pd.DataFrame(nulos)
        fila["nulo media"] = [round(N[c].mean(), 1) for c in ("pasa_train", "pasa_test", "pasa_anios", "pasa_fwd", "independientes")]
        fila["nulo max"] = [int(N[c].max()) for c in ("pasa_train", "pasa_test", "pasa_anios", "pasa_fwd", "independientes")]
    print(pd.DataFrame(fila, index=["TRAIN", "TEST", "años", "FORWARD", "independientes"]).to_string())

    # --- control externo: watchlist
    ok_wl = None
    if surv and Path(args.watchlist).exists():
        wl = pickle.load(open(args.watchlist, "rb"))
        et = pd.read_csv(args.etiquetado)
        wl = {t: h for t, h in wl.items() if t in set(et["ticker"])}
        if args.max_tickers:
            wl = dict(list(wl.items())[:args.max_tickers])
        tk2, nm2, f2, X2, y2, t2 = construir(wl, args.horizonte, args.workers)
        B2 = np.full(X2.shape, NAN_BIN, dtype=np.uint8)
        for f in range(X2.shape[1]):
            ok = np.isfinite(X2[:, f])
            B2[ok, f] = np.searchsorted(edges[f], X2[ok, f], side="right").astype(np.uint8)
        fin2 = np.isfinite(y2)
        e2 = excess(np.where(fin2, y2, np.nan), t2, len(tk2))
        cal2 = np.unique(f2)
        wk2 = pd.factorize(pd.Series(pd.DatetimeIndex(cal2).to_period("W").astype(str)))[0][np.searchsorted(cal2, f2)]
        K2 = int(wk2.max()) + 1
        print("\n" + "=" * 100)
        print(f"CONTROL EXTERNO: reglas independientes aplicadas a la watchlist ({len(tk2)} tickers, {len(f2):,} filas)")
        print("=" * 100)
        filas, pos = [], 0
        for s in surv:
            m = (B2[:, s["f1"]] == s["b1"]) & fin2
            if s["f2"] >= 0:
                m &= B2[:, s["f2"]] == s["b2"]
            n = int(m.sum())
            if n < 200:
                filas.append({"regla": describir(s, names, edges), "n": n})
                continue
            ee, yy = e2[m], y2[m]
            c_ = np.bincount(wk2[m], minlength=K2).astype(float)
            S = np.bincount(wk2[m], weights=ee, minlength=K2)
            z = ee.mean() / (np.sqrt(((S - c_ * ee.mean()) ** 2).sum()) / n)
            pos += (yy.mean() > 0) and (ee.mean() > 0)
            filas.append({"regla": describir(s, names, edges), "n": n, "R_neto": round(yy.mean(), 3), "exceso": round(ee.mean(), 3), "z": round(z, 1)})
        with pd.option_context("display.max_colwidth", 90, "display.width", 250):
            print(pd.DataFrame(filas).head(25).to_string(index=False))
        ok_wl = pos / len(surv) >= 0.6
        print(f"  {pos} de {len(surv)} reglas con R neto > 0 y exceso > 0 en la watchlist ({pos / len(surv) * 100:.0f}%)")

    print("\n" + "=" * 100)
    print("VEREDICTO del prototipo de mineria de reglas")
    print("=" * 100)
    if nulos:
        N = pd.DataFrame(nulos)
        p = (1 + int((N["independientes"] >= real["independientes"]).sum())) / (1 + len(N))
        supera = real["independientes"] > 0 and p <= 0.05
        if len(N) < 19:
            print(f"  AVISO: con {len(N)} nulos el p minimo posible es {1 / (1 + len(N)):.3f} (> 0.05); usar --n-null 19 o mas para un veredicto.")
        print(f"  Reglas independientes reales {real['independientes']} vs maximo de los nulos {int(N['independientes'].max())} (p = {p:.3f}): "
              f"{'SUPERA el azar de la mineria' if supera else 'NO supera el azar de la mineria'}")
        if ok_wl is not None:
            print(f"  Control externo (>= 60% de las reglas positivas en la watchlist): {'SI' if ok_wl else 'NO'}")
        print("  -> " + ("HAY EVIDENCIA: pasar a simular las reglas con salidas, stop y cartera." if (supera and (ok_wl in (True, None))) else
                         "NO hay evidencia de reglas que superen lo que la mineria encuentra por azar."))
    else:
        print("  Sin nulos no se puede corregir por multiplicidad: el resultado NO es concluyente.")
    print("Recordatorio: universo de sobrevivientes (S&P 500/400 actuales); reglas en bruto sin stop; objetivo fijo a 5 ruedas; "
          "umbrales fijados antes de correr; suma a las pruebas multiples.")


if __name__ == "__main__":
    main()
