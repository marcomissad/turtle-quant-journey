#!/usr/bin/env python3
"""
Estudio de features ex-ante del Turtle -- Wall Street Radar
============================================================

Pregunta: ¿hay alguna caracteristica CONOCIDA AL CIERRE DEL DIA DE LA ENTRADA
que separe los trades buenos de los malos? Si ninguna lo hace, ML tampoco va a
rescatar nada; si alguna lo hace, vale la pena priorizar por ella (o un modelo
simple despues).

DISEÑO (para no engañarnos):
  - Features calculadas SOLO con datos hasta el cierre de la fecha de entrada.
  - Todo lo que se "aprende" (direccion de cada feature) se decide SOLO con
    TRAIN (2016-11 -> 2022-05). TEST (2022-05 -> 2026-10) se mira despues y solo
    confirma o desmiente. Un efecto que aparece en TRAIN y desaparece en TEST es
    ruido.
  - Resultado = r_combinado del backtest validado.

PARTE 1  Por feature: R medio por quintil en TRAIN y en TEST, y correlacion de
         Spearman con R en ambos periodos. Buena señal = mismo signo y monotonia
         en los dos.
PARTE 2  Para cada feature, la cartera ($36,000, riesgo 0.5%, 30 posiciones,
         costo 0.10%, igual que el mejor caso anterior) priorizando las señales
         de ese dia por la feature (direccion fijada por TRAIN). Se reporta
         sobre todo el periodo y SOLO en TEST (cartera nueva empezando en TEST).
         Referencia: prioridad por menor riesgo % (la actual) y orden aleatorio.

Features:
  riesgo_pct     riesgo_inicial / precio (distancia al stop)
  fuerza_rup     (cierre - maximo previo N dias) / ATR20  (cuanto rompio)
  rvol           volumen del dia / media 50 dias
  adx            ADX 14 (Wilder)
  dist_ema200    cierre / EMA200 - 1
  mom63          retorno 63 dias
  dist_max52     cierre / maximo 252 dias - 1 (0 = en maximos)
  atr_pct        ATR20 / cierre
  cierre_rango   (cierre - minimo) / (maximo - minimo) del dia
  rs_spy63       retorno 63d de la accion - retorno 63d de SPY

Uso:
    python turtle_features.py
    python turtle_features.py --tickers NVDA,MSFT       (prueba rapida)
    python turtle_features.py --capital 36000 --riesgo 0.5 --max-pos 30 --costo 0.10

Requiere: yfinance, pandas, numpy y portafolio_turtle.py en la misma carpeta.
Guarda: turtle_features.csv, turtle_features_resumen.csv, turtle_features_priorizacion.csv
"""

import argparse
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import portafolio_turtle as pt

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent
CACHE = CARPETA / "turtle_features_ohlcv.pkl"
CANAL_ENTRADA = {"S1": 20, "S2": 55}
FEATURES = ["riesgo_pct", "fuerza_rup", "rvol", "adx", "dist_ema200", "mom63", "dist_max52",
            "atr_pct", "cierre_rango", "rs_spy63"]


def _bajar(t):
    h = yf.Ticker(t).history(period="max", auto_adjust=True)
    h = h[["Open", "High", "Low", "Close", "Volume"]].dropna()
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    return t, h


def cargar_ohlcv(tickers, refrescar=False):
    tickers = sorted(set(tickers) | {"SPY"})
    cache = {}
    if CACHE.exists() and not refrescar:
        try:
            cache = pickle.load(open(CACHE, "rb"))
        except Exception:
            cache = {}
    faltan = [t for t in tickers if t not in cache]
    if faltan:
        print(f"Descargando OHLCV de {len(faltan)} tickers...")
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f in as_completed([ex.submit(_bajar, t) for t in faltan]):
                try:
                    t, h = f.result()
                    if len(h):
                        cache[t] = h
                except Exception as e:
                    print("  error:", e)
        try:
            pickle.dump(cache, open(CACHE, "wb"))
        except Exception:
            pass
    return cache


def _wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def features_ticker(h, spy_ret63):
    c, hi, lo, v = h["Close"], h["High"], h["Low"], h["Volume"]
    pc = c.shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    atr20 = _wilder(tr, 20)
    up, dn = hi.diff(), -lo.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    atr14 = _wilder(tr, 14)
    pdi, mdi = 100 * _wilder(pdm, 14) / atr14, 100 * _wilder(mdm, 14) / atr14
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    f = pd.DataFrame(index=h.index)
    f["atr20"] = atr20
    f["max20_prev"] = hi.rolling(20).max().shift(1)
    f["max55_prev"] = hi.rolling(55).max().shift(1)
    f["rvol"] = v / v.rolling(50).mean().shift(1)
    f["adx"] = _wilder(dx, 14)
    f["dist_ema200"] = c / c.ewm(span=200, adjust=False).mean() - 1
    f["mom63"] = c / c.shift(63) - 1
    f["dist_max52"] = c / hi.rolling(252, min_periods=120).max() - 1
    f["atr_pct"] = atr20 / c
    f["cierre_rango"] = ((c - lo) / (hi - lo).replace(0, np.nan))
    f["rs_spy63"] = f["mom63"] - spy_ret63.reindex(h.index).ffill()
    f["close"] = c
    return f


def construir(trades, ohlcv):
    spy = ohlcv["SPY"]["Close"]
    spy_ret63 = spy / spy.shift(63) - 1
    cache_f = {}
    filas = []
    for i, r in trades.iterrows():
        t = r["ticker"]
        if t not in ohlcv:
            continue
        if t not in cache_f:
            cache_f[t] = features_ticker(ohlcv[t], spy_ret63)
        F = cache_f[t]
        d = r["fecha_entrada"]
        if d not in F.index:
            continue
        x = F.loc[d]
        canal = x["max20_prev"] if r["sistema"] == "S1" else x["max55_prev"]
        filas.append({"idx": i, "riesgo_pct": r["riesgo_inicial"] / r["precio_entrada"],
                      "fuerza_rup": (r["precio_entrada"] - canal) / x["atr20"] if x["atr20"] > 0 else np.nan,
                      **{k: x[k] for k in ["rvol", "adx", "dist_ema200", "mom63", "dist_max52", "atr_pct",
                                            "cierre_rango", "rs_spy63"]}})
    return pd.DataFrame(filas).set_index("idx")


# ----------------------------------------------------------------------------
def parte1(d):
    print("\n" + "=" * 100)
    print("PARTE 1 -- R medio por quintil de cada feature (Q1 = valores mas bajos, Q5 = mas altos)")
    print("Los cortes de quintil se calculan en TRAIN y se aplican igual a TEST.")
    print("=" * 100)
    tr, te = d[d["periodo"] == "TRAIN"], d[d["periodo"] == "TEST"]
    filas, signos = [], {}
    for f in FEATURES:
        x = tr[[f, "r_combinado"]].dropna()
        if len(x) < 200:
            continue
        cortes = np.unique(np.quantile(x[f], [0, .2, .4, .6, .8, 1]))
        if len(cortes) < 6:
            continue
        cortes[0], cortes[-1] = -np.inf, np.inf
        qtr = pd.cut(tr[f], cortes, labels=False)
        qte = pd.cut(te[f], cortes, labels=False)
        mt = tr.groupby(qtr)["r_combinado"].mean()
        me = te.groupby(qte)["r_combinado"].mean()
        rho_tr = tr[[f, "r_combinado"]].dropna().corr(method="spearman").iloc[0, 1]
        rho_te = te[[f, "r_combinado"]].dropna().corr(method="spearman").iloc[0, 1]
        signos[f] = 1 if rho_tr >= 0 else -1
        mismo = np.sign(rho_tr) == np.sign(rho_te)
        filas.append({"feature": f, "rho_TRAIN": round(rho_tr, 3), "rho_TEST": round(rho_te, 3),
                      "mismo_signo": "si" if mismo else "NO",
                      **{f"TR_Q{q+1}": round(mt.get(q, np.nan), 2) for q in range(5)},
                      **{f"TE_Q{q+1}": round(me.get(q, np.nan), 2) for q in range(5)}})
    res = pd.DataFrame(filas)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(res.to_string(index=False))
    print("\nBuena señal: rho con el mismo signo en TRAIN y TEST, |rho| > 0.05 y quintiles R subiendo de Q1 a Q5 "
          "(o bajando) en AMBOS bloques.")
    return res, signos


def parte2(trades, d, signos, P, calendario, args):
    print("\n" + "=" * 100)
    print(f"PARTE 2 -- Cartera con prioridad por feature (capital {args.capital:,.0f}, riesgo {args.riesgo}%, "
          f"max {args.max_pos} pos, costo {args.costo}%)")
    print("=" * 100)
    filas = []

    def correr(nombre, prio, tr_sub, cal_sub):
        eq, cerr, info = pt.simular(tr_sub, P, cal_sub, args.capital, args.riesgo, args.max_pos, args.costo,
                                    prioridad=prio)
        m = pt.metricas(eq, args.capital)
        return {"prioridad": nombre, "capital_final": round(m["final"]), "CAGR_%": round(m["cagr_pct"], 1),
                "maxDD_%": round(m["max_dd_pct"], 1), "Sharpe": round(m["sharpe"], 2),
                "Calmar": round(m["calmar"], 2), "trades": len(cerr)}

    corte = d.loc[d["periodo"] == "TEST", "fecha_entrada"].min()
    tr_test = trades[trades["fecha_entrada"] >= corte].copy()
    cal_test = calendario[calendario >= corte]
    rng = np.random.default_rng(0)

    opciones = [("riesgo_pct ASC (actual)", None)]
    opciones.append(("aleatorio (semilla 0)", pd.Series(rng.random(len(trades)), index=trades.index).to_dict()))
    for f, s in signos.items():
        if f in d.columns:
            v = (d[f] * s).fillna(-1e18)
            opciones.append((f"{f} {'ALTO' if s > 0 else 'BAJO'} primero", v.to_dict()))

    for nombre, prio in opciones:
        a = correr(nombre, prio, trades, calendario)
        b = correr(nombre, prio, tr_test, cal_test)
        filas.append({"prioridad": nombre,
                      "TODO_final": a["capital_final"], "TODO_CAGR_%": a["CAGR_%"], "TODO_DD_%": a["maxDD_%"],
                      "TODO_Sharpe": a["Sharpe"], "TODO_Calmar": a["Calmar"],
                      "TEST_final": b["capital_final"], "TEST_CAGR_%": b["CAGR_%"], "TEST_DD_%": b["maxDD_%"],
                      "TEST_Sharpe": b["Sharpe"], "TEST_Calmar": b["Calmar"]})
        print(f"  listo: {nombre}")
    res = pd.DataFrame(filas)
    print()
    print(res.to_string(index=False))
    print("\nLectura: una feature sirve si mejora Calmar/Sharpe frente a 'riesgo_pct ASC' y 'aleatorio' tanto en "
          "TODO como en TEST. Si solo mejora en TODO (que incluye TRAIN, donde se eligio el signo) no cuenta.")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--capital", type=float, default=36000.0)
    ap.add_argument("--riesgo", type=float, default=0.5)
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--costo", type=float, default=0.10)
    ap.add_argument("--tickers", default=None)
    ap.add_argument("--refrescar", action="store_true")
    ap.add_argument("--sin-cartera", action="store_true", help="solo la parte 1")
    args = ap.parse_args()

    filtro = [t.strip().upper() for t in args.tickers.split(",")] if args.tickers else None
    trades = pt.cargar_trades(args.trades, filtro)
    per = pd.read_csv(args.trades)[["ticker", "sistema", "fecha_entrada", "periodo", "regimen4"]]
    per["fecha_entrada"] = pd.to_datetime(per["fecha_entrada"])
    trades = trades.merge(per.drop_duplicates(["ticker", "sistema", "fecha_entrada"]),
                          on=["ticker", "sistema", "fecha_entrada"], how="left", suffixes=("", "_p"))
    if "periodo" not in trades.columns:
        raise SystemExit("etiquetado_turtle.csv no trae la columna 'periodo'")

    ohlcv = cargar_ohlcv(trades["ticker"].unique(), args.refrescar)
    print("Calculando features...")
    F = construir(trades, ohlcv)
    d = trades.join(F, how="inner").dropna(subset=["r_combinado"])
    print(f"Trades con features: {len(d)} de {len(trades)}")
    d.to_csv(CARPETA / "turtle_features.csv", index=False)

    res1, signos = parte1(d)
    res1.to_csv(CARPETA / "turtle_features_resumen.csv", index=False)
    if args.sin_cartera:
        return

    inicio = (trades["fecha_entrada"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    precios = pt.cargar_precios(trades["ticker"].unique(), inicio)
    spy = precios["SPY"]
    calendario = spy.index[spy.index >= trades["fecha_entrada"].min()]
    P = pd.DataFrame({t: s for t, s in precios.items() if t in set(trades["ticker"])}).reindex(calendario).ffill()
    trades = trades[trades["ticker"].isin(P.columns)].copy()
    d2 = trades.join(F, how="left")
    res2 = parte2(trades, d2, signos, P, calendario, args)
    res2.to_csv(CARPETA / "turtle_features_priorizacion.csv", index=False)
    print("\nGuardado: turtle_features.csv, turtle_features_resumen.csv, turtle_features_priorizacion.csv")
    print("Recordatorio: sesgo de supervivencia; compara entre prioridades, no mires el nivel absoluto.")


if __name__ == "__main__":
    main()
