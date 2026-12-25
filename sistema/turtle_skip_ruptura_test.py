#!/usr/bin/env python3
"""
Skip de S1: regla actual contra "saltar toda la ruptura". No modifica ningun script existente.

ACTUAL    : backtest_turtle_hibrido tal como esta. Tras una ganadora descarta UN dia de señal;
            si al dia siguiente el cierre sigue sobre el canal, entra.
CORREGIDA : la ruptura omitida se sigue como operacion ficticia (mismas reglas de salida).
            No hay otra señal S1 en ese ticker hasta que habria salido, y su resultado
            (ganadora o no) decide si se salta la siguiente. S2 no cambia.

CRITERIO, fijado antes de ver resultados (25/12/2026). Se cambia la regla solo si:
  C1. Calmar CORREGIDA > ACTUAL en TRAIN y tambien en TEST, y
  C2. el intervalo 95% de la diferencia de retorno mensual (CORREGIDA - ACTUAL, periodo completo,
      bootstrap pareado en bloques de 6 meses) queda entero sobre 0.
En cualquier otro caso se queda como esta.

Cartera: 36,000, riesgo 0.5%, 30 posiciones, costo 0.10%, prioridad ALTA_VOL.
Limite: watchlist con sesgo de supervivencia; sirve para comparar, no para proyectar rentabilidad.

Uso (en la carpeta Sectores):  python turtle_skip_ruptura_test.py
Guarda: skip_ruptura_trades_actual.csv, skip_ruptura_trades_corregida.csv
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_turtle_hibrido as bt
import portafolio_turtle as pt
from turtle_skip_test import wilder_atr_pct

AQUI = Path(__file__).resolve().parent
CAPITAL, RIESGO, MAX_POS, COSTO = 36000.0, 0.5, 30, 0.10


def s1_corregida(ticker, hist):
    """Trades S1 tomados cuando la ruptura omitida se sigue completa como ficticia."""
    close, high, low = hist["Close"], hist["High"], hist["Low"]
    trades, libre_desde, saltar = [], None, False
    for fecha, direccion in bt._encontrar_señales(close, high, low, bt.SISTEMAS_ENTRADA["S1"]):
        if direccion != "ALCISTA" or (libre_desde is not None and fecha <= libre_desde):
            continue
        entrada = close.loc[fecha]
        r = bt.simular_gestion(hist, fecha, entrada, sistema="S1")
        if "error" in r:
            continue
        cerrada = r["fecha_salida"] is not None
        r_comb = None
        if cerrada:
            rem = (r["precio_salida"] - entrada) / r["riesgo_inicial"]
            r_comb = 0.5 * bt.TARGET_PARCIAL_MULT_RIESGO + 0.5 * rem if r["parcial_tomado"] else rem
        if not saltar:
            trades.append({
                "ticker": ticker, "sistema": "S1", "direccion": direccion,
                "fecha_entrada": fecha.date(), "precio_entrada": round(entrada, 2),
                "riesgo_inicial": r["riesgo_inicial"], "parcial_tomado": r["parcial_tomado"],
                "fecha_parcial": r["fecha_parcial"], "fecha_salida": r["fecha_salida"],
                "precio_salida": r["precio_salida"],
                "r_combinado": None if r_comb is None else round(r_comb, 2),
                "abierta_al_final": not cerrada,
            })
        if not cerrada:
            break
        saltar = r_comb > 0
        libre_desde = pd.Timestamp(r["fecha_salida"])
        if fecha.tz is not None:
            libre_desde = libre_desde.tz_localize(fecha.tz)
    return trades


def bootstrap_bloques(dif, bloque=6, reps=5000, semilla=0):
    v = np.asarray(dif, dtype=float)
    bloque = min(bloque, len(v))
    rng = np.random.default_rng(semilla)
    n_b = int(np.ceil(len(v) / bloque))
    ini = rng.integers(0, len(v) - bloque + 1, (reps, n_b))
    idx = (ini[:, :, None] + np.arange(bloque)).reshape(reps, -1)[:, :len(v)]
    return np.percentile(v[idx].mean(axis=1), [2.5, 97.5])


def main():
    ohlcv = pickle.load(open(AQUI / "turtle_features_ohlcv.pkl", "rb"))
    et = pd.read_csv(AQUI / "etiquetado_turtle.csv", parse_dates=["fecha_entrada"])
    tickers = [t for t in sorted(set(et["ticker"])) if t in ohlcv]
    corte = et.loc[et["periodo"] == "TEST", "fecha_entrada"].min()
    ini = max(h.index[-1] for h in ohlcv.values()) - pd.DateOffset(years=10)

    print(f"Regenerando trades de {len(tickers)} tickers (unos minutos)...")
    res = {"actual": [], "corregida": []}
    for n, t in enumerate(tickers, 1):
        h = ohlcv[t][ohlcv[t].index >= ini]
        if len(h) < 100:
            continue
        bt.APLICAR_REGLA_SKIP_S1 = True
        s2 = bt.backtest_ticker_sistema(t, h, "S2")
        res["actual"] += bt.backtest_ticker_sistema(t, h, "S1") + s2
        res["corregida"] += s1_corregida(t, h) + s2
        if n % 25 == 0:
            print(f"  {n}/{len(tickers)}")

    trades = {}
    for nombre, filas in res.items():
        d = pd.DataFrame(filas)
        d = d[d["r_combinado"].notna() & ~d["abierta_al_final"]]
        ruta = AQUI / f"skip_ruptura_trades_{nombre}.csv"
        d.to_csv(ruta, index=False)
        tr = pt.cargar_trades(str(ruta))
        atr = {t: wilder_atr_pct(ohlcv[t]) for t in set(tr["ticker"])}
        tr["atr_pct"] = [atr[t].get(f, np.nan) for t, f in zip(tr["ticker"], tr["fecha_entrada"])]
        trades[nombre] = tr
        r = d["r_combinado"].astype(float)
        s1 = d[d["sistema"] == "S1"]["r_combinado"].astype(float)
        print(f"\n{nombre.upper():10s} trades={len(r)} (S1={len(s1)})  R medio={r.mean():+.3f}  "
              f"R medio S1={s1.mean():+.3f}  positivas={100 * (r > 0).mean():.1f}%")

    precios = pt.cargar_precios(tickers, (ini - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    spy = precios["SPY"]
    cal = spy.index[spy.index >= min(tr["fecha_entrada"].min() for tr in trades.values())]
    P = pd.DataFrame({t: s for t, s in precios.items() if t in set(tickers)}).reindex(cal).ffill()

    calmar, mensual = {}, {}
    print(f"\nCARTERA (corte TRAIN/TEST: {corte.date()})")
    for ventana in ("TRAIN", "TEST", "TODO"):
        for nombre, tr in trades.items():
            if ventana == "TRAIN":
                t, c = tr[tr["fecha_entrada"] < corte], cal[cal < corte]
            elif ventana == "TEST":
                t, c = tr[tr["fecha_entrada"] >= corte], cal[cal >= corte]
            else:
                t, c = tr, cal
            eq, cerr, _ = pt.simular(t, P, c, CAPITAL, RIESGO, MAX_POS, COSTO,
                                     prioridad=t["atr_pct"].fillna(-1e18).to_dict())
            m = pt.metricas(eq, CAPITAL)
            calmar[ventana, nombre] = m["calmar"]
            if ventana == "TODO":
                mensual[nombre] = eq.resample("ME").last().pct_change().dropna()
            print(f"  {ventana:5s} {nombre:10s} CAGR={m['cagr_pct']:5.1f}%  maxDD={m['max_dd_pct']:6.1f}%  "
                  f"Calmar={m['calmar']:.2f}  trades={len(cerr)}")

    dif = (mensual["corregida"] - mensual["actual"]).dropna()
    lo, hi = bootstrap_bloques(dif)
    c1 = all(calmar[v, "corregida"] > calmar[v, "actual"] for v in ("TRAIN", "TEST"))
    c2 = lo > 0
    print(f"\nDiferencia media mensual: {dif.mean() * 100:+.2f}%  IC95 [{lo * 100:+.2f}%, {hi * 100:+.2f}%]")
    print(f"C1 (Calmar mejora en TRAIN y TEST): {'SI' if c1 else 'NO'}")
    print(f"C2 (intervalo sobre 0): {'SI' if c2 else 'NO'}")
    print("VEREDICTO: " + ("cambiar a la regla corregida" if c1 and c2 else "dejar la regla como esta"))


if __name__ == "__main__":
    main()
