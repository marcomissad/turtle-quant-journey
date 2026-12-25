#!/usr/bin/env python3
"""
Turtle sobre el S&P 500 de CADA FECHA contra SPY. No modifica ningun script existente.

Una accion solo puede entrar el dia en que PERTENECIA al indice (lista historica de github.com/fja05680/sp500).
Para ver cuanto infla usar la lista de hoy, se corre tambien la Turtle con los miembros ACTUALES.

CRITERIO, fijado antes de ver resultados (25/12/2026): la Turtle "supera al S&P" solo si la version CON LISTA
HISTORICA tiene CAGR mayor que SPY y caida maxima igual o menor en LAS DOS ventanas (2016-11 -> hoy y
2000 -> hoy). La version con la lista de hoy no decide.

Cartera: 36,000, riesgo 0.20% y 0.50%, 30 posiciones, costo 0.10%, prioridad ALTA_VOL.

LIMITES: Yahoo no tiene precios de muchas empresas retiradas (se imprime la cobertura), y esas suelen ser las
que peor terminaron, asi que la Turtle todavia sale algo favorecida. Si una serie termina con una posicion
abierta, se cierra al ultimo precio. Un simbolo reutilizado puede traer precios de otra empresa.

Uso (en la carpeta Sectores):  python turtle_sp500_pit_test.py      (la primera vez baja datos, 15-30 min)
Guarda: sp500_historico.csv, sp500_pit_ohlcv.pkl, turtle_sp500_pit_resultados.csv
"""
import io
import os
import pickle
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

import backtest_turtle_hibrido as bt
import portafolio_turtle as pt
from turtle_skip_test import wilder_atr_pct

AQUI = Path(__file__).resolve().parent
URL = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components.csv"
CAPITAL, COSTO, MAX_POS, RIESGOS = 36000.0, 0.10, 30, [0.20, 0.50]
INICIOS = {"2016-2026": pd.Timestamp("2016-11-01"), "2000-2026": pd.Timestamp("2000-01-03")}


def lista_historica():
    ruta = AQUI / "sp500_historico.csv"
    if not ruta.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        ruta.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    d = pd.read_csv(ruta, parse_dates=["date"]).sort_values("date")
    return d["date"].values, [{t.strip().replace(".", "-") for t in s.split(",")} for s in d["tickers"]]


def bajar(t):
    try:
        h = yf.Ticker(t).history(start="1999-01-01", auto_adjust=True)
        h = h[["High", "Low", "Close"]].dropna()
        h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
        h = h[(h["Close"] > 0) & ~h.index.duplicated()]
        if len(h) < 100 or (h["Close"] / h["Close"].shift(1)).max() > 5:   # sin datos o serie rota
            return t, None
        return t, h
    except Exception:
        return t, None


def precios(tickers):
    ruta = AQUI / "sp500_pit_ohlcv.pkl"
    cache = pickle.load(open(ruta, "rb")) if ruta.exists() else {}
    faltan = [t for t in tickers if t not in cache]
    if faltan:
        print(f"Bajando {len(faltan)} acciones...")
        with ThreadPoolExecutor(6) as ex:
            for t, h in ex.map(bajar, faltan):
                if h is not None:
                    cache[t] = h
        pickle.dump(cache, open(ruta, "wb"))
    return {t: cache[t] for t in tickers if t in cache}


def trades_de(x):
    t, h, fin = x
    bt.APLICAR_REGLA_SKIP_S1 = True
    filas = []
    for sis in bt.SISTEMAS_ENTRADA:
        for r in bt.backtest_ticker_sistema(t, h, sis):
            if r["direccion"] != "ALCISTA":
                continue
            f = dict(r)
            f["ticker"], f["sistema"] = t, sis
            # la serie murio con la posicion abierta: se cierra al ultimo precio
            if f.get("fecha_salida") is None and h.index[-1] < fin - pd.Timedelta(days=10):
                f["fecha_salida"], f["precio_salida"] = h.index[-1].date(), float(h["Close"].iloc[-1])
            filas.append(f)
    return filas


def preparar(filas, ohlcv):
    tr = pd.DataFrame(filas)
    for c in ("fecha_entrada", "fecha_parcial", "fecha_salida"):
        tr[c] = pd.to_datetime(tr[c], errors="coerce")
    tr = tr.dropna(subset=["fecha_entrada", "precio_entrada", "riesgo_inicial"])
    tr = tr[tr["riesgo_inicial"] > 0].reset_index(drop=True)
    tr["precio_parcial"] = tr["precio_entrada"] + pt.TARGET_R * tr["riesgo_inicial"]
    tr["riesgo_pct_precio"] = tr["riesgo_inicial"] / tr["precio_entrada"]
    atr = {t: wilder_atr_pct(ohlcv[t]) for t in set(tr["ticker"])}
    tr["atr_pct"] = [atr[t].get(f, np.nan) for t, f in zip(tr["ticker"], tr["fecha_entrada"])]
    return tr


def medir(eq):
    años = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = ((eq.iloc[-1] / CAPITAL) ** (1 / años) - 1) * 100
    dd = (eq / np.maximum(eq.cummax(), CAPITAL) - 1).min() * 100
    return round(cagr, 1), round(dd, 1)


def main():
    fechas, miembros = lista_historica()

    def miembros_en(d):
        i = np.searchsorted(fechas, np.datetime64(d), side="right") - 1
        return miembros[i] if i >= 0 else set()

    desde = min(INICIOS.values())
    primera = max(0, np.searchsorted(fechas, np.datetime64(desde), side="right") - 1)
    todos = sorted(set().union(*miembros[primera:]))
    ohlcv = precios(todos)
    spy = pt._bajar("SPY", "1999-01-01")[1]
    fin = spy.index[-1]

    print(f"Con precios: {len(ohlcv)} de {len(todos)} simbolos que pasaron por el indice")
    for nombre, ini in INICIOS.items():
        dias = spy.index[spy.index >= ini][::21]
        tot = sum(len(miembros_en(d)) for d in dias)
        con = sum(1 for d in dias for t in miembros_en(d)
                  if t in ohlcv and ohlcv[t].index[0] <= d <= ohlcv[t].index[-1])
        print(f"  cobertura {nombre}: {100 * con / tot:.1f}% de los miembros tiene precio")

    print("Calculando operaciones Turtle (varios minutos)...")
    tareas = [(t, h, fin) for t, h in ohlcv.items()]
    with ProcessPoolExecutor(max_workers=max((os.cpu_count() or 2) - 1, 1)) as ex:
        filas = [f for fl in ex.map(trades_de, tareas, chunksize=4) for f in fl]
    tr = preparar(filas, ohlcv)

    hoy = miembros[-1]
    es_miembro = [t in miembros_en(d) for t, d in zip(tr["ticker"], tr["fecha_entrada"])]
    universos = {"lista historica": tr[es_miembro], "lista de HOY (sesgada)": tr[tr["ticker"].isin(hoy)]}

    salida = []
    for vent, ini in INICIOS.items():
        cal = spy.index[spy.index >= ini]
        spy_eq = CAPITAL * spy.reindex(cal) / spy.reindex(cal).iloc[0]
        c, d = medir(spy_eq)
        print(f"\n--- {vent}  ({cal[0].date()} -> {cal[-1].date()}) ---")
        print(f"{'cartera':38s} {'CAGR%':>6s} {'maxDD%':>7s} {'trades':>7s} {'R medio':>8s}")
        print(f"{'SPY':38s} {c:6.1f} {d:7.1f}")
        salida.append(dict(ventana=vent, cartera="SPY", cagr=c, maxdd=d))
        for nombre, u in universos.items():
            t = u[u["fecha_entrada"] >= cal[0]].reset_index(drop=True)
            P = pd.DataFrame({k: ohlcv[k]["Close"] for k in set(t["ticker"])}).reindex(cal).ffill()
            prio = t["atr_pct"].fillna(-1e18).to_dict()
            r_medio = pd.to_numeric(t["r_combinado"], errors="coerce").mean()
            for rk in RIESGOS:
                eq, cerr, _ = pt.simular(t, P, cal, CAPITAL, rk, MAX_POS, COSTO, prioridad=prio)
                c, d = medir(eq)
                n = f"Turtle {rk:.2f}% {nombre}"
                print(f"{n:38s} {c:6.1f} {d:7.1f} {len(cerr):7d} {r_medio:8.3f}")
                salida.append(dict(ventana=vent, cartera=n, cagr=c, maxdd=d))

    r = pd.DataFrame(salida)
    r.to_csv(AQUI / "turtle_sp500_pit_resultados.csv", index=False)
    ref = r[r["cartera"] == "SPY"].set_index("ventana")
    print("\nVEREDICTO (lista historica, las dos ventanas):")
    for rk in RIESGOS:
        g = r[r["cartera"] == f"Turtle {rk:.2f}% lista historica"]
        ok = all(x.cagr > ref.loc[x.ventana, "cagr"] and x.maxdd >= ref.loc[x.ventana, "maxdd"] for x in g.itertuples())
        print(f"  Turtle {rk:.2f}%: {'SUPERA al S&P' if ok else 'no lo supera'}")


if __name__ == "__main__":
    main()
