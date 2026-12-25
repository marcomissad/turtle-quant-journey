#!/usr/bin/env python3
"""
Descarga de los universos FUERA DE MUESTRA para probar Turtle y BASE
====================================================================

Arma dos universos con reglas FIJADAS antes de ver ningun resultado:

  1. ETFS (oos_etfs_ohlcv.pkl): lista fija de ETFs liquidos con historia larga (indices amplios, sectores SPDR, paises,
     bonos, credito, oro/mineras, sectores tematicos). Se guarda lo que tenga >= 5 años de datos; los que existen desde
     ~2000 permiten probar 2000-2007 y 2008-2015, periodos que NO estan en la validacion actual (solo 2016-2026).
  2. ACCIONES (oos_acciones_ohlcv.pkl + oos_acciones_sectores.csv): TODOS los constituyentes actuales del S&P 500 y del
     S&P 400 (mid caps) que NO estan en tu watchlist, con su sector GICS. Sin elegir por desempeño: cubre los sectores
     que la watchlist no representa. Descarga desde 2000 (lo que exista).

Sesgo que sigue vigente: son constituyentes ACTUALES (sobrevivientes), pero no estan elegidos por ser fuertes hoy como la
watchlist, y la historia desde 2000 incluye 2000-2002 y 2008, que la watchlist actual no cubre.

Uso (en tu PC, necesita internet):
    python descargar_universos_oos.py                  (~10-20 min)
    python descargar_universos_oos.py --solo-etfs
    python descargar_universos_oos.py --max-acciones 300     (muestra con semilla fija si quieres algo mas liviano)
    python descargar_universos_oos.py --lista-acciones mi_lista.csv    (columnas: ticker,sector; omite la descarga de Wikipedia)
Requiere: yfinance, pandas (y lxml o html5lib para leer las tablas de Wikipedia)
"""

import argparse
import pickle
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
CARPETA = Path(__file__).resolve().parent
sys.path.insert(0, str(CARPETA))
try:
    from premarket_rvol import WATCHLIST_TICKERS
except Exception:
    WATCHLIST_TICKERS = []

ETFS = [
    # indices amplios y tamaños
    "SPY", "QQQ", "IWM", "DIA", "MDY", "IJR", "IWD", "IWF",
    # sectores SPDR (desde 1998)
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
    # sectores / temas con historia larga
    "IYR", "SMH", "IBB", "KRE", "XBI", "XME", "XOP", "ITB", "GDX",
    # internacional
    "EFA", "EEM", "EWJ", "EWZ", "EWG", "EWU", "EWA", "EWC", "EWH", "EWY", "EWT", "EWW", "EWS", "FXI",
    # renta fija y credito
    "TLT", "IEF", "SHY", "LQD", "HYG", "AGG", "TIP",
    # materias primas y oro
    "GLD", "SLV", "USO", "DBC", "UNG",
]


def bajar(t, inicio):
    for _ in range(3):
        try:
            h = yf.Ticker(t).history(start=inicio, auto_adjust=True)
            h = h[h["Close"].notna()]
            if len(h) == 0:
                return t, None
            h.index = pd.to_datetime(h.index).tz_localize(None)
            return t, h[["Open", "High", "Low", "Close", "Volume"]]
        except Exception:
            time.sleep(1.5)
    return t, None


def descargar(tickers, inicio, min_dias, workers=8):
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(bajar, t, inicio) for t in tickers]
        for i, f in enumerate(as_completed(futs)):
            t, h = f.result()
            if h is not None and len(h) >= min_dias:
                out[t] = h
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(tickers)} ({len(out)} validos)")
    return out


def constituyentes():
    import requests
    cab = {"User-Agent": "Mozilla/5.0"}
    filas = []
    for url, col_sec in (("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "GICS Sector"),
                         ("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", "GICS Sector")):
        html = requests.get(url, headers=cab, timeout=30).text
        for tb in pd.read_html(StringIO(html)):
            cols = [str(c) for c in tb.columns]
            sym = next((c for c in cols if c.lower() in ("symbol", "ticker symbol", "ticker")), None)
            sec = next((c for c in cols if "sector" in c.lower()), None)
            if sym and sec and len(tb) > 100:
                for a, b in zip(tb[sym], tb[sec]):
                    filas.append((str(a).strip().replace(".", "-"), str(b).strip()))
                break
    d = pd.DataFrame(filas, columns=["ticker", "sector"]).drop_duplicates("ticker")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-etfs", action="store_true")
    ap.add_argument("--solo-acciones", action="store_true")
    ap.add_argument("--inicio", default="2000-01-01")
    ap.add_argument("--max-acciones", type=int, default=0, help="0 = todas; si no, muestra con semilla 42")
    ap.add_argument("--lista-acciones", default=None, help="CSV ticker,sector en vez de Wikipedia")
    args = ap.parse_args()

    if not args.solo_acciones:
        print(f"Descargando {len(ETFS)} ETFs desde {args.inicio}...")
        etfs = descargar(ETFS, args.inicio, min_dias=1250)
        pickle.dump(etfs, open(CARPETA / "oos_etfs_ohlcv.pkl", "wb"))
        anios = {t: (h.index[-1] - h.index[0]).days / 365.25 for t, h in etfs.items()}
        print(f"  ETFs guardados: {len(etfs)} | con >=20 años: {sum(a >= 20 for a in anios.values())} | "
              f"con >=15 años: {sum(a >= 15 for a in anios.values())}")

    if not args.solo_etfs:
        if args.lista_acciones:
            lista = pd.read_csv(args.lista_acciones)
        else:
            print("Leyendo constituyentes del S&P 500 y S&P 400 desde Wikipedia...")
            lista = constituyentes()
        wl = set(WATCHLIST_TICKERS)
        lista = lista[~lista["ticker"].isin(wl)].reset_index(drop=True)
        print(f"  Constituyentes fuera de tu watchlist: {len(lista)}")
        if args.max_acciones and len(lista) > args.max_acciones:
            lista = lista.sample(args.max_acciones, random_state=42).reset_index(drop=True)
            print(f"  Muestra con semilla 42: {len(lista)}")
        print(f"Descargando {len(lista)} acciones desde {args.inicio} (tarda)...")
        acc = descargar(lista["ticker"].tolist(), args.inicio, min_dias=1000)
        pickle.dump(acc, open(CARPETA / "oos_acciones_ohlcv.pkl", "wb"))
        lista[lista["ticker"].isin(acc)].to_csv(CARPETA / "oos_acciones_sectores.csv", index=False)
        print(f"  Acciones guardadas: {len(acc)}")
        print(lista[lista["ticker"].isin(acc)]["sector"].value_counts().to_string())

    print("\nListo. Siguiente paso: python oos_turtle_base_test.py --universo etfs  y  --universo acciones")


if __name__ == "__main__":
    main()
