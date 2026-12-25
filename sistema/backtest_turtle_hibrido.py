#!/usr/bin/env python3
"""
Backtest Sistema Turtle Hibrido (Toma Parcial + Invalidacion de Tesis) -
Wall Street Radar
================================================================================

Backtest del diseño de salida acordado con Marco el 03/10/2026 (ver
turtle_gestion_salida.py para la explicacion completa de la logica),
corrido contra el HISTORICO DE PRECIOS de la watchlist -- no contra el
historial de operaciones reales de Marco (eToro).

POR QUE CONTRA EL HISTORICO DE PRECIOS Y NO CONTRA ETORO (decision
explicita de Marco, 03/10/2026): esta salida esta diseñada para acoplarse
a la señal de entrada Turtle especifica (depende del N=ATR y del canal de
salida que corresponde a esa ruptura puntual) -- las operaciones reales
de Marco en eToro mayormente no nacieron de una ruptura Turtle, nacieron
de otros criterios. Ademas, Marco noto correctamente que si sus propias
ganadoras tienen ruido o suerte metida adentro, probar esta salida contra
ellas confundiria "la salida es buena" con "esos trades en particular
salieron bien por azar". El histórico de precios de la watchlist da una
muestra grande y limpia: TODAS las rupturas que existieron, se hayan
operado o no, sin ese sesgo de seleccion.

METODOLOGIA (point-in-time, sin look-ahead):
  1. Para cada ticker y cada sistema (S1=ruptura 20d, S2=ruptura 55d) por
     separado (se reportan aparte, no fusionados -- mismo principio de
     "mecanismos independientes" del resto del sistema):
     - Se escanea TODO el historico disponible (--periodo, default 5y)
       buscando rupturas con el canal calculado con .shift(1) (el canal
       de los N dias ANTERIORES a hoy, nunca incluye la vela de hoy).
     - Regla de "skip" de S1 (la original de las Turtles, Dennis/Eckhardt):
       si la ULTIMA señal S1 en esa direccion fue ganadora (R combinado
       > 0), se salta la PROXIMA señal S1 en la misma direccion. No
       aplica a S2 (la regla original tampoco la aplica ahi).
     - Solo se puede tener UNA posicion abierta a la vez por
       ticker+sistema -- mientras una posicion esta abierta, no se
       evaluan señales nuevas de ese mismo sistema en ese ticker (no se
       puede piramidar en este backtest, por simplicidad).
  2. Para cada señal que SI genera entrada, se llama a
     turtle_gestion_salida.simular_gestion() -- la MISMA funcion ya
     validada manualmente contra CRDO y NVDA -- para simular la gestion
     completa (toma parcial a 3x riesgo + breakeven + canal de salida
     trailing) hasta el cierre total o el final del historico disponible.
  3. Se registra cada trade con su resultado en R-MULTIPLES (no en % ni
     en $, para que sea comparable entre tickers con distinta volatilidad):
       R_parcial = 3.0 (fijo, si se tomo la parcial)
       R_remanente = (precio_salida - entrada) / riesgo_inicial
       R_combinado = 0.5*R_parcial + 0.5*R_remanente  SI se tomo la parcial
                   = R_remanente (peso 100%)            SI NO se tomo
     Si la posicion queda abierta al final del historico (sin cierre),
     se marca por separado y NO se cuenta en las estadisticas de
     expectancy (no se puede saber su resultado final todavia).

METRICAS REPORTADAS (por sistema S1/S2, y agregado):
  n, % con toma parcial, R promedio, R mediana, win rate (R combinado>0),
  profit factor (suma R positivos / abs(suma R negativos)).

Uso:
    python3 backtest_turtle_hibrido.py --watchlist
    python3 backtest_turtle_hibrido.py --tickers CRDO,NVDA,AMAT,TXN
    python3 backtest_turtle_hibrido.py --watchlist --periodo 5y --csv backtest_turtle.csv

Requiere: yfinance, pandas, numpy
"""

import argparse
import sys
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from premarket_rvol import WATCHLIST_TICKERS
except Exception:
    WATCHLIST_TICKERS = []

try:
    from turtle_gestion_salida import (
        simular_gestion, compute_atr, N_ATR_PERIOD, STOP_INICIAL_MULT_N,
        TARGET_PARCIAL_MULT_RIESGO, CANALES_SALIDA,
    )
except Exception as e:
    print(f"ERROR: no se pudo importar turtle_gestion_salida.py ({e}). "
          f"Este script necesita estar en la misma carpeta.")
    sys.exit(1)

SISTEMAS_ENTRADA = {"S1": 20, "S2": 55}  # dias del canal de ENTRADA
APLICAR_REGLA_SKIP_S1 = True  # regla original de las Turtles: salta la siguiente señal S1 si la ultima (misma direccion) fue ganadora


def _encontrar_señales(close, high, low, dias_canal):
    """Devuelve lista de (fecha, direccion) de rupturas point-in-time:
    canal calculado con shift(1), nunca incluye la vela de hoy."""
    canal_alto = high.rolling(dias_canal).max().shift(1)
    canal_bajo = low.rolling(dias_canal).min().shift(1)
    alcista = close > canal_alto
    bajista = close < canal_bajo
    señales = []
    for fecha in close.index:
        if pd.notna(canal_alto.loc[fecha]) and alcista.loc[fecha]:
            señales.append((fecha, "ALCISTA"))
        elif pd.notna(canal_bajo.loc[fecha]) and bajista.loc[fecha]:
            señales.append((fecha, "BAJISTA"))
    return señales


def backtest_ticker_sistema(ticker, hist, sistema):
    """Recorre todas las señales de un sistema (S1/S2) para un ticker,
    simulando la gestion hibrida completa en cada una, respetando que no
    puede haber 2 posiciones simultaneas y (para S1) la regla de skip."""
    close, high, low = hist["Close"], hist["High"], hist["Low"]
    dias_canal_entrada = SISTEMAS_ENTRADA[sistema]
    señales = _encontrar_señales(close, high, low, dias_canal_entrada)

    trades = []
    fecha_libre_desde = None  # no evaluar señales antes de esta fecha (posicion abierta)
    saltar_siguiente = {"ALCISTA": False, "BAJISTA": False}

    for fecha, direccion in señales:
        if fecha_libre_desde is not None and fecha <= fecha_libre_desde:
            continue  # ya hay una posicion abierta en este ticker+sistema

        if sistema == "S1" and APLICAR_REGLA_SKIP_S1 and saltar_siguiente[direccion]:
            saltar_siguiente[direccion] = False
            continue

        if direccion == "BAJISTA":
            # el diseño de gestion hibrida (toma parcial + canal) solo esta
            # validado en el lado largo -- no se simulan cortos todavia
            continue

        entrada = close.loc[fecha]
        r = simular_gestion(hist, fecha, entrada, sistema=sistema)
        if "error" in r:
            continue

        if r["parcial_tomado"] and r["fecha_salida"] is not None:
            r_combinado = 0.5 * TARGET_PARCIAL_MULT_RIESGO + 0.5 * ((r["precio_salida"] - entrada) / r["riesgo_inicial"])
        elif r["fecha_salida"] is not None:
            r_combinado = (r["precio_salida"] - entrada) / r["riesgo_inicial"]
        else:
            r_combinado = None  # posicion todavia abierta al final del historico

        trades.append({
            "ticker": ticker, "sistema": sistema, "direccion": direccion,
            "fecha_entrada": fecha.date(), "precio_entrada": round(entrada, 2),
            "riesgo_inicial": r["riesgo_inicial"],
            "parcial_tomado": r["parcial_tomado"], "fecha_parcial": r["fecha_parcial"],
            "fecha_salida": r["fecha_salida"], "precio_salida": r["precio_salida"],
            "r_combinado": round(r_combinado, 2) if r_combinado is not None else None,
            "abierta_al_final": r["fecha_salida"] is None,
        })

        if r_combinado is not None and sistema == "S1":
            saltar_siguiente[direccion] = r_combinado > 0

        # bloquear nuevas señales hasta que esta posicion cierre (o hasta
        # el final del historico si quedo abierta)
        fecha_libre_desde = r["fecha_salida"] if r["fecha_salida"] is not None else close.index[-1].date()
        fecha_libre_desde = pd.Timestamp(fecha_libre_desde)
        if fecha_libre_desde.tz is None and fecha.tz is not None:
            fecha_libre_desde = fecha_libre_desde.tz_localize(fecha.tz)

    return trades


def analyze_ticker(ticker, periodo="5y"):
    try:
        hist = yf.Ticker(ticker).history(period=periodo, auto_adjust=True)
    except Exception as e:
        return {"ticker": ticker, "error": str(e), "trades": []}

    if hist is None or len(hist) < 100:
        return {"ticker": ticker, "error": "historial insuficiente", "trades": []}

    hist = hist[hist["Close"].notna()]
    trades = []
    for sistema in SISTEMAS_ENTRADA:
        trades.extend(backtest_ticker_sistema(ticker, hist, sistema))
    return {"ticker": ticker, "trades": trades}


def run_backtest(tickers, periodo="5y", max_workers=8):
    todos_trades, errores = [], []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(analyze_ticker, t, periodo): t for t in tickers}
        for fut in as_completed(futs):
            r = fut.result()
            if "error" in r:
                errores.append(r)
            todos_trades.extend(r["trades"])

    if not todos_trades:
        return pd.DataFrame(), errores

    df = pd.DataFrame(todos_trades)
    return df, errores


def reportar_metricas(df, sistema=None):
    sub = df if sistema is None else df[df["sistema"] == sistema]
    cerrados = sub[sub["r_combinado"].notna()]
    abiertos = sub[sub["abierta_al_final"]]

    if cerrados.empty:
        print(f"  (sin trades cerrados para reportar{f' en {sistema}' if sistema else ''})")
        return

    n = len(cerrados)
    r_prom = cerrados["r_combinado"].mean()
    r_med = cerrados["r_combinado"].median()
    win_rate = (cerrados["r_combinado"] > 0).mean() * 100
    pct_parcial = cerrados["parcial_tomado"].mean() * 100
    ganancias = cerrados.loc[cerrados["r_combinado"] > 0, "r_combinado"].sum()
    perdidas = cerrados.loc[cerrados["r_combinado"] < 0, "r_combinado"].sum()
    profit_factor = (ganancias / abs(perdidas)) if perdidas != 0 else np.inf

    etiqueta = sistema if sistema else "TODOS (S1+S2 combinados)"
    print(f"\n--- {etiqueta} ---")
    print(f"  n trades cerrados: {n}  (+ {len(abiertos)} abiertos al final del historico, no contados)")
    print(f"  R promedio: {r_prom:.2f}  |  R mediana: {r_med:.2f}")
    print(f"  Win rate (R combinado > 0): {win_rate:.1f}%")
    print(f"  % con toma parcial activada: {pct_parcial:.1f}%")
    print(f"  Profit factor: {profit_factor:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, default=None)
    parser.add_argument("--watchlist", action="store_true")
    parser.add_argument("--periodo", type=str, default="5y", help="Periodo de yfinance (default 5y)")
    parser.add_argument("--csv", type=str, default=None, help="Exporta el detalle de cada trade a CSV")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.watchlist:
        tickers = WATCHLIST_TICKERS
    elif args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    else:
        print("Especifica --tickers A,B,C o --watchlist")
        return

    print(f"Backtesteando sistema Turtle hibrido (S1 20d / S2 55d, toma parcial 3R + canal trailing) "
          f"sobre {len(tickers)} tickers, periodo={args.periodo}...\n")
    df, errores = run_backtest(tickers, periodo=args.periodo, max_workers=args.workers)

    if df.empty:
        print("Sin trades generados.")
        if errores:
            print(f"{len(errores)} ticker(s) con error: {[e['ticker'] for e in errores]}")
        return

    print(f"Total señales largas procesadas: {len(df)} (S1: {(df['sistema']=='S1').sum()}, S2: {(df['sistema']=='S2').sum()})")

    reportar_metricas(df, sistema="S1")
    reportar_metricas(df, sistema="S2")
    reportar_metricas(df, sistema=None)

    if errores:
        print(f"\n{len(errores)} ticker(s) con error/historial insuficiente: {[e['ticker'] for e in errores]}")

    print("\nNota: solo se simula el lado LARGO (alcista) -- el diseño de toma parcial + canal")
    print("trailing todavia no esta validado para cortos. R combinado = 0.5x(3R fijo) + 0.5x(R del")
    print("remanente hasta su salida por canal/breakeven), o el R completo si la parcial nunca se tomo.")
    print("Regla de skip de Sistema 1 (saltar la señal siguiente tras una ganadora, misma direccion)")
    print(f"{'SI' if APLICAR_REGLA_SKIP_S1 else 'NO'} esta aplicada. No se piramidan posiciones ni se")
    print("permite mas de una posicion abierta a la vez por ticker+sistema.")

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"\nDetalle de cada trade guardado en {args.csv}")


if __name__ == "__main__":
    main()
