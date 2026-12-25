#!/usr/bin/env python3
"""
ADX Scanner (Average Directional Index, Wilder) - Wall Street Radar
================================================================

Segundo de los complementos identificados en
`Investigacion_Scanners_Complementarios_20260808.md`: `trend_strength_
scanner.py` ya mide MOMENTUM (RSI2 alto + SMA200 alcista), pero eso no
es lo mismo que FUERZA DIRECCIONAL. El ADX de J. Welles Wilder (1978,
"New Concepts in Technical Trading Systems" -- el mismo autor del RSI
y el ATR, ya usado en `ttm_squeeze_scanner.py`) mide qué tan fuerte es
una tendencia independientemente de su dirección, y es el filtro
clásico institucional para evitar operar rupturas en mercados sin
tendencia real (rango/chop).

Este módulo cumple DOS roles:
  1. Scanner standalone (`--watchlist`) para ver de un vistazo qué
     tickers tienen tendencia fuerte/débil y en qué dirección.
  2. Módulo REUTILIZABLE (`compute_adx()`) importado por los 3
     scanners de RUPTURA que ya existen (`triangle_hs_scanner.py`,
     `bull_flag_scanner.py`, `cup_and_handle_scanner.py`) para agregar
     una columna `adx_actual` a sus resultados -- exactamente la
     recomendación de la investigación del 08/08 ("mejora scanners que
     ya existen en vez de agregar uno nuevo por separado, bajo costo
     de implementación"). Los 3 ya usan volumen (Regla R4) para
     confirmar sus rupturas; ADX agrega el filtro que les falta:
     confirmar que el mercado de fondo TIENE tendencia, no solo que
     hubo volumen en un día puntual.

Cálculo (Wilder clásico, sin librerías externas):
  TR (rango verdadero) = max(High-Low, |High-Close_prev|, |Low-Close_prev|)
  +DM = High - High_prev si es positivo y mayor que -DM, si no 0
  -DM = Low_prev - Low si es positivo y mayor que +DM, si no 0
  Suavizado de Wilder (equivalente a EWM con alpha=1/periodo) sobre
  TR, +DM, -DM -> +DI14 = 100*(+DM14_suav/TR14_suav),
  -DI14 análogo -> DX = 100*|+DI14 - -DI14|/(+DI14 + -DI14) ->
  ADX = suavizado de Wilder de DX sobre 14 periodos.

Umbrales clásicos (Wilder, y todo manual de análisis técnico
institucional):
  ADX >= 25         -> tendencia FUERTE
  20 <= ADX < 25     -> tendencia MODERADA
  ADX < 20          -> SIN TENDENCIA (rango/chop) -- las rupturas de
                        patrones en este régimen tienen tasa de fallo
                        más alta (whipsaw), advertencia clásica de la
                        literatura de Wilder y de todo trading
                        sistemático de tendencia.
Dirección: +DI14 > -DI14 -> sesgo ALCISTA; lo contrario -> BAJISTA.

Columna Heikin-Ashi (agregada 28/08/2026, a pedido de Marco tras
preguntar por velas que "aislen el ruido" -- investigación en foros/
GitHub el mismo día): las velas Heikin-Ashi son un promedio suavizado
de las velas reales (HA_close = promedio OHLC de la vela; HA_open =
promedio del open/close de la vela HA anterior), lo que borra mechas y
micro-reversiones y deja ver la tendencia de fondo más "limpia". La
investigación confirmó que NO reemplazan al ADX ni sirven para marcar
entradas/stops reales (el precio de la vela HA ya no es el precio
operable) -- se agregan acá como columna de CONTEXTO VISUAL adicional,
no como filtro nuevo. Lectura:
  "fuerte, sin mecha" -> vela HA sin mecha en contra de la dirección
      (HA_low == min(HA_open,HA_close) en alcista, o el espejo en
      bajista) -- lectura clásica de tendencia limpia/sin indecisión.
  "con mecha (posible indecision)" -> la vela HA sí trae mecha en
      contra -- tendencia menos limpia, más probable pausa/indecisión.
Se informa junto con la racha de velas HA consecutivas del mismo color
(cuantas velas seguidas confirman la misma dirección).

Esto es un SCREENER/FILTRO de contexto -- no genera señales de entrada
por sí solo, se usa para confirmar o descartar contexto en las
rupturas de otros scanners.

Uso:
    python3 adx_scanner.py --watchlist
    python3 adx_scanner.py --tickers NVDA,AVGO,WPM,DELL
    python3 adx_scanner.py --watchlist --solo-fuerte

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
    from sector_context import annotate_df
except Exception:
    def annotate_df(df, ticker_col="ticker", path=None):
        return df

LOOKBACK_DEFAULT = 90  # necesita historial extra para que el suavizado de Wilder converja
PERIODO_ADX_DEFAULT = 14
ADX_FUERTE = 25.0
ADX_MODERADA = 20.0


def compute_adx(high, low, close, period=PERIODO_ADX_DEFAULT):
    """Calcula +DI, -DI y ADX (Wilder clásico). Recibe arrays/Series de
    numpy o pandas, devuelve 3 pandas Series alineadas al índice de
    entrada (si high es Series) o a un RangeIndex (si es ndarray).
    Reutilizable por otros scanners -- no depende de nada del resto de
    este archivo."""
    high = pd.Series(high).astype(float).reset_index(drop=True)
    low = pd.Series(low).astype(float).reset_index(drop=True)
    close = pd.Series(close).astype(float).reset_index(drop=True)

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    up_move = high - prev_high
    down_move = prev_low - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm)
    minus_dm = pd.Series(minus_dm)

    alpha = 1.0 / period
    tr_suav = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_dm_suav = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    minus_dm_suav = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    plus_di = 100 * (plus_dm_suav / tr_suav)
    minus_di = 100 * (minus_dm_suav / tr_suav)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    return adx, plus_di, minus_di


def compute_heikin_ashi(open_, high, low, close):
    """Velas Heikin-Ashi clasicas. Recibe Series/arrays alineados, devuelve
    4 pandas Series (ha_open, ha_high, ha_low, ha_close) del mismo largo.
    Reutilizable por otros scanners -- no depende de nada mas de este
    archivo."""
    open_ = pd.Series(open_).astype(float).reset_index(drop=True)
    high = pd.Series(high).astype(float).reset_index(drop=True)
    low = pd.Series(low).astype(float).reset_index(drop=True)
    close = pd.Series(close).astype(float).reset_index(drop=True)

    ha_close = (open_ + high + low + close) / 4.0
    ha_open = pd.Series(index=close.index, dtype=float)
    ha_open.iloc[0] = (open_.iloc[0] + close.iloc[0]) / 2.0
    for i in range(1, len(close)):
        ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2.0

    ha_high = pd.concat([high, ha_open, ha_close], axis=1).max(axis=1)
    ha_low = pd.concat([low, ha_open, ha_close], axis=1).min(axis=1)

    return ha_open, ha_high, ha_low, ha_close


def clasificar_heikin_ashi(ha_open, ha_high, ha_low, ha_close, n_racha=10):
    """Clasifica la ultima vela Heikin-Ashi de la serie: color, si trae
    mecha en contra de la direccion, y la racha de velas consecutivas del
    mismo color (hasta n_racha hacia atras)."""
    if len(ha_close) < 2:
        return "SIN DATOS"

    alcista = ha_close.iloc[-1] >= ha_open.iloc[-1]
    sin_mecha = (
        (alcista and abs(ha_low.iloc[-1] - min(ha_open.iloc[-1], ha_close.iloc[-1])) < 1e-9)
        or (not alcista and abs(ha_high.iloc[-1] - max(ha_open.iloc[-1], ha_close.iloc[-1])) < 1e-9)
    )

    colores = (ha_close >= ha_open).iloc[-n_racha:]
    color_actual = colores.iloc[-1]
    racha = 0
    for c in colores.iloc[::-1]:
        if c == color_actual:
            racha += 1
        else:
            break

    direccion = "ALCISTA" if alcista else "BAJISTA"
    limpieza = "fuerte, sin mecha" if sin_mecha else "con mecha (posible indecision)"
    plural = racha != 1
    return f"HA {direccion} {limpieza} ({racha} vela{'s' if plural else ''} seguida{'s' if plural else ''})"


def clasificar_adx(adx_val, plus_di_val, minus_di_val, adx_prev=None):
    if adx_val is None or pd.isna(adx_val):
        return "SIN DATOS"

    if adx_val >= ADX_FUERTE:
        fuerza = "FUERTE"
    elif adx_val >= ADX_MODERADA:
        fuerza = "MODERADA"
    else:
        fuerza = "SIN TENDENCIA (rango/chop)"

    if fuerza == "SIN TENDENCIA (rango/chop)":
        return "SIN TENDENCIA (rango/chop) -- cuidado con rupturas, riesgo de whipsaw"

    direccion = "ALCISTA" if plus_di_val > minus_di_val else "BAJISTA"
    momentum = ""
    if adx_prev is not None and not pd.isna(adx_prev):
        momentum = " Y FORTALECIENDOSE" if adx_val > adx_prev else " pero debilitandose"

    return f"TENDENCIA {fuerza} {direccion}{momentum}"


def analyze_ticker(ticker, lookback=LOOKBACK_DEFAULT, period=PERIODO_ADX_DEFAULT):
    try:
        h = yf.Ticker(ticker).history(period="1y", auto_adjust=True)
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}

    if h is None or len(h) < period * 3:
        return {"ticker": ticker, "error": "historial insuficiente"}

    h = h.iloc[-lookback:] if len(h) > lookback else h
    adx, plus_di, minus_di = compute_adx(h["High"], h["Low"], h["Close"], period=period)

    adx_actual = adx.iloc[-1]
    plus_di_actual = plus_di.iloc[-1]
    minus_di_actual = minus_di.iloc[-1]
    adx_5d_atras = adx.iloc[-6] if len(adx) > 6 else None

    clasificacion = clasificar_adx(adx_actual, plus_di_actual, minus_di_actual, adx_5d_atras)

    ha_open, ha_high, ha_low, ha_close = compute_heikin_ashi(h["Open"], h["High"], h["Low"], h["Close"])
    heikin_ashi = clasificar_heikin_ashi(ha_open, ha_high, ha_low, ha_close)

    return {
        "ticker": ticker,
        "precio": round(h["Close"].iloc[-1], 2),
        "adx": round(adx_actual, 1) if not pd.isna(adx_actual) else None,
        "plus_di": round(plus_di_actual, 1) if not pd.isna(plus_di_actual) else None,
        "minus_di": round(minus_di_actual, 1) if not pd.isna(minus_di_actual) else None,
        "clasificacion": clasificacion,
        "heikin_ashi": heikin_ashi,
    }


def run_scan(tickers, lookback=LOOKBACK_DEFAULT, period=PERIODO_ADX_DEFAULT, max_workers=10):
    rows, errores = [], []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(analyze_ticker, t, lookback, period): t for t in tickers}
        for fut in as_completed(futs):
            r = fut.result()
            (errores if "error" in r else rows).append(r)

    if not rows:
        return pd.DataFrame(), errores

    df = pd.DataFrame(rows)
    df = df.sort_values("adx", ascending=False, na_position="last").reset_index(drop=True)
    df = annotate_df(df, ticker_col="ticker")
    return df, errores


def print_scan(df, solo_fuerte=False):
    if df.empty:
        print("Sin resultados.")
        return

    show = df.copy()
    if solo_fuerte:
        show = show[show["clasificacion"].str.startswith("TENDENCIA FUERTE", na=False)]

    with pd.option_context("display.width", 160):
        print(show.to_string(index=False))

    n_fuerte = df["clasificacion"].str.startswith("TENDENCIA FUERTE", na=False).sum()
    n_moderada = df["clasificacion"].str.startswith("TENDENCIA MODERADA", na=False).sum()
    n_sin = df["clasificacion"].str.contains("SIN TENDENCIA", na=False).sum()
    print(f"\nResumen: {n_fuerte} tendencia FUERTE (ADX>=25) | {n_moderada} MODERADA (20-25) "
          f"| {n_sin} SIN TENDENCIA/rango (ADX<20, cuidado con rupturas)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, default=None)
    parser.add_argument("--watchlist", action="store_true")
    parser.add_argument("--lookback", type=int, default=LOOKBACK_DEFAULT)
    parser.add_argument("--periodo", type=int, default=PERIODO_ADX_DEFAULT, help="Periodo de Wilder (default 14)")
    parser.add_argument("--solo-fuerte", action="store_true", help="Mostrar solo ADX>=25")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    elif args.watchlist:
        tickers = WATCHLIST_TICKERS
    else:
        print("Especifica --tickers A,B,C o --watchlist")
        return

    print(f"Analizando {len(tickers)} tickers (ADX de Wilder, periodo {args.periodo})...")
    df, errores = run_scan(tickers, lookback=args.lookback, period=args.periodo, max_workers=args.workers)
    print_scan(df, solo_fuerte=args.solo_fuerte)

    if errores:
        print(f"\n{len(errores)} ticker(s) con error/historial insuficiente: {[e['ticker'] for e in errores]}")


if __name__ == "__main__":
    main()
