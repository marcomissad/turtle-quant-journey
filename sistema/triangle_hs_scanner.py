#!/usr/bin/env python3
"""
Triangulos y Head & Shoulders Scanner - Wall Street Radar
================================================================

Segundo de los patrones chartistas geometricos investigados a pedido de
Marco (07/08/2026, tras cup_and_handle_scanner.py) -- a diferencia de
ese (que mide una TAZA redondeada) y de bull_flag_scanner.py (que mide
IMPULSO+consolidacion), estos dos patrones miden geometria de soporte y
resistencia con lineas de tendencia (trendlines), no volatilidad ni
forma redondeada. No se escribio el detector desde cero: el enfoque
sigue implementaciones ya existentes -- `chart_patterns` de zeta-zetra
(`find_triangle_pattern()`), `PatternPy` de keithorange (triangulos +
H&S + soportes/resistencias), `TradingPatternScanner` de white07S.

Velas DIARIAS (patron de semanas), ventana default de 60 ruedas (~3
meses).

--- TRIANGULOS ---
Metodo: se detectan "swings" (maximos y minimos locales, pivote si es
el extremo de una ventana de +-3 velas), se ajusta una recta a los
swing highs y otra a los swing lows (regresion lineal simple), y se
mide la pendiente de cada una (normalizada en % de precio por vela).

  ASCENDENTE   = resistencia PLANA (pendiente ~0) + soporte SUBIENDO
                 (maximos parejos, minimos cada vez mas altos).
  DESCENDENTE  = soporte PLANO (pendiente ~0) + resistencia BAJANDO
                 (minimos parejos, maximos cada vez mas bajos).
  SIMETRICO    = resistencia BAJANDO + soporte SUBIENDO (ambas lineas
                 convergen hacia un vertice).

En los 3 casos se exige ademas CONVERGENCIA real: el rango entre las
dos rectas al final de la ventana debe ser bastante mas angosto que al
inicio (el "triangulo" se va cerrando, no son dos rectas paralelas).

Ruptura: el ASCENDENTE y el SIMETRICO son alcistas -- ruptura = precio
cierra por encima de la recta de resistencia proyectada a la vela
actual, con volumen. El DESCENDENTE es bajista -- ruptura = precio
cierra por debajo de la recta de soporte proyectada, con volumen (señal
de evitar/no operar, no de venta en corto automatica).

--- HEAD & SHOULDERS (y su inversa) ---
Metodo: entre los ultimos swings de la ventana, se buscan 3 maximos
(hombro izquierdo, cabeza, hombro derecho) donde la CABEZA es
claramente mas alta que ambos hombros (>=3%) y los hombros son
parecidos entre si (dentro de un 8%). El "neckline" conecta los dos
valles entre hombro-cabeza y cabeza-hombro. Ruptura bajista = precio
cierra por debajo del neckline proyectado, con volumen -- señal clasica
de techo/reversion (evitar, no perseguir el rebote).

La INVERSA (suelo/reversion alcista) es el espejo: 3 minimos con la
cabeza mas baja, neckline conecta los dos picos entre ellos, ruptura
alcista = precio cierra por encima del neckline con volumen.

Clasificacion por ticker (un solo patron por ticker, el mas fuerte
detectado):
  "TRIANGULO ASCENDENTE -- RUPTURA CONFIRMADA" / "... SIN CONFIRMAR" /
  "... FORMANDOSE"
  "TRIANGULO DESCENDENTE -- RUPTURA CONFIRMADA (bajista)" / variantes
  "TRIANGULO SIMETRICO -- RUPTURA CONFIRMADA" / variantes
  "HEAD AND SHOULDERS -- RUPTURA DE NECKLINE CONFIRMADA (bajista)" / variantes
  "HEAD AND SHOULDERS INVERSO -- RUPTURA DE NECKLINE CONFIRMADA (alcista)" / variantes
  "SIN PATRON"

Esto es un SCREENER de candidatos, no una señal de entrada automatica.
Toda ruptura "CONFIRMADA" exige igual Regla R4 (volumen) y sigue
necesitando plan de gestion antes de asignar capital. Los patrones
bajistas (DESCENDENTE, H&S) son señales de EVITAR/vigilar riesgo en
posiciones existentes, no una invitacion a operar en corto sin mas
analisis.

Uso:
    python3 triangle_hs_scanner.py --watchlist
    python3 triangle_hs_scanner.py --tickers NVDA,AVGO,IBM,SLB
    python3 triangle_hs_scanner.py --watchlist --solo-candidatos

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

try:
    from adx_scanner import compute_adx, clasificar_adx
except Exception:
    compute_adx = None

LOOKBACK_DEFAULT = 60
PIVOTE_K = 3               # ventana +-K velas para considerar swing high/low
FLAT_SLOPE_PCT = 0.03       # pendiente < esto (%/vela) se considera "plana"
MIN_SLOPE_PCT = 0.06        # pendiente > esto (%/vela) se considera "clara" (subiendo/bajando)
CONVERGENCE_RATIO = 0.75    # el rango final debe ser <= 75% del rango inicial
BREAKOUT_VOL_MULT_DEFAULT = 1.5
HS_HEAD_MIN_PCT = 3.0        # la cabeza debe superar a los hombros por al menos esto
HS_SHOULDER_TOL_PCT = 8.0    # tolerancia entre hombros


def _swings(high, low, k=PIVOTE_K):
    """Devuelve listas de (idx, precio) para swing highs y swing lows."""
    n = len(high)
    swing_highs, swing_lows = [], []
    for i in range(k, n - k):
        ventana_h = high[i - k:i + k + 1]
        ventana_l = low[i - k:i + k + 1]
        if high[i] == ventana_h.max():
            swing_highs.append((i, high[i]))
        if low[i] == ventana_l.min():
            swing_lows.append((i, low[i]))
    return swing_highs, swing_lows


def _fit_line(puntos):
    if len(puntos) < 2:
        return None
    xs = np.array([p[0] for p in puntos], dtype=float)
    ys = np.array([p[1] for p in puntos], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    return slope, intercept


def _detectar_triangulo(swing_highs, swing_lows, close_ref, n):
    linea_highs = _fit_line(swing_highs)
    linea_lows = _fit_line(swing_lows)
    if linea_highs is None or linea_lows is None:
        return None

    slope_h, int_h = linea_highs
    slope_l, int_l = linea_lows
    slope_h_pct = slope_h / close_ref * 100
    slope_l_pct = slope_l / close_ref * 100

    x0, x1 = 0, n - 1
    res0, res1 = slope_h * x0 + int_h, slope_h * x1 + int_h
    sup0, sup1 = slope_l * x0 + int_l, slope_l * x1 + int_l
    gap0, gap1 = res0 - sup0, res1 - sup1
    if gap0 <= 0:
        return None
    convergiendo = bool(gap1 <= gap0 * CONVERGENCE_RATIO)
    if not convergiendo:
        return None

    plano_h = abs(slope_h_pct) < FLAT_SLOPE_PCT
    plano_l = abs(slope_l_pct) < FLAT_SLOPE_PCT
    subiendo_l = slope_l_pct > MIN_SLOPE_PCT
    bajando_h = slope_h_pct < -MIN_SLOPE_PCT

    tipo = None
    if plano_h and subiendo_l:
        tipo = "ASCENDENTE"
    elif plano_l and bajando_h:
        tipo = "DESCENDENTE"
    elif bajando_h and subiendo_l:
        tipo = "SIMETRICO"

    if tipo is None:
        return None

    resistencia_actual = slope_h * x1 + int_h
    soporte_actual = slope_l * x1 + int_l
    return {"tipo": tipo, "resistencia_actual": resistencia_actual, "soporte_actual": soporte_actual}


def _detectar_hs(swing_highs, swing_lows):
    """Busca Head & Shoulders (techo) usando los ultimos 3 swing highs, y su
    inversa (suelo) usando los ultimos 3 swing lows."""
    resultado = None

    if len(swing_highs) >= 3:
        ls_i, ls_p = swing_highs[-3]
        h_i, h_p = swing_highs[-2]
        rs_i, rs_p = swing_highs[-1]
        cabeza_ok = h_p > ls_p * (1 + HS_HEAD_MIN_PCT / 100) and h_p > rs_p * (1 + HS_HEAD_MIN_PCT / 100)
        hombros_parejos = abs(ls_p - rs_p) / max(ls_p, rs_p) * 100 <= HS_SHOULDER_TOL_PCT
        if cabeza_ok and hombros_parejos:
            valles = [p for p in swing_lows if ls_i < p[0] < rs_i]
            if len(valles) >= 2:
                v1, v2 = valles[0], valles[-1]
                slope = (v2[1] - v1[1]) / (v2[0] - v1[0]) if v2[0] != v1[0] else 0
                intercept = v1[1] - slope * v1[0]
                resultado = {"tipo": "HS_TECHO", "neckline_slope": slope, "neckline_intercept": intercept,
                             "rs_idx": rs_i}

    if resultado is None and len(swing_lows) >= 3:
        ls_i, ls_p = swing_lows[-3]
        h_i, h_p = swing_lows[-2]
        rs_i, rs_p = swing_lows[-1]
        cabeza_ok = h_p < ls_p * (1 - HS_HEAD_MIN_PCT / 100) and h_p < rs_p * (1 - HS_HEAD_MIN_PCT / 100)
        hombros_parejos = abs(ls_p - rs_p) / max(ls_p, rs_p) * 100 <= HS_SHOULDER_TOL_PCT
        if cabeza_ok and hombros_parejos:
            picos = [p for p in swing_highs if ls_i < p[0] < rs_i]
            if len(picos) >= 2:
                p1, p2 = picos[0], picos[-1]
                slope = (p2[1] - p1[1]) / (p2[0] - p1[0]) if p2[0] != p1[0] else 0
                intercept = p1[1] - slope * p1[0]
                resultado = {"tipo": "HS_INVERSO", "neckline_slope": slope, "neckline_intercept": intercept,
                             "rs_idx": rs_i}

    return resultado


def analyze_ticker(ticker, lookback=LOOKBACK_DEFAULT, breakout_vol_mult=BREAKOUT_VOL_MULT_DEFAULT):
    try:
        h = yf.Ticker(ticker).history(period="1y", auto_adjust=True)
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}

    if h is None or len(h) < lookback + 10:
        return {"ticker": ticker, "error": "historial insuficiente"}

    adx_actual, adx_texto = None, None
    if compute_adx is not None and len(h) >= 60:
        try:
            adx_serie, plus_di_serie, minus_di_serie = compute_adx(h["High"], h["Low"], h["Close"])
            if not pd.isna(adx_serie.iloc[-1]):
                adx_actual = round(adx_serie.iloc[-1], 1)
                adx_texto = clasificar_adx(adx_serie.iloc[-1], plus_di_serie.iloc[-1], minus_di_serie.iloc[-1])
        except Exception:
            pass

    h = h.iloc[-lookback:]
    close = h["Close"].to_numpy()
    high = h["High"].to_numpy()
    low = h["Low"].to_numpy()
    vol = h["Volume"].to_numpy()
    n = len(close)
    precio_actual = round(close[-1], 2)
    close_ref = close.mean()

    swing_highs, swing_lows = _swings(high, low)

    resultado = {"ticker": ticker, "precio": precio_actual, "adx": adx_actual, "adx_contexto": adx_texto}

    triangulo = _detectar_triangulo(swing_highs, swing_lows, close_ref, n)
    hs = _detectar_hs(swing_highs, swing_lows)

    ultima_close = close[-1]
    ultima_vol = vol[-1]
    vol_prom = vol[-15:-1].mean() if n > 15 else vol[:-1].mean()
    vol_ratio = (ultima_vol / vol_prom) if vol_prom else None
    vol_confirmado = bool(vol_ratio is not None and vol_ratio >= breakout_vol_mult)

    if triangulo is not None:
        tipo = triangulo["tipo"]
        resistencia = triangulo["resistencia_actual"]
        soporte = triangulo["soporte_actual"]
        resultado["nivel_resistencia"] = round(resistencia, 2)
        resultado["nivel_soporte"] = round(soporte, 2)

        if tipo in ("ASCENDENTE", "SIMETRICO"):
            ruptura = bool(ultima_close > resistencia)
            if ruptura and vol_confirmado:
                clasif = f"TRIANGULO {tipo} -- RUPTURA CONFIRMADA (alcista)"
            elif ruptura:
                clasif = f"TRIANGULO {tipo} -- RUPTURA SIN CONFIRMAR (esperar volumen, Regla R4)"
            else:
                clasif = f"TRIANGULO {tipo} -- FORMANDOSE (vigilar ruptura de resistencia)"
        else:  # DESCENDENTE
            ruptura = bool(ultima_close < soporte)
            if ruptura and vol_confirmado:
                clasif = "TRIANGULO DESCENDENTE -- RUPTURA CONFIRMADA (bajista, evitar/vigilar)"
            elif ruptura:
                clasif = "TRIANGULO DESCENDENTE -- RUPTURA SIN CONFIRMAR (esperar volumen)"
            else:
                clasif = "TRIANGULO DESCENDENTE -- FORMANDOSE (riesgo bajista, vigilar soporte)"

        resultado["vol_ratio_ruptura"] = round(vol_ratio, 2) if vol_ratio is not None else None
        resultado["clasificacion"] = clasif
        return resultado

    if hs is not None:
        neckline_actual = hs["neckline_slope"] * (n - 1) + hs["neckline_intercept"]
        resultado["neckline_actual"] = round(neckline_actual, 2)
        if hs["tipo"] == "HS_TECHO":
            ruptura = bool(ultima_close < neckline_actual)
            if ruptura and vol_confirmado:
                clasif = "HEAD AND SHOULDERS -- RUPTURA DE NECKLINE CONFIRMADA (bajista)"
            elif ruptura:
                clasif = "HEAD AND SHOULDERS -- RUPTURA SIN CONFIRMAR (esperar volumen)"
            else:
                clasif = "HEAD AND SHOULDERS FORMANDOSE (riesgo de techo, vigilar neckline)"
        else:
            ruptura = bool(ultima_close > neckline_actual)
            if ruptura and vol_confirmado:
                clasif = "HEAD AND SHOULDERS INVERSO -- RUPTURA DE NECKLINE CONFIRMADA (alcista)"
            elif ruptura:
                clasif = "HEAD AND SHOULDERS INVERSO -- RUPTURA SIN CONFIRMAR (esperar volumen)"
            else:
                clasif = "HEAD AND SHOULDERS INVERSO FORMANDOSE (posible suelo, vigilar neckline)"

        resultado["vol_ratio_ruptura"] = round(vol_ratio, 2) if vol_ratio is not None else None
        resultado["clasificacion"] = clasif
        return resultado

    resultado["clasificacion"] = "SIN PATRON"
    return resultado


def run_scan(tickers, lookback=LOOKBACK_DEFAULT, breakout_vol_mult=BREAKOUT_VOL_MULT_DEFAULT, max_workers=10):
    rows, errores = [], []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(analyze_ticker, t, lookback, breakout_vol_mult): t for t in tickers}
        for fut in as_completed(futs):
            r = fut.result()
            (errores if "error" in r else rows).append(r)

    if not rows:
        return pd.DataFrame(), errores

    df = pd.DataFrame(rows)

    def _orden(c):
        if "RUPTURA CONFIRMADA" in c:
            return 0
        if "SIN CONFIRMAR" in c:
            return 1
        if "FORMANDOSE" in c:
            return 2
        return 3

    df["_orden"] = df["clasificacion"].apply(_orden)
    df = df.sort_values(["_orden"], ascending=True).drop(columns="_orden")
    df = df.reset_index(drop=True)
    df = annotate_df(df, ticker_col="ticker")
    return df, errores


def print_scan(df, solo_candidatos=False):
    if df.empty:
        print("Sin resultados.")
        return

    show = df.copy()
    if solo_candidatos:
        show = show[show["clasificacion"] != "SIN PATRON"]

    cols = ["ticker", "precio", "adx", "adx_contexto", "nivel_resistencia", "nivel_soporte", "neckline_actual",
            "vol_ratio_ruptura", "clasificacion"]
    cols = [c for c in cols if c in show.columns]
    with pd.option_context("display.width", 180):
        print(show[cols].to_string(index=False))

    if "alerta_sectorial" in show.columns:
        alertas = show[show["alerta_sectorial"] == True]  # noqa: E712
        if not alertas.empty:
            print(f"\n⚠️ {len(alertas)} de {len(show)} candidatos con el sector en Lagging/Weakening hoy "
                  f"(posible viento en contra, ver sector_context.py):")
            for _, r in alertas.iterrows():
                print(f"  {r['ticker']} -- {r.get('sector_rrg')} ({r.get('cuadrante_rrg')})")

    n_conf_alcista = df["clasificacion"].str.contains("RUPTURA CONFIRMADA.*alcista", regex=True, na=False).sum()
    n_conf_bajista = df["clasificacion"].str.contains("RUPTURA CONFIRMADA.*bajista", regex=True, na=False).sum()
    n_form = df["clasificacion"].str.contains("FORMANDOSE", na=False).sum()
    n_none = (df["clasificacion"] == "SIN PATRON").sum()
    print(f"\nResumen: {n_conf_alcista} ruptura alcista confirmada | {n_conf_bajista} ruptura bajista confirmada "
          f"| {n_form} patron formandose (vigilar) | {n_none} sin patron")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, default=None)
    parser.add_argument("--watchlist", action="store_true")
    parser.add_argument("--lookback", type=int, default=LOOKBACK_DEFAULT,
                         help="Dias habiles hacia atras para buscar el patron (default 60 = ~3 meses)")
    parser.add_argument("--vol-mult", type=float, default=BREAKOUT_VOL_MULT_DEFAULT,
                         help="Multiplo de volumen para confirmar ruptura (default 1.5)")
    parser.add_argument("--solo-candidatos", action="store_true", help="Ocultar 'SIN PATRON'")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    elif args.watchlist:
        tickers = WATCHLIST_TICKERS
    else:
        print("Especifica --tickers A,B,C o --watchlist")
        return

    print(f"Analizando {len(tickers)} tickers (Triangulos + Head & Shoulders, ventana {args.lookback}d, "
          f"ruptura >={args.vol_mult}x volumen)...")
    df, errores = run_scan(tickers, lookback=args.lookback, breakout_vol_mult=args.vol_mult, max_workers=args.workers)
    print_scan(df, solo_candidatos=args.solo_candidatos)

    if errores:
        print(f"\n{len(errores)} ticker(s) con error/historial insuficiente: {[e['ticker'] for e in errores]}")


if __name__ == "__main__":
    main()
