#!/usr/bin/env python3
"""
Risk/Reward Scanner (ATR + Stop + Target) - Wall Street Radar
================================================================

Nace del analisis manual que hicimos el 09/08/2026 sobre PLTR: Marco
propuso una entrada al precio de mercado con stop en $162 y target en el
ATH ($207.52), calculando un R/R de 3.55:1. Al calcular el ATR14 real
($9.27, 5.39% del precio) se vio que ese stop equivalia a apenas 1.08x
ATR -- mas ajustado que el estandar de 1.5x-2x ATR usado para evitar
que el ruido normal de la vela dispare el stop sin que la tendencia se
haya roto de verdad. Este scanner automatiza esa misma verificacion
para cualquier ticker, en vez de calcularla a mano cada vez.

QUE HACE:
  1. Calcula ATR14 (Wilder, igual metodologia que adx_scanner.py) y lo
     expresa en $ y en % del precio.
  2. Sugiere 2 stops tecnicos de referencia:
       - Stop por ATR (entrada - 1.5x ATR14, el multiplo estandar)
       - Stop por swing low reciente (reutiliza _swings() de
         triangle_hs_scanner.py -- el ultimo minimo local real, no un
         numero redondo arbitrario)
  3. Target por defecto: maximo de 52 semanas (referencia de "recorrido
     hasta la resistencia mas obvia"). Se puede reemplazar con --target.
  4. Si el usuario pasa --stop propio (ej. el nivel que esta evaluando
     a mano), lo compara contra el ATR real y avisa si el stop es mas
     ajustado que 1.5x ATR ("riesgo de whipsaw" -- mismo hallazgo que en
     PLTR).
  5. Calcula el ratio Riesgo/Beneficio (R/R) para cada combinacion de
     stop disponible.

ESTO NO ES UNA SEÑAL DE ENTRADA. Es una calculadora de contexto para
evaluar una idea de trade que ya identificaste por otro medio (ficha
Elliott/Wyckoff, scanner de patron, etc.) -- el mismo uso que le dimos
a mano con PLTR. Regla R4 (volumen) y el resto del pipeline siguen
aplicando antes de asignar capital.

TARGET POR FIBONACCI (--target fibo, agregado 03/10/2026): unica pieza
que se rescato de investigar el sistema completo de John Carter para el
TTM Squeeze -- su filtro de entrada (precio sobre EMA34 + medias
escalonadas + cerca de maximos de 52 semanas) ya lo cubre, mas estricto,
minervini_trend_template_scanner.py, y su stop de 2x ATR ya era un
parametro de este mismo scanner. Lo unico nuevo era el target por
extension de Fibonacci, util cuando el precio ya rompio el maximo de
52 semanas y ese "techo obvio" deja de servir de referencia (el caso
tipico de una accion en tendencia fuerte).

  Toma el ultimo tramo de impulso A->B detectable (reusa _swings() de
  triangle_hs_scanner.py, igual que el stop por swing low) y proyecta
  desde el ultimo retroceso C (o desde el precio actual si todavia no
  hay un pivote de retroceso formado) usando las razones clasicas
  127.2% / 161.8% / 200% / 261.8% del tramo A->B. El nivel 161.8% se
  usa como target "principal" para el calculo de R/R y el ordenamiento;
  los otros 3 se muestran como referencia de objetivos escalonados.

  TODAVIA NO validado contra el historial real de Marco (igual que el
  resto de los indicadores nuevos de esta serie) -- es un objetivo de
  referencia, no una garantia de que el precio llegue ahi.

Uso:
    python3 risk_reward_scanner.py --watchlist
    python3 risk_reward_scanner.py --tickers PLTR,WDC,IONQ,RDW
    python3 risk_reward_scanner.py --tickers PLTR --stop 162 --target 207.52
    python3 risk_reward_scanner.py --tickers PLTR --stop 162 --target 207.52 --entrada 172.01
    python3 risk_reward_scanner.py --tickers CRDO --target fibo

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
    from triangle_hs_scanner import _swings, PIVOTE_K
except Exception:
    PIVOTE_K = 3

    def _swings(high, low, k=PIVOTE_K):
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

ATR_PERIOD_DEFAULT = 14
ATR_STOP_MULT_DEFAULT = 1.5     # multiplo estandar para evitar whipsaw
ATR_STOP_MULT_AMPLIO = 2.0
ATR_MULT_MINIMO_SANO = 1.5      # por debajo de esto, se avisa "stop ajustado"

FIBO_RATIOS = [1.272, 1.618, 2.0, 2.618]
FIBO_TARGET_PRINCIPAL = 1.618   # nivel clasico usado como target para el R/R y el orden
FIBO_DIRECCION_PERIODO = 20     # mismo periodo que usan ER/CHOP para "direccion de precio"


def _detectar_direccion(close, periodo=FIBO_DIRECCION_PERIODO):
    if len(close) <= periodo:
        return "ALCISTA"
    return "ALCISTA" if close.iloc[-1] > close.iloc[-1 - periodo] else "BAJISTA"


def _ultima_pierna_fibo(high, low, close, direccion, k=PIVOTE_K):
    """Encuentra el tramo de impulso A->B mas reciente (reusa _swings(),
    igual que el stop por swing low) y el retroceso C desde el cual se
    proyectan las extensiones. Si no hay todavia un pivote de retroceso
    formado despues de B, usa el precio actual como C -- proyecta desde
    donde esta el precio ahora mismo, no desde un retroceso que todavia
    no ocurrio."""
    swing_highs, swing_lows = _swings(high.values, low.values, k=k)
    if not swing_highs or not swing_lows:
        return None

    close_actual = close.iloc[-1]

    if direccion == "ALCISTA":
        b_idx, b_price = swing_highs[-1]
        candidatos_a = [sl for sl in swing_lows if sl[0] < b_idx]
        if not candidatos_a:
            return None
        a_idx, a_price = candidatos_a[-1]
        candidatos_c = [sl for sl in swing_lows if sl[0] > b_idx]
        c_price = candidatos_c[-1][1] if candidatos_c else close_actual
        impulso = b_price - a_price
        if impulso <= 0:
            return None
        niveles = {r: round(c_price + impulso * r, 2) for r in FIBO_RATIOS}
    else:
        b_idx, b_price = swing_lows[-1]
        candidatos_a = [sh for sh in swing_highs if sh[0] < b_idx]
        if not candidatos_a:
            return None
        a_idx, a_price = candidatos_a[-1]
        candidatos_c = [sh for sh in swing_highs if sh[0] > b_idx]
        c_price = candidatos_c[-1][1] if candidatos_c else close_actual
        impulso = a_price - b_price
        if impulso <= 0:
            return None
        niveles = {r: round(c_price - impulso * r, 2) for r in FIBO_RATIOS}

    return {
        "a_price": round(a_price, 2),
        "b_price": round(b_price, 2),
        "c_price": round(c_price, 2),
        "niveles": niveles,
    }


def compute_atr(high, low, close, period=ATR_PERIOD_DEFAULT):
    """ATR de Wilder (misma metodologia de suavizado que compute_adx() en
    adx_scanner.py -- EWM con alpha=1/periodo). Reutilizable."""
    high = pd.Series(high).astype(float).reset_index(drop=True)
    low = pd.Series(low).astype(float).reset_index(drop=True)
    close = pd.Series(close).astype(float).reset_index(drop=True)
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def _ultimo_swing_low(high, low, close_ref, k=PIVOTE_K):
    """Devuelve el precio del swing low mas reciente por debajo del precio
    actual (close_ref), o None si no hay ninguno detectable."""
    _, swing_lows = _swings(high.values, low.values, k=k)
    candidatos = [p for _, p in swing_lows if p < close_ref]
    if not candidatos:
        return None
    # el ultimo de la lista es el mas reciente (swing_lows viene ordenado por indice)
    return candidatos[-1]


def analyze_ticker(ticker, atr_period=ATR_PERIOD_DEFAULT, stop_custom=None, target_custom=None,
                    entrada_custom=None, target_mode="default"):
    try:
        h = yf.Ticker(ticker).history(period="1y", auto_adjust=True)
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}

    if h is None or len(h) < atr_period * 3:
        return {"ticker": ticker, "error": "historial insuficiente"}

    close_series = h["Close"]
    atr = compute_atr(h["High"], h["Low"], h["Close"], period=atr_period)
    atr_actual = atr.iloc[-1]

    precio_actual = round(close_series.iloc[-1], 2)
    entrada = round(entrada_custom, 2) if entrada_custom is not None else precio_actual

    if pd.isna(atr_actual):
        return {"ticker": ticker, "error": "ATR no calculable (historial insuficiente)"}

    atr_pct = round(atr_actual / entrada * 100, 2)

    stop_atr15 = round(entrada - ATR_STOP_MULT_DEFAULT * atr_actual, 2)
    stop_atr2 = round(entrada - ATR_STOP_MULT_AMPLIO * atr_actual, 2)

    swing_low = _ultimo_swing_low(h["High"].reset_index(drop=True), h["Low"].reset_index(drop=True), entrada)

    target_52w = round(close_series.iloc[-252:].max(), 2) if len(close_series) >= 252 else round(close_series.max(), 2)

    fibo_info = None
    direccion_fibo = None
    if target_mode == "fibo":
        direccion_fibo = _detectar_direccion(close_series)
        fibo_info = _ultima_pierna_fibo(
            h["High"].reset_index(drop=True), h["Low"].reset_index(drop=True),
            close_series.reset_index(drop=True), direccion_fibo,
        )
        if fibo_info:
            target = fibo_info["niveles"][FIBO_TARGET_PRINCIPAL]
        else:
            target_52w_bajista = round(close_series.iloc[-252:].min(), 2) if len(close_series) >= 252 else round(close_series.min(), 2)
            target = target_52w if direccion_fibo == "ALCISTA" else target_52w_bajista
    else:
        target = round(target_custom, 2) if target_custom is not None else target_52w

    def rr(stop_val, target_val):
        if stop_val is None or pd.isna(stop_val):
            return None, None
        riesgo = entrada - stop_val
        recorrido = target_val - entrada
        if riesgo <= 0:
            return None, None
        return round(riesgo / entrada * 100, 2), round(recorrido / riesgo, 2) if recorrido > 0 else 0.0

    riesgo_atr15_pct, rr_atr15 = rr(stop_atr15, target)
    riesgo_swing_pct, rr_swing = rr(swing_low, target) if swing_low else (None, None)

    row = {
        "ticker": ticker,
        "precio": precio_actual,
        "entrada": entrada,
        "atr14": round(atr_actual, 2),
        "atr14_pct": atr_pct,
        "stop_atr_1.5x": stop_atr15,
        "riesgo_atr15_pct": riesgo_atr15_pct,
        "swing_low_reciente": round(swing_low, 2) if swing_low else None,
        "riesgo_swing_pct": riesgo_swing_pct,
        "target": target,
        "recorrido_pct": round((target - entrada) / entrada * 100, 2),
        "rr_stop_atr15": rr_atr15,
        "rr_stop_swing": rr_swing,
    }

    if target_mode == "fibo":
        row["fibo_direccion"] = direccion_fibo
        if fibo_info:
            row["fibo_A"] = fibo_info["a_price"]
            row["fibo_B"] = fibo_info["b_price"]
            row["fibo_C"] = fibo_info["c_price"]
            for r in FIBO_RATIOS:
                row[f"fibo_{r}"] = fibo_info["niveles"][r]
        else:
            row["fibo_aviso"] = "sin tramo A-B-C detectable -- usando maximo/minimo de 52 semanas de respaldo"

    if stop_custom is not None:
        riesgo_custom = entrada - stop_custom
        if riesgo_custom > 0:
            atr_multiplo = round(riesgo_custom / atr_actual, 2)
            riesgo_custom_pct, rr_custom = rr(stop_custom, target)
            row["stop_custom"] = round(stop_custom, 2)
            row["riesgo_custom_pct"] = riesgo_custom_pct
            row["atr_multiplo_custom"] = atr_multiplo
            row["rr_custom"] = rr_custom
            row["alerta_stop"] = (
                f"STOP AJUSTADO -- {atr_multiplo}x ATR (< {ATR_MULT_MINIMO_SANO}x), riesgo de whipsaw"
                if atr_multiplo < ATR_MULT_MINIMO_SANO else "OK -- stop dentro de rango sano de ATR"
            )
        else:
            row["alerta_stop"] = "stop invalido (por encima de la entrada)"

    return row


def run_scan(tickers, atr_period=ATR_PERIOD_DEFAULT, stop_custom=None, target_custom=None,
             entrada_custom=None, target_mode="default", max_workers=10):
    rows, errores = [], []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {
            ex.submit(analyze_ticker, t, atr_period, stop_custom, target_custom, entrada_custom, target_mode): t
            for t in tickers
        }
        for fut in as_completed(futs):
            r = fut.result()
            (errores if "error" in r else rows).append(r)

    if not rows:
        return pd.DataFrame(), errores

    df = pd.DataFrame(rows)
    orden_col = "rr_custom" if "rr_custom" in df.columns else "rr_stop_atr15"
    df = df.sort_values(orden_col, ascending=False, na_position="last").reset_index(drop=True)
    df = annotate_df(df, ticker_col="ticker")
    return df, errores


def print_scan(df, modo_custom, modo_fibo=False):
    if df.empty:
        print("Sin resultados.")
        return

    with pd.option_context("display.width", 200):
        if modo_fibo:
            cols = ["ticker", "precio", "fibo_direccion", "fibo_A", "fibo_B", "fibo_C",
                    "fibo_1.272", "fibo_1.618", "fibo_2.0", "fibo_2.618",
                    "stop_atr_1.5x", "target", "recorrido_pct", "rr_stop_atr15", "fibo_aviso"]
            cols = [c for c in cols if c in df.columns]
            print(df[cols].to_string(index=False))
        elif modo_custom:
            cols = ["ticker", "entrada", "atr14", "atr14_pct", "stop_custom", "riesgo_custom_pct",
                    "atr_multiplo_custom", "target", "recorrido_pct", "rr_custom", "alerta_stop"]
            cols = [c for c in cols if c in df.columns]
            print(df[cols].to_string(index=False))
        else:
            cols = ["ticker", "precio", "atr14", "atr14_pct", "stop_atr_1.5x", "riesgo_atr15_pct",
                     "swing_low_reciente", "riesgo_swing_pct", "target", "recorrido_pct",
                     "rr_stop_atr15", "rr_stop_swing"]
            print(df[cols].to_string(index=False))

    if not modo_custom and not modo_fibo:
        n_rr2 = (df["rr_stop_atr15"] >= 2.0).sum()
        print(f"\nResumen: {n_rr2} de {len(df)} tickers con R/R >= 2:1 usando stop de 1.5x ATR y target = maximo 52 semanas.")

    if modo_fibo:
        print("\nTarget 'principal' (columna target / recorrido_pct / rr_stop_atr15) = extension 161.8%")
        print("del tramo A->B, el nivel clasico mas usado. Las columnas fibo_1.272/2.0/2.618 son objetivos")
        print("escalonados adicionales (tomar parte de la posicion en cada uno, en vez de un solo target).")
        print("A = inicio del impulso, B = fin del impulso (swing high/low mas reciente), C = retroceso")
        print("desde donde se proyecta (o el precio actual, si todavia no hay un retroceso formado).")
        print("TODAVIA NO validado contra el historial real de Marco -- objetivo de referencia, no garantia.")

    print("\nRecordatorio: esto NO es una señal de entrada -- es una calculadora de contexto")
    print("para una idea de trade ya identificada por otro medio (ficha Elliott/Wyckoff, patron,")
    print("etc.). Un stop por debajo de 1.5x ATR tiene mayor riesgo de saltar por ruido normal,")
    print("no porque la tendencia se haya roto. Regla R4 sigue aplicando antes de asignar capital.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, default=None)
    parser.add_argument("--watchlist", action="store_true")
    parser.add_argument("--periodo-atr", type=int, default=ATR_PERIOD_DEFAULT)
    parser.add_argument("--stop", type=float, default=None,
                         help="Stop propio a evaluar (solo tiene sentido con 1 ticker en --tickers)")
    parser.add_argument("--target", type=str, default=None,
                         help="Target propio (numero), o 'fibo' para extension de Fibonacci "
                              "(default: maximo de 52 semanas)")
    parser.add_argument("--entrada", type=float, default=None,
                         help="Precio de entrada a usar en vez del precio actual (default: cierre mas reciente)")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    elif args.watchlist:
        tickers = WATCHLIST_TICKERS
    else:
        print("Especifica --tickers A,B,C o --watchlist")
        return

    target_mode = "default"
    target_value = None
    if args.target is not None:
        if args.target.strip().lower() == "fibo":
            target_mode = "fibo"
        else:
            target_mode = "fixed"
            target_value = float(args.target)

    if (args.stop is not None or target_mode != "default") and len(tickers) > 1:
        print("AVISO: --stop/--target estan pensados para evaluar UN ticker a la vez -- "
              "se van a aplicar igual al resto de la lista, lo cual probablemente no tiene sentido.\n")

    print(f"Analizando {len(tickers)} tickers (ATR14 Wilder + stop sugerido + R/R)...")
    df, errores = run_scan(tickers, atr_period=args.periodo_atr, stop_custom=args.stop,
                            target_custom=target_value, entrada_custom=args.entrada,
                            target_mode=target_mode, max_workers=args.workers)

    modo_custom = args.stop is not None
    modo_fibo = target_mode == "fibo"
    print_scan(df, modo_custom, modo_fibo)

    if errores:
        print(f"\n{len(errores)} ticker(s) con error/historial insuficiente: {[e['ticker'] for e in errores]}")


if __name__ == "__main__":
    main()
