#!/usr/bin/env python3
"""
Turtle - Gestion de Salida Hibrida (Toma Parcial + Invalidacion de Tesis)
================================================================================

Piloto (03/10/2026) del diseño de salida acordado con Marco para las 5
estrategias con entrada Y salida fundamentadas (Turtle, Minervini,
Weinstein, Wyckoff, Elder): un stop-loss de precio fijo o un take-profit
arbitrario no es "razon de salida", es solo gestion de riesgo. La razon
de salida real tiene que ser que LA TESIS que justifico la entrada deje
de ser cierta (ver discusion sobre "invalidation-based exit" /
"thesis invalidation stop", LuxAlgo + completetradersedge.com).

Marco objeto correctamente que una invalidacion "estatica" (esperar a que
el precio vuelva al nivel ORIGINAL de entrada) devuelve toda la ganancia
antes de salir. La correccion real -- confirmada investigando como Darvas
operaba de verdad -- es que el nivel de invalidacion tiene que ser
TRAILING (sube con cada nuevo minimo/base/caja, nunca baja), y ademas se
suma una toma de ganancia PARCIAL a un multiplo fijo de riesgo para
asegurar algo cierto en el camino. Diseño acordado (03/10/2026):

  1. TOMA PARCIAL (50% de la posicion) cuando el precio alcanza
     entrada + 3 x riesgo_inicial (riesgo_inicial = entrada - stop_inicial).
     Al tocarse, el stop del 50% restante sube a breakeven (precio de
     entrada) -- nunca puede volver a perder lo ya asegurado.
  2. INVALIDACION DE TESIS para el resto (el "runner"): la regla ORIGINAL
     de salida del sistema Turtle (Richard Dennis/William Eckhardt) -- un
     canal de Donchian MAS CORTO que el de entrada, que se mueve solo
     hacia arriba. Entrada por Sistema 1 (ruptura 20d) -> sale por ruptura
     del minimo de 10 dias. Entrada por Sistema 2 (ruptura 55d) -> sale
     por ruptura del minimo de 20 dias. Es el mismo indicador que genero
     la entrada, leido en reversa -- no un precio arbitrario.
  3. Antes de tocar la toma parcial, el stop duro de respaldo es
     entrada - 2N (N=ATR20, la unidad de riesgo original de las Turtles)
     -- por si el canal de 10/20d todavia no se activa y el precio se da
     vuelta fuerte desde el dia 1.

VALIDACION (03/10/2026): se corre contra la ruptura REAL de CRDO del
22/06/2026 (System 1, 20d, cierre $302.52 sobre el canal de $274.90) con
~3 meses de datos posteriores reales -- ver bloque --validar.

Uso:
    python3 turtle_gestion_salida.py --gestionar --ticker CRDO --entrada 218.64 --fecha-entrada 2026-10-02 --sistema S1
    python3 turtle_gestion_salida.py --validar --ticker CRDO --entrada 302.52 --fecha-entrada 2026-06-22 --sistema S1

Requiere: yfinance, pandas, numpy
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from risk_reward_scanner import compute_atr
except Exception:
    def compute_atr(high, low, close, period=14):
        high = pd.Series(high).astype(float).reset_index(drop=True)
        low = pd.Series(low).astype(float).reset_index(drop=True)
        close = pd.Series(close).astype(float).reset_index(drop=True)
        prev_close = close.shift(1)
        tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
        return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

N_ATR_PERIOD = 20
STOP_INICIAL_MULT_N = 2.0        # stop duro de respaldo: entrada - 2N (unidad Turtle original)
TARGET_PARCIAL_MULT_RIESGO = 3.0  # toma parcial a 3x el riesgo inicial
PCT_PARCIAL = 0.5                 # % de la posicion que se cierra en la toma parcial

CANALES_SALIDA = {"S1": 10, "S2": 20}  # dias del canal de salida segun el sistema de entrada


def simular_gestion(hist, fecha_entrada, entrada, sistema="S1"):
    """Simula dia a dia, desde la fecha de entrada hasta el ultimo dato
    disponible, el estado de la posicion bajo el diseño hibrido acordado.
    Devuelve una lista de eventos (toma parcial, invalidacion) y el
    estado final."""
    canal_dias = CANALES_SALIDA[sistema]

    hist = hist.copy()
    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    fecha_entrada = pd.to_datetime(fecha_entrada).tz_localize(None)

    close, high, low = hist["Close"], hist["High"], hist["Low"]
    n_atr = compute_atr(high, low, close, period=N_ATR_PERIOD)
    n_atr.index = close.index  # compute_atr puede devolver RangeIndex

    if fecha_entrada not in close.index:
        # usar la primera fecha disponible en o despues de la entrada
        posteriores = close.index[close.index >= fecha_entrada]
        if len(posteriores) == 0:
            return {"error": "sin datos desde la fecha de entrada"}
        fecha_entrada = posteriores[0]

    n_en_entrada = n_atr.loc[fecha_entrada]
    if pd.isna(n_en_entrada):
        return {"error": "ATR insuficiente en la fecha de entrada"}

    stop_inicial = entrada - STOP_INICIAL_MULT_N * n_en_entrada
    riesgo_inicial = entrada - stop_inicial
    target_parcial = entrada + TARGET_PARCIAL_MULT_RIESGO * riesgo_inicial

    # canal de salida: minimo de los ultimos `canal_dias`, SIN incluir el
    # dia actual (point-in-time, igual criterio que turtle_breakout_scanner.py)
    canal_bajo = low.rolling(canal_dias).min().shift(1)

    dias_desde_entrada = close.index[close.index >= fecha_entrada]

    parcial_tomado = False
    fecha_parcial = None
    precio_parcial = None
    stop_vivo = stop_inicial
    salida_total = False
    fecha_salida = None
    precio_salida = None
    motivo_salida = None
    eventos = []

    for fecha in dias_desde_entrada:
        close_hoy = close.loc[fecha]
        high_hoy = high.loc[fecha]
        canal_hoy = canal_bajo.loc[fecha] if fecha in canal_bajo.index else np.nan

        if not parcial_tomado and high_hoy >= target_parcial:
            parcial_tomado = True
            fecha_parcial = fecha
            precio_parcial = target_parcial
            stop_vivo = entrada  # breakeven para el remanente
            eventos.append({
                "fecha": fecha.date(), "evento": "TOMA PARCIAL (50%)",
                "precio": round(target_parcial, 2),
                "detalle": f"toco {TARGET_PARCIAL_MULT_RIESGO}x riesgo inicial -- stop del resto sube a breakeven ${entrada}",
            })

        # el stop vivo del remanente nunca baja: siempre el mayor entre el
        # piso vigente (stop duro 2N, o breakeven una vez tomada la parcial)
        # y el canal de Donchian corto -- se registra cual de los dos es el
        # que manda HOY, para que el motivo de salida sea el real.
        piso_base = entrada if parcial_tomado else stop_inicial
        if pd.notna(canal_hoy) and canal_hoy > stop_vivo:
            stop_vivo = canal_hoy
        stop_vivo = max(stop_vivo, piso_base)
        # si el stop vivo ya quedo por encima del piso base (stop duro o
        # breakeven), es porque en algun momento el canal lo empujo para
        # arriba -- es el canal el que manda, sin importar si HOY puntual
        # el canal fluctuo un poco por debajo de su maximo historico
        canal_es_el_que_manda = stop_vivo > piso_base

        if not salida_total and close_hoy <= stop_vivo:
            salida_total = True
            fecha_salida = fecha
            precio_salida = close_hoy
            if canal_es_el_que_manda:
                motivo_salida = f"ruptura del canal de salida Donchian de {canal_dias}d (ya habia subido por encima del {'breakeven' if parcial_tomado else 'stop duro inicial'})"
            elif parcial_tomado:
                motivo_salida = "ruptura del breakeven del remanente (el canal todavia no habia subido tanto)"
            else:
                motivo_salida = f"stop duro inicial (entrada - {STOP_INICIAL_MULT_N}N) -- la ruptura nunca confirmo"
            eventos.append({
                "fecha": fecha.date(), "evento": "INVALIDACION DE TESIS -- cierre del remanente",
                "precio": round(close_hoy, 2), "detalle": motivo_salida,
            })
            break

    estado_final = "POSICION CERRADA" if salida_total else ("PARCIAL TOMADO, RUNNER ABIERTO" if parcial_tomado else "POSICION ABIERTA (sin eventos)")

    return {
        "ticker_entrada": round(entrada, 2),
        "sistema": sistema,
        "canal_salida_dias": canal_dias,
        "n_atr20_en_entrada": round(n_en_entrada, 2),
        "stop_inicial_2N": round(stop_inicial, 2),
        "riesgo_inicial": round(riesgo_inicial, 2),
        "target_parcial_3R": round(target_parcial, 2),
        "parcial_tomado": parcial_tomado,
        "fecha_parcial": fecha_parcial.date() if fecha_parcial else None,
        "stop_vivo_actual": round(stop_vivo, 2),
        "precio_actual": round(close.iloc[-1], 2),
        "estado": estado_final,
        "fecha_salida": fecha_salida.date() if fecha_salida else None,
        "precio_salida": round(precio_salida, 2) if precio_salida else None,
        "eventos": eventos,
    }


def imprimir_resultado(ticker, r):
    if "error" in r:
        print(f"{ticker}: {r['error']}")
        return

    print(f"\n{ticker} -- gestion hibrida (Sistema {r['sistema']}, canal de salida {r['canal_salida_dias']}d)")
    print(f"  N (ATR20) en entrada: {r['n_atr20_en_entrada']}")
    print(f"  Stop inicial (entrada - 2N): ${r['stop_inicial_2N']}  |  riesgo inicial: ${r['riesgo_inicial']}")
    print(f"  Target toma parcial (3x riesgo): ${r['target_parcial_3R']}")
    print()
    for ev in r["eventos"]:
        print(f"  [{ev['fecha']}] {ev['evento']} @ ${ev['precio']} -- {ev['detalle']}")
    if not r["eventos"]:
        print("  (sin eventos todavia -- ni toma parcial ni invalidacion se activaron)")
    print()
    print(f"  Estado actual: {r['estado']}")
    print(f"  Precio actual: ${r['precio_actual']}  |  Stop vivo del remanente: ${r['stop_vivo_actual']}")
    if r["fecha_salida"]:
        print(f"  Cierre total: {r['fecha_salida']} @ ${r['precio_salida']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, required=True)
    parser.add_argument("--entrada", type=float, required=True, help="Precio de entrada (ruptura)")
    parser.add_argument("--fecha-entrada", type=str, required=True, help="YYYY-MM-DD")
    parser.add_argument("--sistema", type=str, choices=["S1", "S2"], default="S1",
                         help="S1=ruptura 20d (canal salida 10d), S2=ruptura 55d (canal salida 20d)")
    parser.add_argument("--gestionar", action="store_true", help="Gestion en vivo de una posicion abierta")
    parser.add_argument("--validar", action="store_true", help="Igual que --gestionar, para validar contra un caso ya cerrado")
    args = parser.parse_args()

    h = yf.Ticker(args.ticker).history(period="2y", auto_adjust=True)
    r = simular_gestion(h, args.fecha_entrada, args.entrada, sistema=args.sistema)
    imprimir_resultado(args.ticker, r)


if __name__ == "__main__":
    main()
