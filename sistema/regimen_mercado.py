#!/usr/bin/env python3
"""
Regimen de Mercado (SPY + VIX) - Wall Street Radar
================================================================================

Paso 1 del plan de la cartilla "regimenes de mercado" (04/10/2026). Clasifica
CADA DIA en uno de 6 regimenes = tendencia (3 estados) x volatilidad (2).

DECISIONES DE MARCO (04/10/2026), fijadas ANTES de ver ningun resultado:
  - Serie: SPY (indice; el ponente advierte que las acciones individuales
    cambian de regimen por eventos propios, un indice "quita ruido").
  - Tendencia: cruce de 2 EMAs con banda (lo mas robusto entre activos en la
    ponencia de Carlos Puig). EMA50 contra EMA200 de SPY; spread =
    EMA50 / EMA200 - 1.
        ALCISTA  si spread >  +1%
        BAJISTA  si spread <  -1%
        LATERAL  si esta dentro de la banda (la banda ES la "banda muerta":
                 el estado solo cambia cuando el cruce se confirma con margen)
  - Volatilidad: VIX de hoy contra la MEDIANA ACUMULADA de todos los dias
    ANTERIORES (shift(1): hoy no entra en su propia mediana, sin mirar al
    futuro -- a diferencia de un corte fijo calculado con todo el historial).
        ALTA si VIX > mediana acumulada previa, BAJA si no.
  - Historia: 10 años.

AGRUPACION (decision de Marco, 05/10/2026, tomada por tamaño de muestra y antes
de cruzar con ningun sistema): LATERAL y BAJISTA se agrupan como "NO ALCISTA",
porque por separado tienen muy pocos dias (lateral con vol. baja 24, bajista
con vol. baja 10 en 10 años). El analisis usa entonces 4 celdas (columna
regimen4): ALCISTA / NO ALCISTA x VOL ALTA / BAJA. Las 6 celdas originales se
siguen guardando (columna regimen) por si hace falta el detalle.

PARAMETROS FIJOS (no se tocan mirando resultados de estrategias): EMA 50/200,
banda 1%. Cambiarlos despues de mirar como rinden los sistemas en cada celda
seria el mismo sobreajuste a ojo que ya evitamos con Wyckoff. Si hubiera que
cambiarlos por una razon distinta (ej. datos), se anota por que.

SALIDA: tabla de dias por celda, estabilidad (cuantas veces cambia el estado
de tendencia por año: un indicador que parpadea sirve poco), distribucion por
año, y un CSV diario (regimen_diario.csv) para etiquetar despues los trades de
cada backtest por su fecha de entrada.

Uso:
    python3 regimen_mercado.py
    python3 regimen_mercado.py --años 10 --csv regimen_diario.csv

Requiere: yfinance, pandas, numpy
"""

import argparse
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

EMA_RAPIDA = 50
EMA_LENTA = 200
BANDA = 0.01
MIN_DIAS_VIX = 252   # historia minima del VIX para que la mediana acumulada tenga sentido


def _descargar(ticker, periodo):
    h = yf.Ticker(ticker).history(period=periodo, auto_adjust=True)
    s = h["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


def clasificar(años=10):
    """DataFrame diario con tendencia, volatilidad y regimen de cada dia de los
    ultimos `años` años. Los indicadores se calculan con historia mas larga
    (warm-up de EMAs y mediana del VIX) y se recorta al final."""
    spy = _descargar("SPY", "max")
    vix = _descargar("^VIX", "max")

    ema_r = spy.ewm(span=EMA_RAPIDA, adjust=False).mean()
    ema_l = spy.ewm(span=EMA_LENTA, adjust=False).mean()
    spread = ema_r / ema_l - 1
    tendencia = pd.Series(np.where(spread > BANDA, "ALCISTA", np.where(spread < -BANDA, "BAJISTA", "LATERAL")),
                          index=spread.index)
    # las EMAs necesitan ~EMA_LENTA ruedas para dejar de depender de su arranque
    tendencia.iloc[:EMA_LENTA] = np.nan

    mediana_prev = vix.expanding(min_periods=MIN_DIAS_VIX).median().shift(1)
    vol = pd.Series(np.where(vix > mediana_prev, "ALTA", "BAJA"), index=vix.index)
    vol[mediana_prev.isna()] = np.nan

    df = pd.DataFrame({"spy": spy, "spread_ema": spread, "tendencia": tendencia})
    df = df.join(pd.DataFrame({"vix": vix, "vix_mediana_previa": mediana_prev, "volatilidad": vol}), how="left")
    df[["vix", "vix_mediana_previa", "volatilidad"]] = df[["vix", "vix_mediana_previa", "volatilidad"]].ffill()
    df = df.dropna(subset=["tendencia", "volatilidad"])
    df["regimen"] = df["tendencia"] + " | VOL " + df["volatilidad"]
    df["grupo_tendencia"] = np.where(df["tendencia"] == "ALCISTA", "ALCISTA", "NO ALCISTA")
    df["regimen4"] = df["grupo_tendencia"] + " | VOL " + df["volatilidad"]

    fin = df.index[-1]
    return df[df.index >= fin - pd.DateOffset(years=años)]


def cargar_regimen_diario(path="regimen_diario.csv"):
    """Para etiquetar trades despues: devuelve la serie regimen4 (4 celdas) indexada por fecha."""
    d = pd.read_csv(path, parse_dates=["fecha"]).set_index("fecha")
    return d["regimen4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--años", type=int, default=10)
    ap.add_argument("--csv", type=str, default="regimen_diario.csv")
    a = ap.parse_args()

    df = clasificar(a.años)
    print(f"Regimenes diarios: {df.index[0].date()} -> {df.index[-1].date()} ({len(df)} dias)")
    print(f"Tendencia: EMA{EMA_RAPIDA}/EMA{EMA_LENTA} de SPY con banda de +-{BANDA * 100:.0f}% | "
          f"Volatilidad: VIX vs mediana acumulada previa\n")

    print("Dias por celda de regimen:")
    cnt = df.groupby(["tendencia", "volatilidad"]).size().unstack("volatilidad").reindex(["ALCISTA", "LATERAL", "BAJISTA"])
    cnt["TOTAL"] = cnt.sum(axis=1)
    cnt["% dias"] = (cnt["TOTAL"] / cnt["TOTAL"].sum() * 100).round(1)
    print(cnt.to_string())

    print("\nCeldas que se usan (LATERAL + BAJISTA agrupados como NO ALCISTA):")
    c4 = df.groupby(["grupo_tendencia", "volatilidad"]).size().unstack("volatilidad").reindex(["ALCISTA", "NO ALCISTA"])
    c4["TOTAL"] = c4.sum(axis=1)
    c4["% dias"] = (c4["TOTAL"] / c4["TOTAL"].sum() * 100).round(1)
    print(c4.to_string())
    menos = c4[["ALTA", "BAJA"]].stack()
    chicas = [f"{a} | VOL {b}" for (a, b), n in menos.items() if n < 100]
    if chicas:
        print(f"  Celdas con menos de 100 dias (poca muestra, cuidado al interpretar): {', '.join(chicas)}")

    print("\nEstabilidad (cambios de estado de tendencia por año; menos = mas estable):")
    cambios = (df["tendencia"] != df["tendencia"].shift(1)).astype(int)
    cambios.iloc[0] = 0
    por_anio = cambios.groupby(df.index.year).sum()
    print("  " + " | ".join(f"{y}: {n}" for y, n in por_anio.items()))
    tramos = (df["tendencia"] != df["tendencia"].shift(1)).cumsum()
    dur = df.groupby(tramos).size()
    print(f"  Duracion mediana de un tramo de tendencia: {int(dur.median())} dias | tramos de 5 dias o menos: "
          f"{int((dur <= 5).sum())} de {len(dur)}")

    print("\nTendencia por año (% de dias):")
    pct = (df.groupby([df.index.year, "tendencia"]).size().unstack("tendencia").fillna(0)
           .pipe(lambda x: x.div(x.sum(axis=1), axis=0) * 100).round(0).astype(int))
    print(pct.reindex(columns=["ALCISTA", "LATERAL", "BAJISTA"]).fillna(0).astype(int).to_string())

    out = df.copy()
    out.index.name = "fecha"
    out.to_csv(a.csv)
    print(f"\nGuardado: {a.csv} (una fila por dia; sirve para etiquetar los trades por fecha de entrada)")


if __name__ == "__main__":
    main()
