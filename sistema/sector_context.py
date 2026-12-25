#!/usr/bin/env python3
"""
Sector Context - Wall Street Radar
=======================================

Por que existe: 24/07/2026, entrada_limpia marco MRVL/MU/LRCX/COHR como
"setup tecnico limpio" el mismo dia en que los 4 cayeron 4.6%-9.8% por
una rotacion sectorial concentrada (Semiconductores y Redes_Opticas, los
2 sectores a los que pertenecen, ya estaban en cuadrante "Lagging" del
RRG ANTES de que el precio lo reflejara del todo). Marco señalo, con
razon, que ninguna de las estrategias de entrada del sistema (ni
trend_strength_scanner ni las 7 de confluence_scanner) tiene un filtro
de rotacion sectorial / riesgo macro -- pueden marcar "señal tecnica
limpia" en un ticker que al mismo tiempo esta siendo arrastrado por una
liquidacion sectorial amplia.

Este modulo NO es un scanner nuevo -- es una funcion de apoyo que
cualquier scanner de entrada puede importar para anotar, junto a su
propia señal, en que cuadrante RRG esta el sector del ticker HOY. No
bloquea ni descarta señales (eso seria una regla mas fuerte de lo que
la evidencia todavia soporta) -- solo agrega el contexto para que la
decision final sea mas informada, igual que Capital Guardian anota
riesgos sin prohibir todo automaticamente.

Cuadrantes RRG (ver rrg_sectores.py):
  Leading     -> fuerza relativa alta Y ganando momentum (mejor contexto)
  Improving   -> fuerza relativa baja pero GANANDO momentum (mejorando)
  Weakening   -> fuerza relativa alta pero PERDIENDO momentum (alerta)
  Lagging     -> fuerza relativa baja Y perdiendo momentum (peor contexto,
                 el que atrapo a MRVL/MU/LRCX/COHR hoy)

Requiere que `rrg_sectores.py --outdir .` se haya corrido hoy (o el dia
habil mas reciente) -- si el archivo no existe o es viejo, devuelve
contexto "sin datos" en vez de fallar.

Uso como libreria:
    from sector_context import get_sector_context, sector_warning
    ctx = get_sector_context("MRVL")
    # {"ticker": "MRVL", "sector": "Semiconductores", "cuadrante": "Lagging",
    #  "rs_ratio": 99.25, "rs_momentum": 98.37, "fecha": "2026-07-24"}
    warn = sector_warning("MRVL")
    # "⚠️ Sector Semiconductores en LAGGING (RRG) -- posible viento en contra"
"""

import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from rrg_sectores import WATCHLIST_SECTORS
except Exception:
    WATCHLIST_SECTORS = {}

RRG_WATCHLIST_CSV = "rrg_sectores_watchlist.csv"

CUADRANTES_ALERTA = {"Lagging", "Weakening"}

_TICKER_TO_SECTOR = {}
for _sector, _tickers in WATCHLIST_SECTORS.items():
    for _t in _tickers:
        # un ticker puede estar en mas de un sector (ej. TSLA en Megacap_Tech
        # y Automotriz_EV) -- guardamos todos, no solo el primero
        _TICKER_TO_SECTOR.setdefault(_t, []).append(_sector)


def _load_rrg_table(path=RRG_WATCHLIST_CSV):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def get_sector_context(ticker, path=RRG_WATCHLIST_CSV):
    """Devuelve el/los sector(es) del ticker + cuadrante RRG de HOY (o None
    si no hay dato). Si el ticker esta en mas de un sector, devuelve el de
    peor cuadrante (Lagging > Weakening > Improving > Leading) -- el mas
    conservador para efectos de advertencia."""
    sectores = _TICKER_TO_SECTOR.get(ticker.upper())
    if not sectores:
        return None

    rrg = _load_rrg_table(path)
    if rrg is None or rrg.empty:
        return {"ticker": ticker, "sectores": sectores, "cuadrante": None,
                "rs_ratio": None, "rs_momentum": None, "fecha": None,
                "nota": "rrg_sectores_watchlist.csv no encontrado -- correr rrg_sectores.py --outdir ."}

    orden_severidad = {"Lagging": 0, "Weakening": 1, "Improving": 2, "Leading": 3}
    mejor = None
    for s in sectores:
        fila = rrg[rrg["sector"] == s]
        if fila.empty:
            continue
        fila = fila.iloc[0]
        cand = {"ticker": ticker, "sector": s, "cuadrante": fila["cuadrante"],
                "rs_ratio": fila["rs_ratio"], "rs_momentum": fila["rs_momentum"],
                "fecha": fila["fecha"]}
        if mejor is None or orden_severidad.get(cand["cuadrante"], 9) < orden_severidad.get(mejor["cuadrante"], 9):
            mejor = cand

    if mejor is None:
        return {"ticker": ticker, "sectores": sectores, "cuadrante": None,
                "rs_ratio": None, "rs_momentum": None, "fecha": None,
                "nota": "sector no encontrado en rrg_sectores_watchlist.csv"}
    return mejor


def sector_warning(ticker, path=RRG_WATCHLIST_CSV):
    """Texto corto de advertencia si el sector del ticker esta en Lagging o
    Weakening hoy -- None si esta en Improving/Leading o si no hay datos."""
    ctx = get_sector_context(ticker, path=path)
    if ctx is None or ctx.get("cuadrante") is None:
        return None
    if ctx["cuadrante"] in CUADRANTES_ALERTA:
        return f"⚠️ Sector {ctx['sector']} en {ctx['cuadrante'].upper()} (RRG) -- posible viento en contra"
    return None


def annotate_df(df, ticker_col="ticker", path=RRG_WATCHLIST_CSV):
    """Agrega columnas sector_rrg / cuadrante_rrg / alerta_sectorial a un
    DataFrame que ya tiene una columna de ticker -- para usar desde
    cualquier scanner sin reescribir la logica de lookup."""
    if df is None or df.empty or ticker_col not in df.columns:
        return df
    sectores, cuadrantes, alertas = [], [], []
    for t in df[ticker_col]:
        ctx = get_sector_context(t, path=path)
        if ctx is None:
            sectores.append(None); cuadrantes.append(None); alertas.append(None)
        else:
            sectores.append(ctx.get("sector") or "+".join(ctx.get("sectores", []) or []))
            cuadrantes.append(ctx.get("cuadrante"))
            alertas.append(ctx.get("cuadrante") in CUADRANTES_ALERTA if ctx.get("cuadrante") else False)
    df = df.copy()
    df["sector_rrg"] = sectores
    df["cuadrante_rrg"] = cuadrantes
    df["alerta_sectorial"] = alertas
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, required=True, help="Lista separada por comas")
    args = parser.parse_args()
    for t in [x.strip().upper() for x in args.tickers.split(",")]:
        ctx = get_sector_context(t)
        if ctx is None:
            print(f"{t}: no encontrado en WATCHLIST_SECTORS")
            continue
        print(f"{t}: {ctx}")
        w = sector_warning(t)
        if w:
            print(f"  {w}")
