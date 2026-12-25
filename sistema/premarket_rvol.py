#!/usr/bin/env python3
"""
Volumen Premarket Real - Wall Street Radar
============================================

Resuelve el hueco que tenia el PROMPT_MAESTRO ("RVOL premarket no
disponible"): usa tradingview-screener (gratis, sin API key) para traer
volumen premarket REAL de cualquier ticker antes de que abra el mercado.

Que calcula:
  1. Volumen premarket de hoy (acciones operadas entre 4:00 y 9:30 AM ET).
  2. "Proxy RVOL premarket" = volumen premarket hoy / promedio de volumen
     DIARIO COMPLETO de 10 dias (average_volume_10d_calc). No es un RVOL
     premarket-vs-premarket real (para eso hace falta historial premarket
     acumulado dia a dia), pero SI es una senal utilizable desde el primer
     dia: que % del volumen tipico de un dia completo ya se opero antes de
     que abra el mercado.
  3. Historial: cada corrida agrega una fila a premarket_volume_log.csv
     con fecha/ticker/volumen premarket. Despues de acumular ~10-15 dias
     de este log, se puede calcular un RVOL premarket real (hoy vs.
     promedio de premarket de dias anteriores) con la funcion
     rvol_premarket_real() de este mismo script.

Uso:
    python3 premarket_rvol.py --tickers AMAT,TER,ARM,PLTR,NIO,SPY
    python3 premarket_rvol.py --watchlist   (corre sobre toda la watchlist + SPDR)

Requiere: tradingview-screener, pandas
    pip install tradingview-screener pandas --break-system-packages
"""

import argparse
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from tradingview_screener import Query, col

from rrg_sectores import WATCHLIST_SECTORS  # noqa: E402

warnings.filterwarnings("ignore")

# NUEVO 03/09/2026, a pedido de Marco: "agrega BTC para que lo tengamos en
# la watchlist y le hagamos seguimiento pre mercado". BTC-USD se deja
# deliberadamente FUERA de WATCHLIST_SECTORS (rrg_sectores.py) en vez de
# agregarse como un grupo mas: ese script descarga todos los tickers de un
# sector en un DataFrame COMPARTIDO con SPY como benchmark y hace
# ffill()+dropna() sobre el union de fechas -- como BTC opera 24/7 (incluye
# fines de semana) y SPY no, eso rellenaria sabados/domingos con el precio
# de cierre del viernes de SPY, distorsionando la ventana de calculo del
# RS-Ratio/RS-Momentum (mezclaria dias de calendario con dias habiles
# reales). Ademas, "fuerza relativa de BTC vs SPY" no es el marco que tiene
# sentido usar aqui -- lo util es el movimiento de BTC en si, como
# indicador adelantado para las acciones cripto-adjacentes del sistema
# (COIN, RIOT, MARA, MSTR, HOOD, IREN, CLSK -- sector Cripto_Fintech), que
# siguen cerradas mientras BTC se sigue moviendo. Por eso se trackea aca,
# en el script de premarket, con su propio pipeline yfinance
# independiente (los demas scanners del sistema -- market_structure,
# elliott_monitor, vcp_scanner, etc -- ya funcionan ticker por ticker sin
# DataFrame compartido, asi que aceptan BTC-USD sin problema via
# --tickers BTC-USD si Marco quiere cruzarlo con esos tambien).
BTC_TICKER = "BTC-USD"
BTC_UMBRAL_MOVIMIENTO_PCT = 2.0  # % desde el cierre NYSE previo para marcar "movimiento relevante"
ET = ZoneInfo("America/New_York")

LOG_FILE = "premarket_volume_log.csv"

# NOTA: tradingview-screener (Query default, market="america") solo indexa
# ACCIONES, no ETFs/fondos -- SPY, XLK, etc. devuelven vacio sin importar el
# formato del ticker (probado: set_tickers, distintos exchanges, todos vacios).
# Es una limitacion real de la libreria, no de la cuenta/permmisos. Para
# volumen premarket de ETFs sectoriales, usar la API de Nasdaq.com
# (opcion #2 investigada) como respaldo si hace falta en el futuro.
SPDR_ETFS = []  # deshabilitado -- no soportado por este screener

# CAMBIO 02/09/2026: antes esta lista estaba hardcodeada y duplicada a mano
# frente a WATCHLIST_SECTORS de rrg_sectores.py -- se desincronizaba cada vez
# que se agregaba un ticker nuevo ahi (paso con MPC, PATH, PEGA, APPN, el
# grupo Robotica_Automatizacion completo, etc). Ahora se arma como UNION de:
#   1) todos los tickers de WATCHLIST_SECTORS (fuente unica de verdad), y
#   2) EXTRAS_PREMARKET: nombres que este script ya cubria pero que NO viven
#      en ningun grupo de rrg_sectores.py (mas chips/nicho, sin correlacion
#      validada a un grupo todavia).
EXTRAS_PREMARKET = [
    "KLAC", "FORM", "COHU", "ONTO", "AEHR",  # semis nicho, sin grupo propio
    "OKTA",  # ciberseguridad, sin grupo propio
    "POET",  # redes opticas, sin grupo propio
]

_watchlist_sectores_flat = [t for tickers in WATCHLIST_SECTORS.values() for t in tickers]
WATCHLIST_TICKERS = list(dict.fromkeys(_watchlist_sectores_flat + EXTRAS_PREMARKET))


def fetch_premarket(tickers):
    """Trae premarket_volume, premarket_change, close y avg 10D para una lista de tickers."""
    tickers = list(dict.fromkeys(tickers))
    _, df = (
        Query()
        .select(
            "close",
            "volume",
            "premarket_volume",
            "premarket_change",
            "premarket_close",
            "average_volume_10d_calc",
        )
        .where(col("name").isin(tickers))
        .limit(max(len(tickers) * 2, 100))
        .get_scanner_data()
    )
    df["symbol"] = df["ticker"].str.split(":").str[1]
    df = df.set_index("symbol").reindex(tickers)
    df["proxy_rvol_premarket"] = (
        df["premarket_volume"] / df["average_volume_10d_calc"]
    ).round(4)
    df["pct_of_avg_day_already_traded"] = (df["proxy_rvol_premarket"] * 100).round(2)
    return df.reset_index()


def classify_signal(row):
    p = row["proxy_rvol_premarket"]
    if pd.isna(p):
        return "Sin dato"
    if p >= 0.20:
        return "ALERTA EXTREMO - ya se opero >20% del volumen tipico de un dia completo"
    if p >= 0.10:
        return "ELEVADO - >10% del volumen tipico ya operado en premarket"
    if p >= 0.03:
        return "Normal para premarket"
    return "Bajo - poca participacion en premarket todavia"


def log_today(df, log_path=LOG_FILE):
    today = datetime.now().strftime("%Y-%m-%d")
    cols = ["symbol", "premarket_volume", "premarket_change", "close"]
    if "average_volume_10d_calc" in df.columns:
        cols.append("average_volume_10d_calc")
    if "pct_of_avg_day_already_traded" in df.columns:
        cols.append("pct_of_avg_day_already_traded")
    out = df[cols].copy()
    out.insert(0, "fecha", today)
    out.insert(1, "hora_consulta", datetime.now().strftime("%H:%M:%S"))
    path = Path(log_path)
    if path.exists():
        prev = pd.read_csv(path)
        combined = pd.concat([prev, out], ignore_index=True)
    else:
        combined = out
    combined.to_csv(path, index=False)
    return path


def rvol_premarket_real(ticker, log_path=LOG_FILE, lookback_days=10):
    path = Path(log_path)
    if not path.exists():
        return None, "Sin historial todavia - corre este script varios dias antes de usar esta funcion."
    hist = pd.read_csv(path)
    hist = hist[hist["symbol"] == ticker].drop_duplicates(subset="fecha", keep="last")
    if len(hist) < 2:
        return None, f"Solo hay {len(hist)} dia(s) de historial para {ticker} - falta acumular."
    hist = hist.sort_values("fecha")
    today_vol = hist.iloc[-1]["premarket_volume"]
    prior = hist.iloc[-(lookback_days + 1):-1]["premarket_volume"]
    if prior.empty:
        return None, "No hay dias previos suficientes."
    avg_prior = prior.mean()
    rvol = today_vol / avg_prior if avg_prior else None
    return rvol, (f"RVOL premarket real (vs. {len(prior)} dias previos): {rvol:.2f}x" if rvol else "No calculable")


def _previous_nyse_close(now_et):
    """Devuelve el datetime (ET) del ultimo cierre de NYSE (4:00 PM ET)
    antes de `now_et`, retrocediendo sobre fines de semana (NYSE no opera
    sabado/domingo -- feriados NO se manejan aqui, aproximacion simple)."""
    close_today = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
    candidate = close_today if now_et >= close_today else close_today - timedelta(days=1)
    while candidate.weekday() >= 5:  # 5=sabado, 6=domingo
        candidate -= timedelta(days=1)
    return candidate


def fetch_overnight_change(ticker, period="5d", interval="1h"):
    """Funcion GENERICA (generalizada 04/09/2026 desde la version original
    BTC-only, a pedido de Marco: "extiende con la misma mecanica a GOLD,
    SILVER y COBRE") -- mide el cambio de precio de cualquier ticker de
    yfinance desde el ULTIMO CIERRE DE NYSE (4:00 PM ET) hasta ahora, mas
    el cambio de las ultimas 24h como referencia adicional. Sirve para
    cualquier instrumento que siga cotizando mientras la bolsa de acciones
    esta cerrada -- cripto (24/7) y futuros de materias primas (COMEX/
    Globex, ~23h/dia entre domingo 6PM ET y viernes 5PM ET, cerrado en
    fines de semana) son los dos casos usados hoy en este archivo."""
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period=period, interval=interval, auto_adjust=True)
    except Exception as e:
        return {"error": str(e)}

    if hist is None or hist.empty:
        return {"error": f"sin datos de {ticker}"}

    hist.index = hist.index.tz_convert(ET)
    now_et = datetime.now(ET)

    prev_close_et = _previous_nyse_close(now_et)
    ref_idx = hist.index[hist.index <= prev_close_et]
    if len(ref_idx) == 0:
        return {"error": "sin historial suficiente para el cierre NYSE previo"}
    precio_ref = float(hist.loc[ref_idx[-1], "Close"])
    precio_actual = float(hist["Close"].iloc[-1])
    cambio_nyse_pct = round((precio_actual / precio_ref - 1) * 100, 2)

    idx_24h = hist.index[hist.index <= now_et - timedelta(hours=24)]
    precio_24h = float(hist.loc[idx_24h[-1], "Close"]) if len(idx_24h) else None
    cambio_24h_pct = round((precio_actual / precio_24h - 1) * 100, 2) if precio_24h else None

    return {
        "precio_actual": round(precio_actual, 2),
        "precio_cierre_nyse_previo": round(precio_ref, 2),
        "fecha_cierre_nyse_previo": prev_close_et.strftime("%Y-%m-%d %H:%M ET"),
        "cambio_desde_cierre_nyse_pct": cambio_nyse_pct,
        "cambio_24h_pct": cambio_24h_pct,
        "hora_actual_et": now_et.strftime("%Y-%m-%d %H:%M ET"),
    }


def print_overnight_tracker(ticker, label, umbral_pct, tickers_relacionados, unidad="$"):
    r = fetch_overnight_change(ticker)
    print(f"\n=== {label} ({ticker}) -- seguimiento overnight/pre-mercado ===")
    if "error" in r:
        print(f"  No disponible: {r['error']}")
        return
    print(f"  Precio actual: {unidad}{r['precio_actual']:,.2f}  (hora: {r['hora_actual_et']})")
    print(f"  Cierre NYSE previo ({r['fecha_cierre_nyse_previo']}): {unidad}{r['precio_cierre_nyse_previo']:,.2f}")
    print(f"  Cambio desde cierre NYSE previo: {r['cambio_desde_cierre_nyse_pct']:+.2f}%")
    if r["cambio_24h_pct"] is not None:
        print(f"  Cambio ultimas 24h: {r['cambio_24h_pct']:+.2f}%")
    if abs(r["cambio_desde_cierre_nyse_pct"]) >= umbral_pct:
        direccion = "AL ALZA" if r["cambio_desde_cierre_nyse_pct"] > 0 else "A LA BAJA"
        print(f"  *** Movimiento relevante {direccion} (>={umbral_pct}%) desde el cierre NYSE previo"
              f" -- vigilar reaccion en {tickers_relacionados} en la apertura.")


def print_btc_overnight():
    print_overnight_tracker(BTC_TICKER, "BTC-USD (Bitcoin)", BTC_UMBRAL_MOVIMIENTO_PCT,
                             "COIN/RIOT/MARA/MSTR/HOOD/IREN/CLSK (sector Cripto_Fintech)")


# NUEVO 04/09/2026, a pedido de Marco: "asi como BTC es un posible predictor
# de COIN/HOOD/MSTR, el futuro del oro (GC) seria un predictor de NEM/BVN/
# WPM?". Se valido con datos reales antes de construir (mismo criterio que
# el resto del sistema): correlacion de retornos diarios 1y vs GC=F --
# GDX 0.78, WPM 0.75, NEM 0.74, BVN 0.68, FCX 0.53; beta vs GC=F -- NEM 1.27,
# BVN 1.24, WPM 1.29, GDX 1.37, FCX 0.93. Confirma que SI hay señal real
# (las mineras se mueven con el oro, apalancadas ~1.2-1.4x por su
# apalancamiento operativo de costos fijos), pero MAS RUIDOSA que BTC-cripto
# (ahi la relacion es casi mecanica -- MSTR tiene BTC en balance, COIN cobra
# comision por volumen cripto). Las mineras cargan encima riesgo pais (BVN,
# operacion en Peru), guias de produccion, costos de diesel/mano de obra --
# catalizadores propios que pueden mover el precio en contra del oro un dia
# cualquiera. FCX se deja fuera de los "relacionados" citados en la alerta
# (es mas cobre que oro, beta 0.93 lo confirma) pero se agrega tracking de
# cobre (HG=F) por separado para ese caso. Plata (SI=F) se agrega tambien
# por simetria -- WPM tiene streams de plata ademas de oro.
METALS = {
    "GC=F": {"label": "Oro (Gold)", "umbral_pct": 1.0,
             "relacionados": "NEM/BVN/WPM/GDX (sector Mineria_Metales, oro)"},
    "SI=F": {"label": "Plata (Silver)", "umbral_pct": 2.0,
              "relacionados": "WPM (streams de plata) y mineras de plata en general"},
    "HG=F": {"label": "Cobre (Copper)", "umbral_pct": 1.5,
              "relacionados": "FCX (mas cobre que oro, beta 0.93 vs GC=F) y demandas ligadas a infraestructura/EV"},
}


def print_metals_overnight():
    for ticker, cfg in METALS.items():
        print_overnight_tracker(ticker, cfg["label"], cfg["umbral_pct"], cfg["relacionados"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, default=None, help="Lista separada por comas")
    parser.add_argument("--watchlist", action="store_true", help="Usa toda la watchlist + SPDR")
    parser.add_argument("--no-log", action="store_true", help="No guardar en el historial")
    parser.add_argument("--btc", action="store_true", help="Solo muestra el seguimiento overnight de BTC-USD")
    parser.add_argument("--metals", action="store_true",
                         help="Solo muestra el seguimiento overnight de Oro/Plata/Cobre (GC=F/SI=F/HG=F)")
    args = parser.parse_args()

    if args.btc:
        print_btc_overnight()
        return

    if args.metals:
        print_metals_overnight()
        return

    if args.watchlist:
        tickers = SPDR_ETFS + WATCHLIST_TICKERS
    elif args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    else:
        tickers = SPDR_ETFS

    print(f"Consultando premarket real de {len(tickers)} tickers via tradingview-screener...")
    df = fetch_premarket(tickers)
    df["senal"] = df.apply(classify_signal, axis=1)
    # NUEVO 10/09/2026, a pedido de Marco: columna fija que deja explicito que
    # este scanner es PRE-APERTURA (precio premarket via tradingview-screener,
    # antes de las 9:30 ET) -- para no confundirlo con intraday_movers.py, que
    # es el que corresponde correr ya con el mercado abierto.
    df["momento_mercado"] = "PRE-APERTURA (premarket)"

    missing = df[df["premarket_volume"].isna()]["symbol"].tolist()
    df = df.dropna(subset=["premarket_volume"])
    df = df.sort_values("proxy_rvol_premarket", ascending=False)

    cols = ["symbol", "close", "premarket_close", "premarket_change",
            "premarket_volume", "average_volume_10d_calc", "pct_of_avg_day_already_traded",
            "senal", "momento_mercado"]
    print("\n" + df[cols].to_string(index=False))

    if missing:
        print(f"\nSin dato de premarket (mercado cerrado, delisted, o sin match): {missing}")

    if not args.no_log:
        path = log_today(df)
        print(f"\nHistorial actualizado en: {path.resolve()}")
        print("(Cuando haya >=10 dias acumulados, usar rvol_premarket_real(ticker) para RVOL premarket real)")

    if args.watchlist:
        print_btc_overnight()
        print_metals_overnight()


if __name__ == "__main__":
       main()
