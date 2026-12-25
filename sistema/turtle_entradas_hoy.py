#!/usr/bin/env python3
"""
Turtle - Entradas de hoy sobre la watchlist (Wall Street Radar)
================================================================

Responde una sola pregunta: "con las MISMAS reglas del sistema Turtle que ya
validamos en el backtest, hay alguna entrada valida hoy en la watchlist?"

No reinventa nada: reutiliza las funciones de backtest_turtle_hibrido.py y
turtle_gestion_salida.py, asi que la señal que ves aqui es exactamente la que
el backtest habria tomado en esa fecha:

  - Entrada larga: el CIERRE supera el maximo de los N dias PREVIOS (shift(1)).
      S1 = 20 dias (canal de salida 10d)   |   S2 = 55 dias (canal de salida 20d)
  - Regla de skip de S1: si la ultima señal S1 de ese ticker fue ganadora, se
    salta la siguiente (se calcula simulando todo el historico, no se adivina).
  - Solo UNA posicion abierta por ticker+sistema.
  - Gestion: stop duro = entrada - 2N (N = ATR20), toma parcial 50% a 3x el
    riesgo, el resto con breakeven + canal de salida trailing.
  - Solo lado LARGO (el lado corto no esta validado, se ignora).

DIFERENCIA con turtle_breakout_scanner.py: aquel marca cualquier ruptura del
dia; este aplica ademas la regla de skip y la regla de "ya hay posicion
abierta", y calcula stop / target / riesgo con la logica real de salida.

IMPORTANTE -- timing: el backtest entra al CIERRE de la vela de ruptura. Si lo
corres con el mercado abierto, la vela de hoy esta en curso y la señal es
PROVISIONAL (se marca asi). La señal definitiva es la de despues del cierre.
Con el mercado cerrado, "hoy" es la ultima sesion completa.

CONTEXTO DE REGIMEN (informativo, no bloquea): el monkey test por regimen
(05/10/2026) mostro que el Turtle supera al azar en mercado ALCISTA (volatilidad
baja y alta) y que en NO ALCISTA con volatilidad alta NO tiene evidencia de
ventaja (peor que el azar en TRAIN/TEST). El script imprime el regimen de hoy.

TUS POSICIONES REALES (--posiciones): archivo CSV con columnas ticker, sistema (S1 o S2), fecha_entrada
(YYYY-MM-DD), precio_entrada, acciones. El script revisa cada una con la regla de salida del Turtle y te dice
si hoy toca TOMAR EL PARCIAL (50% a 3R) o SALIR; descuenta esas posiciones del cupo (maximo 30) y del
efectivo, no te propone comprar lo que ya tienes, y calcula el tamaño de las señales con tu capital real
(efectivo + valor de tus posiciones). Sin ese archivo el script asume que no tienes nada abierto: las
secciones "posiciones abiertas en la simulacion" y "rupturas que no toma" hablan de una cartera SIMULADA, no
de la tuya; con cartera vacia lo que importa es solo "ENTRADAS VALIDAS".

PRIORIDAD CUANDO HAY MAS SEÑALES QUE CUPO (06/10/2026, validado en la cartera con capital):
las señales de hoy se ordenan por ATR% ALTO primero (= riesgo_pct mayor). No es un predictor
de que trade gane: con riesgo fijo por trade, un stop ajustado = posicion grande en dolares que
consume el efectivo; ATR% alto deja posiciones mas chicas y entran mas señales (regla
ALTA_VOL; supero a 200 ordenes aleatorios en TRAIN y TEST y sobrevivio 16 de 20 pruebas de
robustez; ver la cartilla). Sizing por señal: riesgo fijo % del capital / (entrada - stop),
tope 25% del capital por posicion, igual que la simulacion.

VALIDACION HACIA ADELANTE: con --log guarda cada señal valida (despues del cierre) en un CSV con su
prioridad, ATR% y regimen; con --actualizar-log completa el resultado (stop, parcial, salida,
R combinado) de las señales ya cerradas con la logica real de salida. En 6-12 meses ese CSV
permite comparar ALTA_VOL contra orden aleatorio con datos que no existian al elegir la regla.

Uso:
    python turtle_entradas_hoy.py --watchlist
    python turtle_entradas_hoy.py --tickers NVDA,CEG,VST
    python turtle_entradas_hoy.py --watchlist --csv turtle_hoy.csv
    python turtle_entradas_hoy.py --watchlist --simulacion        (agrega las secciones de la cartera simulada)
    python turtle_entradas_hoy.py --watchlist --capital 36000 --riesgo 0.5 --efectivo 20000
    python turtle_entradas_hoy.py --watchlist --log turtle_forward_log.csv      (correr despues del cierre)
    python turtle_entradas_hoy.py --actualizar-log turtle_forward_log.csv
    python turtle_entradas_hoy.py --watchlist --posiciones mis_posiciones_turtle.csv --efectivo 15000 --log turtle_forward_log.csv
    python turtle_entradas_hoy.py --tickers NVDA --hasta 2026-09-15   (prueba "como si fuera" esa fecha)

Requiere: yfinance, pandas, numpy (+ backtest_turtle_hibrido.py y turtle_gestion_salida.py en la carpeta)
"""

import argparse
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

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
    from backtest_turtle_hibrido import backtest_ticker_sistema, _encontrar_señales, SISTEMAS_ENTRADA
    from turtle_gestion_salida import simular_gestion, CANALES_SALIDA
except Exception as e:
    print(f"ERROR: faltan backtest_turtle_hibrido.py / turtle_gestion_salida.py en la carpeta ({e}).")
    sys.exit(1)

ET = ZoneInfo("America/New_York")
ZONA_CERCA_PCT = 2.0   # % de distancia al nivel para listar "cerca de romper"

NOTAS_REGIMEN = {
    "ALCISTA | VOL BAJA": "El Turtle supero al azar en TRAIN y TEST (acciones y ETFs). Contexto favorable.",
    "ALCISTA | VOL ALTA": "Supero al azar en acciones (TRAIN y TEST); en ETFs fue mas debil en TRAIN. Contexto favorable.",
    "NO ALCISTA | VOL BAJA": "Muy pocos dias en la historia: no se pudo evaluar. Sin evidencia.",
    "NO ALCISTA | VOL ALTA": "SIN evidencia de ventaja (peor que el azar en TRAIN y TEST). Tratar las señales con cautela.",
}


def mercado_abierto_ahora():
    ahora = datetime.now(ET)
    if ahora.weekday() >= 5:
        return False
    minutos = ahora.hour * 60 + ahora.minute
    return 9 * 60 + 30 <= minutos < 16 * 60


def regimen_hoy():
    """Regimen de la ultima sesion (mismas reglas de regimen_mercado.py)."""
    try:
        from regimen_mercado import clasificar
        df = clasificar(años=3)
        ult = df.iloc[-1]
        return {
            "fecha": df.index[-1].date(),
            "regimen4": ult["regimen4"],
            "tendencia": ult["tendencia"],
            "spread_ema": float(ult["spread_ema"]) * 100,
            "vix": float(ult["vix"]),
            "vix_mediana": float(ult["vix_mediana_previa"]),
        }
    except Exception as e:
        return {"error": str(e)}


def analizar_ticker(ticker, periodo="5y", hasta=None):
    try:
        hist = yf.Ticker(ticker).history(period=periodo, auto_adjust=True)
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}
    if hist is None or len(hist) < 100:
        return {"ticker": ticker, "error": "historial insuficiente"}
    hist = hist[hist["Close"].notna()]
    if hasta is not None:
        corte = pd.Timestamp(hasta)
        if hist.index.tz is not None:
            corte = corte.tz_localize(hist.index.tz)
        hist = hist[hist.index <= corte]
        if len(hist) < 100:
            return {"ticker": ticker, "error": "historial insuficiente hasta esa fecha"}

    close, high, low = hist["Close"], hist["High"], hist["Low"]
    ultima = hist.index[-1]
    ultima_fecha = ultima.date()
    precio = float(close.iloc[-1])

    vol_ratio = None
    if "Volume" in hist.columns and len(hist) > 21:
        v = hist["Volume"]
        avg20 = v.iloc[-21:-1].mean()   # 20 sesiones previas, sin la de hoy
        if avg20 and avg20 > 0:
            vol_ratio = round(float(v.iloc[-1] / avg20), 2)

    entradas, no_tomadas, abiertas, cerca, omitidas_skip = [], [], [], [], []

    for sistema, dias in SISTEMAS_ENTRADA.items():
        canal_alto = high.rolling(dias).max().shift(1)
        nivel = canal_alto.iloc[-1]
        if pd.isna(nivel):
            continue

        trades = backtest_ticker_sistema(ticker, hist, sistema)
        trade_hoy = next((t for t in trades if t["fecha_entrada"] == ultima_fecha), None)
        rompe_hoy = bool(precio > nivel)
        abierta_previa = next((t for t in reversed(trades)
                               if t["abierta_al_final"] and t["fecha_entrada"] < ultima_fecha), None)

        if trade_hoy is not None:
            r = simular_gestion(hist, ultima, float(close.iloc[-1]), sistema=sistema)
            if "error" not in r:
                entradas.append({
                    "ticker": ticker, "sistema": sistema, "fecha": ultima_fecha,
                    "precio": round(precio, 2), "nivel_roto": round(float(nivel), 2),
                    "N_atr20": r["n_atr20_en_entrada"],
                    "stop_2N": r["stop_inicial_2N"], "riesgo_inicial": r["riesgo_inicial"],
                    "riesgo_pct": round(r["riesgo_inicial"] / precio * 100, 2),
                    "target_parcial_3R": r["target_parcial_3R"],
                    "canal_salida_dias": CANALES_SALIDA[sistema],
                    "vol_ratio_20d": vol_ratio,
                })
        elif rompe_hoy:
            motivo = ("ya hay una posicion abierta de este sistema (desde "
                      f"{abierta_previa['fecha_entrada']})") if abierta_previa else \
                     "regla de skip de S1: la ultima señal S1 fue ganadora"
            no_tomadas.append({"ticker": ticker, "sistema": sistema, "precio": round(precio, 2),
                               "nivel_roto": round(float(nivel), 2), "motivo": motivo})
            if abierta_previa is None:   # omitida por la regla de skip: se registra para evaluarla hacia adelante
                r = simular_gestion(hist, ultima, float(close.iloc[-1]), sistema=sistema)
                if "error" not in r:
                    omitidas_skip.append({
                        "ticker": ticker, "sistema": sistema, "fecha": ultima_fecha,
                        "precio": round(precio, 2), "nivel_roto": round(float(nivel), 2),
                        "N_atr20": r["n_atr20_en_entrada"], "stop_2N": r["stop_inicial_2N"],
                        "riesgo_inicial": r["riesgo_inicial"],
                        "riesgo_pct": round(r["riesgo_inicial"] / precio * 100, 2),
                        "target_parcial_3R": r["target_parcial_3R"], "canal_salida_dias": CANALES_SALIDA[sistema],
                        "vol_ratio_20d": vol_ratio})

        if abierta_previa is not None:
            r = simular_gestion(hist, pd.Timestamp(abierta_previa["fecha_entrada"]),
                                abierta_previa["precio_entrada"], sistema=sistema)
            if "error" not in r and r["fecha_salida"] is None:
                abiertas.append({
                    "ticker": ticker, "sistema": sistema,
                    "entrada": abierta_previa["fecha_entrada"], "precio_entrada": abierta_previa["precio_entrada"],
                    "precio_actual": round(precio, 2),
                    "pl_pct": round((precio / abierta_previa["precio_entrada"] - 1) * 100, 1),
                    "stop_vivo": r["stop_vivo_actual"],
                    "estado": "parcial tomado, runner abierto" if r["parcial_tomado"] else "sin parcial todavia",
                })

        # ¿la PROXIMA señal S1 seria saltada por la regla de skip? (la ultima operacion
        # simulada cerro ganadora y desde su salida no hubo otra ruptura que la consumiera)
        skip_pendiente = False
        if sistema == "S1" and trades and not trades[-1]["abierta_al_final"] \
                and trades[-1]["r_combinado"] is not None and trades[-1]["r_combinado"] > 0:
            f_salida = pd.Timestamp(trades[-1]["fecha_salida"])
            f_alc = [pd.Timestamp(f).tz_localize(None) for f, d in _encontrar_señales(close, high, low, dias)
                     if d == "ALCISTA"]
            skip_pendiente = not any(f > f_salida for f in f_alc)

        # "cerca de romper" solo si una ruptura mañana SI seria una entrada: se excluyen los
        # sistemas que ya tienen posicion abierta en la simulacion y se avisa del skip de S1
        if not rompe_hoy and trade_hoy is None and abierta_previa is None:
            dist = (nivel / precio - 1) * 100
            if 0 <= dist <= ZONA_CERCA_PCT:
                cerca.append({"ticker": ticker, "sistema": sistema, "precio": round(precio, 2),
                              "nivel_ruptura": round(float(nivel), 2), "distancia_pct": round(dist, 2),
                              "nota": "se saltaria por skip S1 (ultima S1 ganadora)" if skip_pendiente else "entrada valida si cierra arriba"})

    return {"ticker": ticker, "ultima_fecha": ultima_fecha, "entradas": entradas,
            "no_tomadas": no_tomadas, "abiertas": abiertas, "cerca": cerca, "omitidas_skip": omitidas_skip}


def priorizar(entradas, capital, riesgo_pct, efectivo, max_pct=25.0):
    """Ordena las entradas por ATR% alto (riesgo_pct mayor) y calcula el tamaño de cada una."""
    df = pd.DataFrame(entradas).sort_values(["riesgo_pct", "ticker"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "prioridad", np.arange(1, len(df) + 1))
    if capital:
        acc = (riesgo_pct / 100.0 * capital) / df["riesgo_inicial"]
        acc = np.minimum(acc, max_pct / 100.0 * capital / df["precio"])
        df["acciones"] = acc.round(2)
        df["nominal"] = (acc * df["precio"]).round(0)
        df["%capital"] = (df["nominal"] / capital * 100).round(1)
        efect = efectivo if efectivo is not None else capital
        dup = df.duplicated("ticker", keep="first")   # S1 y S2 del mismo ticker el mismo dia: la cartera toma solo uno
        df["acum_nominal"] = df["nominal"].where(~dup, 0).cumsum()
        df["cabe_en_efectivo"] = np.where(dup, "dup (mismo ticker)", np.where(df["acum_nominal"] <= efect, "si", "no"))
    return df


def revisar_posiciones(path, hasta=None):
    """Revisa tus posiciones reales con la regla de gestion del Turtle (parcial 3R + canal de salida)."""
    p = Path(path)
    if not p.exists():
        print(f"No existe {path}")
        return pd.DataFrame()
    pos = pd.read_csv(p)
    faltan = {"ticker", "sistema", "fecha_entrada", "precio_entrada", "acciones"} - set(pos.columns)
    if faltan:
        print(f"El archivo de posiciones necesita las columnas {sorted(faltan)}")
        return pd.DataFrame()
    filas = []
    for _, r in pos.iterrows():
        try:
            hist = yf.Ticker(r["ticker"]).history(period="2y", auto_adjust=True)
            if hasta is not None:
                hist = hist[hist.index.tz_localize(None) <= pd.Timestamp(hasta)]
            res = simular_gestion(hist, pd.Timestamp(r["fecha_entrada"]), float(r["precio_entrada"]), sistema=str(r["sistema"]))
        except Exception as e:
            filas.append({"ticker": r["ticker"], "sistema": r["sistema"], "accion_hoy": f"ERROR: {e}"})
            continue
        if "error" in res:
            filas.append({"ticker": r["ticker"], "sistema": r["sistema"], "accion_hoy": f"ERROR: {res['error']}"})
            continue
        ultima = hist.index[-1].date()
        precio = float(hist["Close"].iloc[-1])
        acc_hoy = "mantener"
        if res["fecha_salida"] is not None:
            acc_hoy = "SALIR HOY (la regla se dispara al cierre de hoy)" if res["fecha_salida"] == ultima else \
                      f"SALIR: la regla se disparo el {res['fecha_salida']} (si sigues dentro, revisa)"
        elif res["parcial_tomado"] and res["fecha_parcial"] == ultima:
            acc_hoy = "TOMAR PARCIAL HOY: vender 50% (toco 3R); stop del resto a breakeven"
        elif res["parcial_tomado"]:
            acc_hoy = f"parcial ya tocado el {res['fecha_parcial']}: verifica que lo tomaste; runner con stop {res['stop_vivo_actual']}"
        filas.append({"ticker": r["ticker"], "sistema": r["sistema"], "entrada": r["fecha_entrada"],
                      "precio_entrada": r["precio_entrada"], "acciones": r["acciones"],
                      "precio_actual": round(precio, 2), "pl_pct": round((precio / float(r["precio_entrada"]) - 1) * 100, 1),
                      "valor": round(precio * float(r["acciones"]), 0), "stop_inicial": res["stop_inicial_2N"],
                      "stop_vivo": res["stop_vivo_actual"], "target_parcial_3R": res["target_parcial_3R"],
                      "accion_hoy": acc_hoy})
    return pd.DataFrame(filas)


def actualizar_log(path):
    """Completa el resultado de las señales del log con la logica real de salida del Turtle."""
    p = Path(path)
    if not p.exists():
        print(f"No existe {path}")
        return
    log = pd.read_csv(p)
    for c in ("estado", "parcial_tomado", "fecha_salida", "precio_salida", "r_combinado", "r_abierta_mtm"):
        if c not in log.columns:
            log[c] = None
        log[c] = log[c].astype(object)   # evita errores de dtype al asignar texto/bool en columnas vacias
    n = 0
    for i, r in log.iterrows():
        if str(r.get("estado")) == "CERRADA":
            continue
        try:
            hist = yf.Ticker(r["ticker"]).history(period="2y", auto_adjust=True)
            res = simular_gestion(hist, pd.Timestamp(r["fecha_senal"]), float(r["precio"]), sistema=r["sistema"])
        except Exception as e:
            print(f"  {r['ticker']} {r['fecha_senal']}: {e}")
            continue
        if "error" in res:
            continue
        riesgo = float(r["riesgo_inicial"])
        log.at[i, "parcial_tomado"] = bool(res["parcial_tomado"])
        if res["fecha_salida"]:
            rem = (float(res["precio_salida"]) - float(r["precio"])) / riesgo
            log.at[i, "estado"] = "CERRADA"
            log.at[i, "fecha_salida"] = str(res["fecha_salida"])
            log.at[i, "precio_salida"] = res["precio_salida"]
            log.at[i, "r_combinado"] = round(0.5 * 3 + 0.5 * rem if res["parcial_tomado"] else rem, 2)
        else:
            log.at[i, "estado"] = "ABIERTA"
            log.at[i, "r_abierta_mtm"] = round((res["precio_actual"] - float(r["precio"])) / riesgo, 2)
        n += 1
    log.to_csv(p, index=False)
    cerr = log[log["estado"] == "CERRADA"]
    print(f"Log actualizado: {len(log)} señales, {len(cerr)} cerradas, {int((log['estado'] == 'ABIERTA').sum())} abiertas "
          f"({n} revisadas ahora).")
    if len(cerr):
        print(f"R combinado de las cerradas: media {cerr['r_combinado'].astype(float).mean():.2f}, "
              f"mediana {cerr['r_combinado'].astype(float).median():.2f}, ganadoras {(cerr['r_combinado'].astype(float) > 0).mean() * 100:.0f}%")


def guardar_en_log(path, df, regimen, ultima_fecha, forzar=False, provisional=False, omitidas=None):
    if provisional and not forzar:
        print("  (log NO guardado: la vela de hoy sigue en curso; corre despues del cierre o usa --forzar-log)")
        return
    p = Path(path)
    nuevo = df.copy()
    nuevo = nuevo.rename(columns={"fecha": "fecha_senal"})
    nuevo["fecha_senal"] = nuevo["fecha_senal"].astype(str)
    nuevo["tipo_señal"] = "TOMADA"
    nuevo["n_señales_dia"] = len(nuevo)
    if omitidas is not None and len(omitidas):
        om = pd.DataFrame(omitidas).rename(columns={"fecha": "fecha_senal"})
        om["fecha_senal"] = om["fecha_senal"].astype(str)
        om["tipo_señal"] = "OMITIDA_SKIP"
        om["n_señales_dia"] = len(nuevo)
        nuevo = pd.concat([nuevo, om], ignore_index=True)
    nuevo["regimen4"] = regimen
    nuevo["registrado"] = datetime.now(ET).strftime("%Y-%m-%d %H:%M ET")
    if p.exists():
        viejo = pd.read_csv(p)
        if "tipo_señal" not in viejo.columns:
            viejo["tipo_señal"] = "TOMADA"
        ya = set(zip(viejo["fecha_senal"].astype(str), viejo["ticker"], viejo["sistema"]))
        nuevo = nuevo[[(f, t, s_) not in ya for f, t, s_ in zip(nuevo["fecha_senal"], nuevo["ticker"], nuevo["sistema"])]]
        out = pd.concat([viejo, nuevo], ignore_index=True)
    else:
        out = nuevo
    out.to_csv(p, index=False)
    print(f"  Log: +{len(nuevo)} señales nuevas en {path} (total {len(out)}).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", type=str, default=None)
    ap.add_argument("--watchlist", action="store_true")
    ap.add_argument("--capital", type=float, default=None, help="capital total para calcular el tamaño de cada señal")
    ap.add_argument("--riesgo", type=float, default=0.5, help="%% de riesgo por operacion (default 0.5)")
    ap.add_argument("--efectivo", type=float, default=None, help="efectivo libre hoy (default = capital)")
    ap.add_argument("--posiciones", type=str, default=None,
                    help="CSV con tus posiciones reales: ticker,sistema,fecha_entrada,precio_entrada,acciones")
    ap.add_argument("--simulacion", action="store_true",
                    help="muestra tambien las secciones de la cartera SIMULADA (rupturas que no toma y posiciones simuladas abiertas)")
    ap.add_argument("--max-pos", type=int, default=30, help="maximo de posiciones simultaneas (default 30)")
    ap.add_argument("--log", type=str, default=None, help="CSV donde registrar las señales validas (validacion hacia adelante)")
    ap.add_argument("--forzar-log", action="store_true", help="registrar aunque la vela de hoy siga en curso")
    ap.add_argument("--actualizar-log", type=str, default=None, help="completa el resultado de las señales de ese log y termina")
    ap.add_argument("--periodo", type=str, default="5y", help="historia para simular la regla de skip (default 5y)")
    ap.add_argument("--hasta", type=str, default=None, help="YYYY-MM-DD: corre como si fuera esa fecha (para probar)")
    ap.add_argument("--csv", type=str, default=None, help="guarda las entradas en CSV")
    args = ap.parse_args()

    if args.actualizar_log:
        actualizar_log(args.actualizar_log)
        return

    if args.watchlist:
        tickers = WATCHLIST_TICKERS
    elif args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    else:
        print("Especifica --tickers A,B,C o --watchlist")
        return

    abierto = mercado_abierto_ahora() and args.hasta is None
    print(f"Turtle entradas de hoy: {len(tickers)} tickers (historia {args.periodo} para la regla de skip)...\n")

    reg = regimen_hoy() if args.hasta is None else {"error": "no disponible con --hasta"}
    if "error" in reg:
        print(f"Regimen de mercado: no disponible ({reg['error']})\n")
    else:
        print(f"Regimen de mercado ({reg['fecha']}): {reg['regimen4']}  "
              f"[SPY EMA50/EMA200: {reg['spread_ema']:+.2f}% ({reg['tendencia']}) | "
              f"VIX {reg['vix']:.1f} vs mediana previa {reg['vix_mediana']:.1f}]")
        print(f"  -> {NOTAS_REGIMEN.get(reg['regimen4'], '')}\n")

    resultados, errores = [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(analizar_ticker, t, args.periodo, args.hasta): t for t in tickers}
        for fut in as_completed(futs):
            r = fut.result()
            (errores if "error" in r else resultados).append(r)

    if not resultados:
        print("Sin resultados.")
        for e in errores:
            print(f"  {e['ticker']}: {e['error']}")
        return

    ultima_fecha = max(r["ultima_fecha"] for r in resultados)
    prov = " -- PROVISIONAL: la vela de hoy sigue en curso, confirma al cierre" if abierto else ""
    print(f"Ultima sesion en los datos: {ultima_fecha}{prov}\n")

    entradas = [e for r in resultados for e in r["entradas"]]
    no_tomadas = [e for r in resultados for e in r["no_tomadas"]]
    abiertas = [e for r in resultados for e in r["abiertas"]]
    cerca = [e for r in resultados for e in r["cerca"]]
    omitidas_skip = [e for r in resultados for e in r.get("omitidas_skip", [])]

    print("=" * 100)
    print(f"ENTRADAS VALIDAS (lo que el backtest habria tomado): {len(entradas)}")
    print("=" * 100)
    mis = pd.DataFrame()
    capital_op, efectivo_op, cupos_libres, tengo = args.capital, args.efectivo, args.max_pos, set()
    if args.posiciones:
        mis = revisar_posiciones(args.posiciones, args.hasta)
        print("=" * 100)
        print(f"TUS POSICIONES REALES ({len(mis)}) -- revisadas con la regla de gestion del Turtle")
        print("=" * 100)
        if len(mis):
            print(mis.to_string(index=False))
            valor = float(mis["valor"].fillna(0).sum())
            tengo = set(mis["ticker"])
            cupos_libres = max(args.max_pos - len(mis), 0)
            if efectivo_op is None:
                efectivo_op = max((args.capital or 0) - valor, 0)
            capital_op = efectivo_op + valor
            print(f"\n  Valor en posiciones {valor:,.0f} + efectivo {efectivo_op:,.0f} = capital {capital_op:,.0f} | "
                  f"cupos libres {cupos_libres} de {args.max_pos}\n")
        else:
            print("  (archivo vacio o con errores)\n")

    if entradas:
        df = priorizar(entradas, capital_op, args.riesgo, efectivo_op)
        if args.posiciones:
            ya = df["ticker"].isin(tengo)
            nuevos = (~ya) & (~df.duplicated("ticker", keep="first"))
            orden_cupo = nuevos.cumsum()
            df["tomar"] = np.where(ya, "ya la tienes", np.where(df.duplicated("ticker", keep="first"), "dup (mismo ticker)",
                           np.where(orden_cupo > cupos_libres, "sin cupo",
                           np.where(df.get("cabe_en_efectivo", "si") == "si", "SI", "sin efectivo"))))
        print(df.drop(columns=["riesgo_inicial"]).to_string(index=False))
        print("\n  prioridad = orden por ATR% alto primero (riesgo_pct mayor), la regla ALTA_VOL validada: "
              "solo importa si hay mas señales que cupo o efectivo; no predice que trade gana.")
        print("  stop_2N = entrada - 2N | riesgo_pct = riesgo inicial como % del precio | "
              "target_parcial_3R = toma el 50% ahi y sube el resto a breakeven.")
        print("  vol_ratio_20d es solo contexto (el backtest NO uso volumen).")
        if capital_op:
            print(f"  Tamaño con capital {capital_op:,.0f} y riesgo {args.riesgo}% (tope 25% del capital por posicion); "
                  "cabe_en_efectivo suma en orden de prioridad contra el efectivo libre."
                  + (" La columna 'tomar' descuenta tus posiciones, el cupo y el efectivo." if args.posiciones else
                     " Sin --posiciones NO descuenta tus posiciones reales ni el maximo de 30 (asume cartera vacia)."))
        if args.csv:
            df.to_csv(args.csv, index=False)
            print(f"  Guardado en {args.csv}")
        if args.log:
            guardar_en_log(args.log, df, (reg or {}).get("regimen4", ""), ultima_fecha, args.forzar_log, abierto,
                           omitidas=omitidas_skip)
    else:
        print("  Ninguna entrada valida hoy.")

    if no_tomadas and args.simulacion:
        print("\nRUPTURAS QUE EL SISTEMA NO TOMA (hay ruptura, pero la regla las descarta):")
        print(pd.DataFrame(no_tomadas).sort_values("ticker").to_string(index=False))

    if abiertas and args.simulacion:
        print("\nPOSICIONES TURTLE ABIERTAS EN LA SIMULACION (no son tus posiciones reales; "
              "muestran donde estaria el stop si hubieras seguido las señales):")
        print(pd.DataFrame(abiertas).sort_values(["ticker", "sistema"]).to_string(index=False))

    if cerca:
        print(f"\nCERCA DE ROMPER (a menos de {ZONA_CERCA_PCT}% del nivel; el nivel es el precio de disparo; "
              f"solo sistemas SIN posicion abierta en la simulacion):")
        print(pd.DataFrame(cerca).sort_values("distancia_pct").to_string(index=False))

    for e in sorted(errores, key=lambda x: x["ticker"]):
        print(f"  {e['ticker']}: {e['error']}")

    print("\nRecordatorio: screener de reglas validadas, no una orden. Cruzar con el contexto de "
          "noticias del dia y con position_sizing_advisor.py antes de operar.")


if __name__ == "__main__":
    main()
