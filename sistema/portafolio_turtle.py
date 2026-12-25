#!/usr/bin/env python3
"""
Portafolio Turtle con dinero -- Wall Street Radar
==================================================

Convierte los trades YA validados del Turtle (R multiples) en una cuenta con
capital real: cuanto habrias ganado/perdido, con que drawdown y cuantas
señales no habrias podido tomar por falta de cupo o de efectivo.

ENTRADA: etiquetado_turtle.csv (los 8,554 trades de la watchlist a 10 años con
su regimen de mercado). No se re-calculan señales ni salidas: cada trade usa
SU entrada, SU toma parcial (50% a 3R), y SU salida del backtest. Lo unico
nuevo es el DINERO: tamaño de posicion, limites de cartera, costos y la curva
de capital dia a dia (valorando las posiciones abiertas al cierre diario).

REGLAS DE CARTERA (decididas con Marco el 06/10/2026):
  - Capital inicial: 36,000 USD (--capital).
  - Riesgo por operacion: X% del capital ACTUAL (compuesto) -> acciones =
    (X% x equity) / (entrada - stop), con stop = entrada - 2N (el riesgo_inicial
    del trade). Se prueban 0.5%, 1% y 2%.
  - Maximo 10 posiciones y nunca mas del 100% invertido (sin apalancamiento).
    Si el efectivo no alcanza para el tamaño completo, se compra lo que alcance;
    si alcanza menos de la mitad del tamaño objetivo, la señal se SALTA.
  - Una sola posicion por ticker a la vez (si hay S1 y S2 abiertos a la vez en
    el backtest, aqui entra la primera y se salta la otra).
  - Si el mismo dia hay mas señales que cupo, entran primero las de MENOR riesgo
    % (stop mas ajustado = posicion mas barata por unidad de riesgo).
  - Entrada al CIERRE del dia de la ruptura (igual que el backtest).
  - Costos: --costo = % ida y vuelta sobre el nominal (default 0.10%), mitad al
    comprar y mitad al vender. Se corre tambien sin costos para comparar.
  - Se permiten acciones fraccionarias (eToro las permite).
  - Variante con FILTRO DE REGIMEN: solo abre posiciones nuevas cuando el regimen
    del dia de la señal es ALCISTA (VOL BAJA o ALTA). Las posiciones ya abiertas
    siguen su curso.

LIMITACIONES (leer antes de interpretar):
  - SESGO DE SUPERVIVENCIA: la watchlist son acciones que HOY son fuertes. Los
    resultados absolutos estan inflados; sirven para comparar variantes entre si
    (riesgo, filtro, costos), no como promesa de rentabilidad.
  - Los costos reales de eToro (spread, comisiones por derivados/CFD segun
    instrumento) pueden diferir del 0.10% supuesto.
  - La salida del backtest usa el cierre del dia; en la vida real el stop puede
    ejecutarse con gap (peor precio). No esta modelado.
  - Para valorar la cartera dia a dia se usan los precios de Yahoo, reescalados
    para que coincidan con el precio de entrada del backtest (evita desfases por
    ajustes de dividendos).

SALIDAS:
  - Tabla resumen por variante (retorno, CAGR, max drawdown, Sharpe, Calmar,
    trades tomados/saltados, % del tiempo invertido) + comparacion con SPY.
  - portafolio_turtle_resumen.csv, portafolio_turtle_equity.csv (curva diaria
    de cada variante) y portafolio_turtle_trades_base.csv (trades de la variante base).

Uso:
    python portafolio_turtle.py
    python portafolio_turtle.py --capital 36000 --riesgo 0.5,1,2 --max-pos 10 --costo 0.10
    python portafolio_turtle.py --tickers NVDA,MSFT,AMD --max-pos 2       (prueba rapida)
    python portafolio_turtle.py --refrescar                                (vuelve a bajar precios)

Requiere: yfinance, pandas, numpy
"""

import argparse
import pickle
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

CARPETA = Path(__file__).resolve().parent
CACHE = CARPETA / "portafolio_turtle_precios.pkl"
TARGET_R = 3.0      # la toma parcial del backtest es a 3R
PCT_PARCIAL = 0.5   # se vende el 50% en la toma parcial


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def cargar_trades(path, tickers=None):
    d = pd.read_csv(path)
    d = d[d["direccion"] == "ALCISTA"].copy()
    if tickers:
        d = d[d["ticker"].isin(tickers)]
    for c in ("fecha_entrada", "fecha_parcial", "fecha_salida"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d = d.dropna(subset=["fecha_entrada", "precio_entrada", "riesgo_inicial"])
    d = d[d["riesgo_inicial"] > 0].reset_index(drop=True)
    d["precio_parcial"] = d["precio_entrada"] + TARGET_R * d["riesgo_inicial"]
    d["riesgo_pct_precio"] = d["riesgo_inicial"] / d["precio_entrada"]
    return d


def _bajar(ticker, inicio):
    h = yf.Ticker(ticker).history(start=inicio, auto_adjust=True)
    s = h["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return ticker, s


def cargar_precios(tickers, inicio, refrescar=False):
    tickers = sorted(set(tickers) | {"SPY"})
    cache = {}
    if CACHE.exists() and not refrescar:
        try:
            cache = pickle.load(open(CACHE, "rb"))
        except Exception:
            cache = {}
    faltan = [t for t in tickers if t not in cache]
    if faltan:
        print(f"Descargando precios diarios de {len(faltan)} tickers...")
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_bajar, t, inicio) for t in faltan]
            for f in as_completed(futs):
                try:
                    t, s = f.result()
                    if len(s):
                        cache[t] = s
                except Exception as e:
                    print(f"  error: {e}")
        try:
            pickle.dump(cache, open(CACHE, "wb"))
        except Exception:
            pass
    return {t: cache[t] for t in tickers if t in cache}


# ----------------------------------------------------------------------------
# Simulacion
# ----------------------------------------------------------------------------
def simular(trades, P, calendario, capital, riesgo_pct, max_pos, costo_rt_pct,
            solo_alcista=False, min_fill=0.5, max_pct=25.0, prioridad=None, escala_trade=None, dd_derisk=None):
    c_side = costo_rt_pct / 2.0 / 100.0
    col = {t: i for i, t in enumerate(P.columns)}
    Pv = P.values
    fecha_idx = {d: i for i, d in enumerate(calendario)}

    entradas, parciales, salidas = {}, {}, {}
    for i, r in trades.iterrows():
        entradas.setdefault(r["fecha_entrada"], []).append(i)
        if pd.notna(r["fecha_parcial"]):
            parciales.setdefault(r["fecha_parcial"], []).append(i)
        if pd.notna(r["fecha_salida"]):
            salidas.setdefault(r["fecha_salida"], []).append(i)

    cash = float(capital)
    peak = float(capital)
    derisk_on = False
    pos = {}          # idx_trade -> dict
    held = {}         # ticker -> idx_trade
    curva, npos_l, inv_l = [], [], []
    cerrados = []
    skip_pos = skip_cash = skip_regimen = skip_ticker = 0

    def valor_posiciones(di):
        v = 0.0
        for p in pos.values():
            px = Pv[di, col[p["ticker"]]]
            if np.isnan(px):
                px = p["ultimo_px"]
            p["ultimo_px"] = px
            v += p["acciones"] * px * p["factor"]
        return v

    def procesar_salidas(d):
        nonlocal cash
        for i in parciales.get(d, []):
            p = pos.get(i)
            if p is None or p["parcial_hecho"]:
                continue
            vend = p["acciones"] * PCT_PARCIAL
            cobro = vend * trades.at[i, "precio_parcial"] * (1 - c_side)
            cash += cobro
            p["cobrado"] += cobro
            p["acciones"] -= vend
            p["parcial_hecho"] = True
        for i in salidas.get(d, []):
            p = pos.get(i)
            if p is None:
                continue
            cobro = p["acciones"] * trades.at[i, "precio_salida"] * (1 - c_side)
            cash += cobro
            p["cobrado"] += cobro
            cerrados.append({"ticker": p["ticker"], "sistema": trades.at[i, "sistema"],
                             "fecha_entrada": trades.at[i, "fecha_entrada"].date(), "fecha_salida": d.date(),
                             "acciones_iniciales": round(p["acciones0"], 3), "costo_total": round(p["gastado"], 2),
                             "cobrado_total": round(p["cobrado"], 2),
                             "pnl": round(p["cobrado"] - p["gastado"], 2),
                             "pnl_pct": round((p["cobrado"] / p["gastado"] - 1) * 100, 2),
                             "r_backtest": trades.at[i, "r_combinado"]})
            del held[p["ticker"]]
            del pos[i]

    for d in calendario:
        di = fecha_idx[d]

        # 1) parciales y salidas del dia (al precio del backtest)
        procesar_salidas(d)

        # 2) equity al cierre (antes de las entradas del dia) para dimensionar
        equity = cash + valor_posiciones(di)
        peak = max(peak, equity)
        mult_dd = 1.0
        if dd_derisk is not None:   # (umbral %, factor): reduce el riesgo mientras la caida desde el maximo supera el umbral
            dd_now = (equity / peak - 1) * 100
            if dd_now <= -dd_derisk[0]:
                derisk_on = True
            elif dd_now > -dd_derisk[0] / 2:
                derisk_on = False
            mult_dd = dd_derisk[1] if derisk_on else 1.0

        # 3) entradas del dia, de menor a mayor riesgo %
        cand = entradas.get(d, [])
        if prioridad is not None:   # mayor valor = entra primero
            cand = sorted(cand, key=lambda i: -prioridad.get(i, -1e18))
        else:
            cand = sorted(cand, key=lambda i: trades.at[i, "riesgo_pct_precio"])
        for i in cand:
            r = trades.loc[i]
            if solo_alcista and not str(r.get("regimen4", "")).startswith("ALCISTA"):
                skip_regimen += 1
                continue
            if r["ticker"] in held:
                skip_ticker += 1
                continue
            if len(pos) >= max_pos:
                skip_pos += 1
                continue
            precio = r["precio_entrada"]
            mult = (escala_trade.get(i, 1.0) if escala_trade is not None else 1.0) * mult_dd
            objetivo = (riesgo_pct * mult / 100.0) * equity / r["riesgo_inicial"]
            objetivo = min(objetivo, max_pct / 100.0 * equity / precio)  # tope de concentracion por posicion
            max_cash = cash / (precio * (1 + c_side))
            acciones = min(objetivo, max_cash)
            if acciones < min_fill * objetivo or acciones <= 0:
                skip_cash += 1
                continue
            gasto = acciones * precio * (1 + c_side)
            cash -= gasto
            px_hoy = Pv[di, col[r["ticker"]]]
            factor = precio / px_hoy if (px_hoy and not np.isnan(px_hoy)) else 1.0
            pos[i] = {"ticker": r["ticker"], "acciones": acciones, "acciones0": acciones,
                      "gastado": gasto, "cobrado": 0.0, "parcial_hecho": False,
                      "factor": factor, "ultimo_px": px_hoy if not np.isnan(px_hoy) else precio}
            held[r["ticker"]] = i

        # trades que entran y salen el mismo dia (la salida ya paso arriba): cerrarlos ahora
        procesar_salidas(d)

        eq_fin = cash + valor_posiciones(di)
        curva.append(eq_fin)
        npos_l.append(len(pos))
        inv_l.append((eq_fin - cash) / eq_fin if eq_fin > 0 else 0.0)

    eq = pd.Series(curva, index=calendario)
    info = {"saltadas_cupo": skip_pos, "saltadas_efectivo": skip_cash,
            "saltadas_regimen": skip_regimen, "saltadas_mismo_ticker": skip_ticker,
            "pos_prom": float(np.mean(npos_l)), "invertido_prom": float(np.mean(inv_l)) * 100}
    return eq, pd.DataFrame(cerrados), info


# ----------------------------------------------------------------------------
# Metricas
# ----------------------------------------------------------------------------
def metricas(eq, capital):
    ret = eq.pct_change().dropna()
    años = (eq.index[-1] - eq.index[0]).days / 365.25
    final = eq.iloc[-1]
    cagr = (final / capital) ** (1 / años) - 1 if final > 0 and años > 0 else np.nan
    dd = eq / eq.cummax() - 1
    maxdd = dd.min()
    sharpe = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan
    mensual = eq.resample("ME").last().pct_change().dropna()
    return {"final": final, "retorno_total_pct": (final / capital - 1) * 100,
            "cagr_pct": cagr * 100, "max_dd_pct": maxdd * 100,
            "sharpe": sharpe, "calmar": (cagr / abs(maxdd)) if maxdd < 0 else np.nan,
            "peor_mes_pct": mensual.min() * 100 if len(mensual) else np.nan}


def retornos_anuales(eq, capital):
    fin = eq.resample("YE").last()
    base = pd.concat([pd.Series([capital], index=[eq.index[0] - pd.Timedelta(days=1)]), fin])
    return (base.pct_change().dropna() * 100).round(1)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=str, default=str(CARPETA / "etiquetado_turtle.csv"))
    ap.add_argument("--capital", type=float, default=36000.0)
    ap.add_argument("--riesgo", type=str, default="0.5,1,2", help="% de riesgo por operacion, separados por coma")
    ap.add_argument("--max-pos", type=int, default=10)
    ap.add_argument("--costo", type=float, default=0.10, help="% ida y vuelta (default 0.10)")
    ap.add_argument("--max-pct", type=float, default=25.0, help="tope por posicion, %% del capital (default 25)")
    ap.add_argument("--tickers", type=str, default=None, help="restringe a estos tickers (para pruebas)")
    ap.add_argument("--refrescar", action="store_true", help="vuelve a bajar los precios en vez de usar la cache")
    args = ap.parse_args()

    if not Path(args.trades).exists():
        print(f"No encuentro {args.trades}. Corre antes etiquetar_regimen.py o pasa --trades.")
        sys.exit(1)

    filtro_t = [t.strip().upper() for t in args.tickers.split(",")] if args.tickers else None
    trades = cargar_trades(args.trades, filtro_t)
    if "regimen4" not in trades.columns:
        trades["regimen4"] = ""
    if trades.empty:
        print("Sin trades para simular.")
        return
    print(f"Trades largos a simular: {len(trades)} | {trades['ticker'].nunique()} tickers | "
          f"{trades['fecha_entrada'].min().date()} -> {trades['fecha_entrada'].max().date()}")

    inicio = (trades["fecha_entrada"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    precios = cargar_precios(trades["ticker"].unique(), inicio, args.refrescar)
    if "SPY" not in precios:
        print("No pude bajar SPY (calendario de referencia).")
        return
    spy = precios["SPY"]
    f0 = trades["fecha_entrada"].min()
    f1 = max(trades["fecha_salida"].max() if trades["fecha_salida"].notna().any() else f0, f0)
    calendario = spy.index[(spy.index >= f0) & (spy.index <= max(f1, spy.index[-1]))]
    P = pd.DataFrame({t: s for t, s in precios.items() if t in set(trades["ticker"])}).reindex(calendario).ffill()
    for t in set(trades["ticker"]) - set(P.columns):
        print(f"  aviso: sin precios de {t}; sus trades se ignoran")
    trades = trades[trades["ticker"].isin(P.columns)].reset_index(drop=True)

    riesgos = [float(x) for x in args.riesgo.split(",")]
    costos = sorted({0.0, args.costo})
    resumen, curvas, trades_base = [], {}, None

    for rp in riesgos:
        for solo in (False, True):
            for c in costos:
                eq, cerr, info = simular(trades, P, calendario, args.capital, rp, args.max_pos, c, solo_alcista=solo,
                                       max_pct=args.max_pct)
                m = metricas(eq, args.capital)
                nombre = f"riesgo{rp:g}%|{'solo ALCISTA' if solo else 'todos los regimenes'}|costo{c:g}%"
                curvas[nombre] = eq
                fila = {"variante": nombre, "riesgo_%": rp, "filtro_regimen": "ALCISTA" if solo else "ninguno",
                        "costo_%": c, "capital_final": round(m["final"], 0),
                        "retorno_%": round(m["retorno_total_pct"], 1), "CAGR_%": round(m["cagr_pct"], 1),
                        "maxDD_%": round(m["max_dd_pct"], 1), "Sharpe": round(m["sharpe"], 2),
                        "Calmar": round(m["calmar"], 2), "peor_mes_%": round(m["peor_mes_pct"], 1),
                        "trades_tomados": len(cerr),
                        "ganadores_%": round((cerr["pnl"] > 0).mean() * 100, 1) if len(cerr) else np.nan,
                        "saltados_cupo": info["saltadas_cupo"], "saltados_efectivo": info["saltadas_efectivo"],
                        "saltados_regimen": info["saltadas_regimen"],
                        "pos_promedio": round(info["pos_prom"], 1), "invertido_%": round(info["invertido_prom"], 0)}
                resumen.append(fila)
                if rp == 1.0 and not solo and c == max(costos):
                    trades_base = cerr

    res = pd.DataFrame(resumen)
    spy_c = spy.reindex(calendario).ffill()
    spy_eq = args.capital * spy_c / spy_c.iloc[0]
    m_spy = metricas(spy_eq, args.capital)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 120)
    print(f"RESULTADOS -- capital {args.capital:,.0f} | max {args.max_pos} posiciones | "
          f"{calendario[0].date()} -> {calendario[-1].date()}")
    print("=" * 120)
    cols = ["variante", "capital_final", "retorno_%", "CAGR_%", "maxDD_%", "Sharpe", "Calmar", "peor_mes_%",
            "trades_tomados", "ganadores_%", "saltados_cupo", "saltados_efectivo", "saltados_regimen",
            "pos_promedio", "invertido_%"]
    print(res[cols].to_string(index=False))
    print(f"\nReferencia SPY comprar y mantener: final {m_spy['final']:,.0f} | CAGR {m_spy['cagr_pct']:.1f}% | "
          f"maxDD {m_spy['max_dd_pct']:.1f}% | Sharpe {m_spy['sharpe']:.2f}")

    base = [n for n in curvas if n.startswith("riesgo1%|todos") and n.endswith(f"costo{max(costos):g}%")]
    if base:
        print(f"\nRetornos por año (%), variante base [{base[0]}] vs SPY:")
        a = pd.DataFrame({"base": retornos_anuales(curvas[base[0]], args.capital),
                          "SPY": retornos_anuales(spy_eq, args.capital)})
        a.index = a.index.year
        print(a.to_string())

    res.to_csv(CARPETA / "portafolio_turtle_resumen.csv", index=False)
    pd.DataFrame(curvas).assign(SPY=spy_eq).to_csv(CARPETA / "portafolio_turtle_equity.csv", index_label="fecha")
    if trades_base is not None:
        trades_base.to_csv(CARPETA / "portafolio_turtle_trades_base.csv", index=False)
    print("\nGuardado: portafolio_turtle_resumen.csv, portafolio_turtle_equity.csv, portafolio_turtle_trades_base.csv")
    print("\nRecordatorio: sesgo de supervivencia (watchlist = acciones fuertes de hoy) -> compara VARIANTES entre si; "
          "los niveles absolutos estan inflados. El drawdown real puede ser peor por gaps al stop.")


if __name__ == "__main__":
    main()
