# -*- coding: utf-8 -*-
"""
turtle_riesgo_montecarlo_test.py - RIESGO POR OPERACION BAJO UN TOPE DE DRAWDOWN (Montecarlo, estilo Vince / Scherman).

IDEA (conferencia "Money Management Avanzado", I. Scherman 2026; Vince, Leverage Space Portfolio Theory): el tamano no se elige
maximizando el crecimiento (Kelly) porque el retorno esperado se estima mal y sobreapalancarse cuesta mas que subapalancarse; se elige
la region robusta de apalancamiento que cumple las restricciones operativas, la principal el drawdown maximo tolerado.
Hoy el Turtle usa 0.5% por operacion por tradicion del backtest, sin saber que drawdown se espera en el peor 5% de las trayectorias.

QUE HACE (watchlist, cartera validada: prioridad ALTA_VOL, hasta N posiciones, costo 0.10%, entrada al cierre de la senal)
  1. Simula la cartera con una rejilla de riesgos por operacion (por defecto 0.10% a 1.5%) con el simulador existente
     (portafolio_turtle.simular, sin modificarlo) desde --desde (defecto 2010).
  2. Para cada riesgo toma los retornos DIARIOS de la curva de capital y genera trayectorias de 10 anos por bootstrap de BLOQUES
     (63 ruedas; sensibilidad 21 y 126), que conserva la dependencia local y el drawdown intra-mes.
  3. HAIRCUT del retorno medio diario (defecto 25%) para reflejar lo ya medido: entrada a la apertura siguiente (CAGR de la watchlist
     ~24% -> ~19%) y sesgo de supervivencia de la watchlist. Se reportan SIN haircut (backtest) y CON haircut (realista).
  4. Para cada DDmax pedido (defecto 15,20,25,30,35,40,50%) busca el RIESGO MAXIMO r* tal que P(max drawdown > DDmax) <= alfa (5%).
     Recomendacion fijada antes de correr: usar 0.75 x r* (margen por errores de estimacion), con r* tomado del escenario con haircut y
     del bloque de sensibilidad mas bajo (el mas conservador).
  Informativo: CAGR mediana y p5 en r* y en 0.75 r*, riesgo donde se maximiza el CAGR mediano (si r* < ese riesgo, la restriccion de
  drawdown es la que manda), y si r* es fragil (cambia mas de 50% entre bloques o entre haircut 0 y 25%).

QUE NO ES: no valida ventaja (eso ya se hizo); es una herramienta de dimensionamiento. Depende de que el pasado de la watchlist (acciones
fuertes de hoy) se parezca al futuro; por eso el haircut y el margen de 0.75. El drawdown que ve el bootstrap NO incluye gaps al stop
ni cierres de mercado: el real puede ser peor.
Uso: python turtle_riesgo_montecarlo_test.py [--desde 2010] [--max-pos 30] [--ddmax 15,20,25,30,35,40,50] [--haircut 0.25] [--alfa 0.05]
Tarda ~2-4 minutos (14 simulaciones de cartera + bootstrap).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import portafolio_turtle as pt

CARPETA = Path(__file__).resolve().parent
CLAVE = ["ticker", "sistema", "fecha_entrada"]
RIESGOS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.75, 0.90, 1.00, 1.25, 1.50]
CAPITAL = 36000.0
COSTO = 0.10
N_PATH = 4000
ANIOS_PATH = 10
DIAS = 252
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def bootstrap_dd(r, bloque, haircut, n_path, anios, rng):
    """r: retornos diarios. Devuelve (maxDD de cada trayectoria en %, CAGR de cada trayectoria en %)."""
    r = np.asarray(r, float)
    r = r - haircut * r.mean()
    T = len(r)
    H = anios * DIAS
    nb = int(np.ceil(H / bloque))
    dd = np.empty(n_path)
    cg = np.empty(n_path)
    paso = 500
    for i0 in range(0, n_path, paso):
        n = min(paso, n_path - i0)
        ini = rng.integers(0, T - bloque, size=(n, nb))
        idx = (ini[:, :, None] + np.arange(bloque)[None, None, :]).reshape(n, -1)[:, :H]
        cum = np.cumprod(1.0 + r[idx], axis=1)
        pico = np.maximum.accumulate(cum, axis=1)
        dd[i0:i0 + n] = (cum / pico - 1.0).min(axis=1) * 100.0
        cg[i0:i0 + n] = (cum[:, -1] ** (1.0 / anios) - 1.0) * 100.0
    return dd, cg


def cruce(riesgos, probs, alfa):
    """Riesgo maximo con P <= alfa (interpolacion lineal). None si ni el menor riesgo cumple; el maximo de la rejilla si siempre cumple."""
    pr = np.maximum.accumulate(np.asarray(probs, float))
    rs = np.asarray(riesgos, float)
    if pr[0] > alfa:
        return None
    if pr[-1] <= alfa:
        return float(rs[-1])
    return float(np.interp(alfa, pr, rs))


def interp(riesgos, valores, r):
    return float(np.interp(r, riesgos, valores))


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=2010)
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--ddmax", type=str, default="15,20,25,30,35,40,50")
    ap.add_argument("--haircut", type=float, default=0.25)
    ap.add_argument("--alfa", type=float, default=0.05)
    ap.add_argument("--semilla", type=int, default=3)
    a = ap.parse_args()
    ddmax = [float(x) for x in a.ddmax.split(",")]
    rng = np.random.default_rng(a.semilla)

    trades = pt.cargar_trades(CARPETA / "etiquetado_turtle.csv")
    ft = pd.read_csv(CARPETA / "turtle_features.csv", parse_dates=["fecha_entrada"])[CLAVE + ["atr_pct"]].drop_duplicates(CLAVE)
    n0 = len(trades)
    trades = trades.merge(ft, on=CLAVE, how="left")
    assert len(trades) == n0
    precios = pt.cargar_precios(trades["ticker"].unique(), (trades["fecha_entrada"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    spy = precios["SPY"]
    cal = spy.index[spy.index >= pd.Timestamp(a.desde, 1, 1)]
    t = trades[trades["fecha_entrada"] >= cal[0]].reset_index(drop=True)
    P = pd.DataFrame({k: s for k, s in precios.items() if k in set(t["ticker"])}).reindex(cal).ffill()
    prio = t["atr_pct"].fillna(-1e18).to_dict()
    p("=" * 110)
    p(f" RIESGO POR OPERACION BAJO TOPE DE DRAWDOWN (Montecarlo): watchlist, {cal[0].date()} -> {cal[-1].date()}, {len(t):,} operaciones, "
      f"hasta {a.max_pos} posiciones, capital {CAPITAL:,.0f}, costo {COSTO}%")
    p("=" * 110)

    # 1) simulaciones de cartera
    rets, hist = {}, []
    for rk in RIESGOS:
        eq, cerr, info = pt.simular(t, P, cal, CAPITAL, rk, a.max_pos, COSTO, prioridad=prio)
        m = pt.metricas(eq, CAPITAL)
        rets[rk] = eq.pct_change().dropna().values
        hist.append(dict(riesgo=rk, cagr=m["cagr_pct"], dd=m["max_dd_pct"], calmar=m["calmar"], inv=info["invertido_prom"]))
    H = pd.DataFrame(hist)
    p("\nHISTORIA REAL de la cartera (un solo camino, sin haircut):")
    p(f"{'riesgo %':>9s} {'CAGR %':>8s} {'maxDD %':>9s} {'Calmar':>7s} {'invertido %':>12s}")
    for _, r in H.iterrows():
        p(f"{r.riesgo:9.2f} {r.cagr:8.1f} {r.dd:9.1f} {r.calmar:7.2f} {r.inv:12.0f}")

    # 2) bootstrap por riesgo, bloque y haircut
    bloques = [21, 63, 126]
    haircuts = [0.0, a.haircut]
    res = {}
    for hc in haircuts:
        for bl in bloques:
            for rk in RIESGOS:
                dd, cg = bootstrap_dd(rets[rk], bl, hc, N_PATH, ANIOS_PATH, rng)
                res[(hc, bl, rk)] = (dd, cg)

    # 3) tabla de trayectorias (bloque 63, con haircut)
    hc0, bl0 = a.haircut, 63
    p(f"\nMONTECARLO ({N_PATH:,} trayectorias de {ANIOS_PATH} anos, bloques de {bl0} ruedas, haircut {hc0 * 100:.0f}% del retorno medio):")
    p(f"{'riesgo %':>9s} {'CAGR med':>9s} {'CAGR p5':>8s} {'DD p95':>8s} {'P(DD>20)':>9s} {'P(DD>30)':>9s} {'P(DD>40)':>9s} {'P(DD>50)':>9s}")
    cagr_med = []
    for rk in RIESGOS:
        dd, cg = res[(hc0, bl0, rk)]
        cagr_med.append(np.median(cg))
        p(f"{rk:9.2f} {np.median(cg):9.1f} {np.percentile(cg, 5):8.1f} {np.percentile(dd, 5):8.1f} "
          + " ".join(f"{(dd < -x).mean() * 100:9.1f}" for x in (20, 30, 40, 50)))
    r_g = RIESGOS[int(np.argmax(cagr_med))]
    p(f"  Riesgo donde se maximiza el CAGR mediano (con haircut): {r_g:.2f}%")

    # 4) decision por DDmax
    p(f"\nDECISION: riesgo maximo r* tal que P(maxDD > DDmax) <= {a.alfa * 100:.0f}%  |  recomendado = 0.75 x r* (del escenario con haircut y del bloque mas conservador)")
    p(f"{'DDmax %':>8s} | {'r* sin haircut':>15s} {'r* con haircut':>15s} | {'bloque 21':>9s} {'bloque 63':>9s} {'bloque 126':>10s} | "
      f"{'RECOMENDADO %':>13s} {'CAGR med':>9s} {'CAGR p5':>8s} | notas")
    resumen = []
    for x in ddmax:
        def rstar(hc, bl):
            probs = [(res[(hc, bl, rk)][0] < -x).mean() for rk in RIESGOS]
            return cruce(RIESGOS, probs, a.alfa)
        r_sin = rstar(0.0, 63)
        r_con = rstar(a.haircut, 63)
        r_bl = [rstar(a.haircut, bl) for bl in bloques]
        validos = [v for v in r_bl if v is not None]
        r_cons = min(validos) if len(validos) == len(r_bl) else None
        if r_cons is None:
            p(f"{x:8.0f} | {'s/d' if r_sin is None else f'{r_sin:15.2f}':>15s} {'s/d':>15s} | " + " ".join(f"{'s/d':>9s}" for _ in bloques)
              + " | no alcanza ni con el riesgo minimo de la rejilla")
            resumen.append((x, None))
            continue
        rec = 0.75 * r_cons
        cm = interp(RIESGOS, cagr_med, rec)
        p5 = interp(RIESGOS, [np.percentile(res[(a.haircut, 63, rk)][1], 5) for rk in RIESGOS], rec)
        notas = []
        if r_con is not None and r_sin is not None and abs(r_sin - r_con) / max(r_con, 1e-9) > 0.5:
            notas.append("fragil al haircut")
        if max(validos) / max(min(validos), 1e-9) > 1.5:
            notas.append("fragil al bloque")
        if r_cons >= RIESGOS[-1]:
            notas.append("tope de la rejilla")
        if r_cons >= r_g:
            notas.append("manda el crecimiento, no el DD")
        fmt = lambda v: "s/d" if v is None else f"{v:.2f}"
        p(f"{x:8.0f} | {fmt(r_sin):>15s} {fmt(r_con):>15s} | " + " ".join(f"{fmt(v):>9s}" for v in r_bl)
          + f" | {rec:13.2f} {cm:9.1f} {p5:8.1f} | {', '.join(notas)}")
        resumen.append((x, rec))

    p("\nComo leerlo: elige tu DDmax en la primera columna y usa el RECOMENDADO como riesgo por operacion. Un DDmax mas grande permite mas riesgo "
      "pero el CAGR mediano deja de crecer cuando se alcanza el riesgo que maximiza el crecimiento (ahi la cartera ya esta saturada: mas riesgo "
      "solo suma drawdown).")
    p("Limites: un solo camino historico de la watchlist (acciones fuertes de hoy), haircut declarado y no estimado, sin gaps al stop, "
      "bootstrap de bloques supone que el futuro mezcla trozos del pasado. Rentabilidades pasadas no garantizan resultados futuros.")
    p(f"Tiempo {time.time() - t0:.0f}s")
    H.to_csv(CARPETA / "turtle_riesgo_montecarlo_historia.csv", index=False)
    (CARPETA / "turtle_riesgo_montecarlo_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
