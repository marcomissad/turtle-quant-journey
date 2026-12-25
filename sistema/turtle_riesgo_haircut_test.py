# -*- coding: utf-8 -*-
"""
turtle_riesgo_haircut_test.py - RIESGO POR OPERACION BAJO TOPE DE DRAWDOWN CON VARIOS RECORTES (HAIRCUT) DEL RETORNO
=====================================================================================================================
Extiende turtle_riesgo_montecarlo_test.py (que usa un solo recorte de 25%). Se importa de ese archivo (bootstrap_dd, cruce, interp, constantes);
ese archivo NO se modifica.

POR QUE: el recorte de 25% era 21 puntos medidos (entrada a la apertura siguiente) mas ~4 de holgura por supervivencia. Pero la Turtle de las 780
acciones sin preseleccion rinde CAGR 13.2% contra 28.2% de la watchlist en la misma cartera: una caida de ~53%. Eso muestra que la preseleccion de la
watchlist puede explicar mucho mas que 4 puntos. No se puede medir cuanto del retorno futuro se mantendra, asi que se muestran ESCENARIOS.

ESCENARIOS DE RECORTE del retorno medio diario (declarados antes de correr):
   0%  backtest tal cual (techo, no es una expectativa)
  25%  = solo el efecto medido de entrar a la apertura siguiente + holgura chica (el Montecarlo anterior)
  50%  = aproximadamente la brecha 780 acciones vs watchlist (13.2 vs 28.2) o entrada a la apertura mas la mitad del resto
  75%  = escenario pesimista (la ventaja de la watchlist casi no se mantiene)
Metodo identico al anterior: 14 riesgos por operacion (0.10%-1.5%), cartera de la watchlist (ALTA_VOL, 30 posiciones, costo 0.10%), retornos diarios,
bootstrap de bloques de 21/63/126 ruedas, 4,000 trayectorias de 10 años, riesgo maximo r* tal que P(maxDD > DDmax) <= 5%, RECOMENDADO = 0.75 x r*
(del bloque mas conservador). Se agrega, para cada DDmax y escenario: CAGR mediano y p5, ganancia anual aproximada en dolares sobre el capital
(mediana y p5), y probabilidad de CAGR < 0 en 10 años.

Lectura: el DDmax es una decision tuya; la columna de escenario te dice cuanto esperar en dinero segun cuanta ventaja de la watchlist se mantenga.
Un recorte mayor baja el retorno medio, por lo que el drawdown de las trayectorias empeora (mas caidas sin recuperacion): baja el riesgo recomendado y la ganancia esperada cae mucho.
Limites: un solo camino historico de la watchlist (acciones fuertes de hoy); sin gaps al stop; el bootstrap supone que el futuro mezcla trozos del
pasado; el recorte es una resta al retorno medio (no cambia la volatilidad). Rentabilidades pasadas no garantizan resultados futuros.
Uso: python turtle_riesgo_haircut_test.py [--desde 2010] [--max-pos 30] [--ddmax 20,25,30,35,40,50] [--capital 36000]
Tarda ~3-4 minutos. Guarda turtle_riesgo_haircut_log.txt y turtle_riesgo_haircut_resultados.csv
"""
import argparse
import time

import numpy as np
import pandas as pd

import portafolio_turtle as pt
import turtle_riesgo_montecarlo_test as MC

CARPETA = MC.CARPETA
CLAVE = MC.CLAVE
RIESGOS = MC.RIESGOS
COSTO = MC.COSTO
HAIRCUTS = [0.0, 0.25, 0.50, 0.75]
BLOQUES = [21, 63, 126]
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde", type=int, default=2010)
    ap.add_argument("--max-pos", type=int, default=30)
    ap.add_argument("--ddmax", type=str, default="20,25,30,35,40,50")
    ap.add_argument("--capital", type=float, default=36000.0)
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
    p("=" * 118)
    p(f" RIESGO POR OPERACION CON VARIOS RECORTES DEL RETORNO: watchlist {cal[0].date()} -> {cal[-1].date()}, {len(t):,} operaciones, hasta {a.max_pos} posiciones, "
      f"capital {a.capital:,.0f}, costo {COSTO}%")
    p("=" * 118)
    rets = {}
    for rk in RIESGOS:
        eq, cerr, info = pt.simular(t, P, cal, a.capital, rk, a.max_pos, COSTO, prioridad=prio)
        rets[rk] = eq.pct_change().dropna().values

    res = {}
    for hc in HAIRCUTS:
        for bl in BLOQUES:
            for rk in RIESGOS:
                res[(hc, bl, rk)] = MC.bootstrap_dd(rets[rk], bl, hc, MC.N_PATH, MC.ANIOS_PATH, rng)

    p("\nCAGR MEDIANO por riesgo y escenario (bloque 63) y drawdown p95:")
    p(f"{'riesgo %':>9s} | " + " ".join(f"{'CAGR '+str(int(h*100))+'%':>10s}" for h in HAIRCUTS) + " | " + " ".join(f"{'DDp95 '+str(int(h*100))+'%':>11s}" for h in HAIRCUTS))
    for rk in RIESGOS:
        p(f"{rk:9.2f} | " + " ".join(f"{np.median(res[(h, 63, rk)][1]):10.1f}" for h in HAIRCUTS) + " | "
          + " ".join(f"{np.percentile(res[(h, 63, rk)][0], 5):11.1f}" for h in HAIRCUTS))

    filas = []
    p(f"\nRIESGO RECOMENDADO (0.75 x r*, r* con P(maxDD > DDmax) <= {a.alfa * 100:.0f}%, bloque mas conservador) y lo que se puede esperar sobre {a.capital:,.0f} por ano:")
    for x in ddmax:
        p(f"\n  DDmax {x:.0f}%")
        p(f"  {'escenario':>10s} {'r*':>6s} {'RECOM %':>8s} {'$ riesgo/trade':>15s} {'CAGR med':>9s} {'CAGR p5':>8s} {'$/ano med':>10s} {'$/ano p5':>9s} {'P(CAGR<0)':>10s}")
        for hc in HAIRCUTS:
            r_bl = []
            for bl in BLOQUES:
                probs = [(res[(hc, bl, rk)][0] < -x).mean() for rk in RIESGOS]
                r_bl.append(MC.cruce(RIESGOS, probs, a.alfa))
            if any(v is None for v in r_bl):
                p(f"  {int(hc * 100):>9d}% {'s/d':>6s}  no alcanza ni con el riesgo minimo de la rejilla (0.10%)")
                filas.append(dict(ddmax=x, haircut=hc, recomendado=np.nan))
                continue
            rs = min(r_bl)
            rec = 0.75 * rs
            cmed = MC.interp(RIESGOS, [np.median(res[(hc, 63, rk)][1]) for rk in RIESGOS], rec)
            cp5 = MC.interp(RIESGOS, [np.percentile(res[(hc, 63, rk)][1], 5) for rk in RIESGOS], rec)
            pneg = MC.interp(RIESGOS, [(res[(hc, 63, rk)][1] < 0).mean() * 100 for rk in RIESGOS], rec)
            p(f"  {int(hc * 100):>9d}% {rs:6.2f} {rec:8.2f} {a.capital * rec / 100:15,.0f} {cmed:9.1f} {cp5:8.1f} {a.capital * cmed / 100:10,.0f} {a.capital * cp5 / 100:9,.0f} {pneg:9.1f}%")
            filas.append(dict(ddmax=x, haircut=hc, r_estrella=rs, recomendado=rec, cagr_med=cmed, cagr_p5=cp5, prob_cagr_neg=pneg))

    p("\nComo leerlo: elige tu DDmax (el drawdown que aguantarias en el 95% de los casos) y mira las filas de los escenarios 25% y 50%. Con recortes mayores el riesgo recomendado baja "
      "y la ganancia esperada cae mucho mas; 's/d' = ni 0.10% cumple el tope. $ riesgo/trade es lo que pierdes si un trade toca el stop de 2N.")
    p("Limites: un solo camino historico de la watchlist (acciones fuertes de hoy), recorte declarado y no estimado, sin gaps al stop, bootstrap de bloques. "
      "Rentabilidades pasadas no garantizan resultados futuros.")
    p(f"Tiempo {time.time() - t0:.0f}s")
    pd.DataFrame(filas).to_csv(CARPETA / "turtle_riesgo_haircut_resultados.csv", index=False)
    (CARPETA / "turtle_riesgo_haircut_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
