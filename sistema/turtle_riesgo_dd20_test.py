#!/usr/bin/env python3
"""
Riesgo por operacion para una caida maxima de 20%. No modifica ningun script existente.

Mismo metodo que turtle_riesgo_haircut_test.py (cartera ALTA_VOL, 30 posiciones, costo 0.10%,
bootstrap de bloques 21/63/126, 4,000 trayectorias de 10 años), con riesgos por debajo de 0.10%.

CRITERIO, fijado antes de ver resultados (25/12/2026), el mismo que ya usabas:
  r* = mayor riesgo con P(caida > 20%) <= 5%, tomando el bloque mas conservador.
  Recomendado = 0.75 x r*. Escenarios de recorte del retorno medio: 0%, 25% y 50%.

Limites: watchlist con sesgo de supervivencia, sin gaps al stop, sin comision minima por orden.

Uso (en la carpeta Sectores):  python turtle_riesgo_dd20_test.py
Guarda: turtle_riesgo_dd20_resultados.csv
"""
import numpy as np
import pandas as pd

import portafolio_turtle as pt
import turtle_riesgo_montecarlo_test as MC

RIESGOS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12]
HAIRCUTS, BLOQUES = [0.0, 0.25, 0.50], [21, 63, 126]
CAPITAL, DDMAX, ALFA = 36000.0, 20.0, 0.05


def main():
    trades = pt.cargar_trades(MC.CARPETA / "etiquetado_turtle.csv")
    ft = pd.read_csv(MC.CARPETA / "turtle_features.csv", parse_dates=["fecha_entrada"])
    ft = ft[MC.CLAVE + ["atr_pct"]].drop_duplicates(MC.CLAVE)
    trades = trades.merge(ft, on=MC.CLAVE, how="left")
    precios = pt.cargar_precios(trades["ticker"].unique(),
                                (trades["fecha_entrada"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    spy = precios["SPY"]
    cal = spy.index[spy.index >= trades["fecha_entrada"].min()]
    P = pd.DataFrame({k: s for k, s in precios.items() if k in set(trades["ticker"])}).reindex(cal).ffill()
    prio = trades["atr_pct"].fillna(-1e18).to_dict()

    rets, hist = {}, {}
    print("Simulando la cartera (unos minutos)...")
    for rk in RIESGOS:
        eq, _, info = pt.simular(trades, P, cal, CAPITAL, rk, 30, MC.COSTO, prioridad=prio)
        rets[rk] = eq.pct_change().dropna().values
        hist[rk] = (pt.metricas(eq, CAPITAL), info["invertido_prom"])

    rng = np.random.default_rng(3)
    res = {(h, b, rk): MC.bootstrap_dd(rets[rk], b, h, MC.N_PATH, MC.ANIOS_PATH, rng)
           for h in HAIRCUTS for b in BLOQUES for rk in RIESGOS}

    filas = []
    print(f"\n{'riesgo%':>7s} {'USD':>4s} {'invert%':>7s} {'DDhist':>7s} | " +
          " ".join(f"P>20 r{int(h*100):<2d}" for h in HAIRCUTS) + " | " +
          " ".join(f"CAGR r{int(h*100):<2d}" for h in HAIRCUTS))
    for rk in RIESGOS:
        m, inv = hist[rk]
        probs = [max((res[h, b, rk][0] < -DDMAX).mean() for b in BLOQUES) * 100 for h in HAIRCUTS]
        cagr = [np.median(res[h, 63, rk][1]) for h in HAIRCUTS]
        print(f"{rk:7.2f} {CAPITAL*rk/100:4.0f} {inv:7.0f} {m['max_dd_pct']:7.1f} | " +
              " ".join(f"{x:8.1f}" for x in probs) + " | " + " ".join(f"{x:8.1f}" for x in cagr))
        filas.append(dict(riesgo=rk, invertido=inv, dd_hist=m["max_dd_pct"],
                          **{f"p_dd20_r{int(h*100)}": p for h, p in zip(HAIRCUTS, probs)},
                          **{f"cagr_r{int(h*100)}": c for h, c in zip(HAIRCUTS, cagr)}))

    print(f"\nRIESGO RECOMENDADO para caida maxima {DDMAX:.0f}%:")
    for h in HAIRCUTS:
        r_bl = [MC.cruce(RIESGOS, [(res[h, b, rk][0] < -DDMAX).mean() for rk in RIESGOS], ALFA) for b in BLOQUES]
        if any(v is None for v in r_bl):
            print(f"  recorte {int(h*100):2d}%: ni {RIESGOS[0]}% cumple")
            continue
        rec = 0.75 * min(r_bl)
        cagr = MC.interp(RIESGOS, [np.median(res[h, 63, rk][1]) for rk in RIESGOS], rec)
        aviso = "  (bajo el minimo probado)" if rec < RIESGOS[0] else ""
        print(f"  recorte {int(h*100):2d}%: r*={min(r_bl):.3f}%  usar {rec:.3f}% = {CAPITAL*rec/100:.0f} USD por operacion"
              f"  CAGR mediano {cagr:.1f}% = {CAPITAL*cagr/100:,.0f} USD/año{aviso}")
    pd.DataFrame(filas).to_csv(MC.CARPETA / "turtle_riesgo_dd20_resultados.csv", index=False)


if __name__ == "__main__":
    main()
