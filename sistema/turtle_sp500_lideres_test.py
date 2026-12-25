#!/usr/bin/env python3
"""
Turtle solo sobre las LIDERES del S&P 500, elegidas cada enero. No modifica ningun script existente.

SELECCION: con el ultimo cierre del año anterior, entre los miembros del indice en esa fecha, las que mas
subieron en 252 sesiones. La Turtle solo abre entradas en esas acciones durante ese año; las posiciones
abiertas siguen hasta su salida normal. Desde enero 2001.

CRITERIOS, fijados antes de ver resultados (25/12/2026). Decide SOLO el grupo de 50; 10 y 30 son
informativos. Se evalua cada riesgo (0.20% y 0.50%) por separado.
  MEJORA     : CAGR mayor que la Turtle con las 500 en 2001-2013 y en 2014-hoy.
  SELECCION  : en el periodo completo, percentil >= 95 en Calmar y tambien en Sharpe frente a 200
               selecciones de 50 al azar (mismas reglas).
  SUPERA SPY : CAGR mayor que SPY y caida maxima igual o menor en los dos tramos.

Comparacion adicional: comprar y mantener las mismas lideres, a partes iguales, cambiando cada enero.

LIMITES: faltan precios de muchas empresas retiradas (favorece a todos los resultados, sobre todo a comprar
y mantener); sin saltos mas alla del stop, impuestos ni comision minima.

Uso (en la carpeta Sectores, despues de turtle_sp500_pit_test.py):  python turtle_sp500_lideres_test.py
Guarda en la carpeta lideres_sp500: resultados.csv, seleccion_por_año.csv, curvas.png
"""
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import portafolio_turtle as pt
import turtle_sp500_pit_test as PIT

AQUI = Path(__file__).resolve().parent
OUT = AQUI / "lideres_sp500"
CAPITAL, COSTO, MAX_POS = PIT.CAPITAL, PIT.COSTO, PIT.MAX_POS
RIESGOS, GRUPOS, PRINCIPAL, AZAR = [0.20, 0.50], [10, 30, 50], 50, 200
INICIO = pd.Timestamp("2001-01-01")
TRAMOS = {"2001-hoy": (INICIO, None), "2001-2013": (INICIO, pd.Timestamp("2013-12-31")),
          "2014-hoy": (pd.Timestamp("2014-01-01"), None)}
G = {}


def iniciar(tr, P, cal, prio):
    G.update(tr=tr, P=P, cal=cal, prio=prio)


def turtle(mask, riesgo):
    t = G["tr"][mask]
    return pt.simular(t, G["P"], G["cal"], CAPITAL, riesgo, MAX_POS, COSTO,
                      prioridad={i: G["prio"][i] for i in t.index})[0]


def en_seleccion(sel):
    tr = G["tr"]
    return np.array([t in sel.get(a, ()) for t, a in zip(tr["ticker"], tr["fecha_entrada"].dt.year)])


def medir(eq, ini, fin):
    previo = eq[eq.index < ini]
    e = eq[(eq.index >= ini) & ((eq.index <= fin) if fin is not None else True)]
    if len(previo):
        e = pd.concat([previo.iloc[-1:], e])
    e = e / e.iloc[0]
    años = (e.index[-1] - e.index[0]).days / 365.25
    cagr = (e.iloc[-1] ** (1 / años) - 1) * 100
    dd = (e / e.cummax() - 1).min() * 100
    r = e.pct_change().dropna()
    sharpe = r.mean() / r.std() * 252 ** .5 if r.std() > 0 else 0.0
    return {"cagr": cagr, "maxdd": dd, "sharpe": sharpe, "calmar": cagr / abs(dd) if dd < 0 else 0.0}


def job_azar(x):
    semilla, riesgo, elegibles = x
    rng = np.random.default_rng(semilla)
    sel = {a: set(rng.choice(v, min(PRINCIPAL, len(v)), replace=False)) for a, v in elegibles.items()}
    m = medir(turtle(en_seleccion(sel), riesgo), INICIO, None)
    return riesgo, m["cagr"], m["calmar"], m["sharpe"]


def comprar_y_mantener(sel, ohlcv, cal):
    valor, curva, antes = float(CAPITAL), [], set()
    for año, nombres in sel.items():
        dias = cal[cal.year == año]
        if not len(dias) or not nombres:
            continue
        base = dias[0] - pd.Timedelta(days=1)
        rel = []
        for t in nombres:
            s = ohlcv[t]["Close"]
            p0 = s[s.index <= base].iloc[-1]
            rel.append(s[s.index <= dias[-1]].reindex(s.index[s.index <= dias[-1]].union(dias)).ffill().reindex(dias) / p0)
        cambio = 1.0 - len(antes & set(nombres)) / len(nombres)
        v = valor * (1 - cambio * COSTO / 100) * pd.concat(rel, axis=1).ffill().fillna(1.0).mean(axis=1)
        curva.append(v)
        valor, antes = v.iloc[-1], set(nombres)
    return pd.concat(curva)


def main():
    OUT.mkdir(exist_ok=True)
    fechas, miembros = PIT.lista_historica()
    cache = AQUI / "sp500_pit_ohlcv.pkl"
    if not cache.exists():
        raise SystemExit("Falta sp500_pit_ohlcv.pkl: corre primero turtle_sp500_pit_test.py")
    ohlcv = pickle.load(open(cache, "rb"))
    spy = pt._bajar("SPY", "1999-01-01")[1]
    cal = spy.index[spy.index >= INICIO]

    def miembros_en(d):
        i = np.searchsorted(fechas, np.datetime64(d), side="right") - 1
        return miembros[i] if i >= 0 else set()

    # seleccion de cada enero, solo con datos hasta el cierre del año anterior
    elegibles, orden, filas_sel = {}, {}, []
    for año in sorted(set(cal.year)):
        corte = spy.index[spy.index < pd.Timestamp(año, 1, 1)][-1]
        cand = {}
        for t in miembros_en(corte):
            h = ohlcv.get(t)
            if h is None:
                continue
            s = h["Close"][h.index <= corte]
            if len(s) > 252 and s.index[-1] >= corte - pd.Timedelta(days=10):
                cand[t] = s.iloc[-1] / s.iloc[-253] - 1
        orden[año] = sorted(cand, key=cand.get, reverse=True)
        elegibles[año] = sorted(cand)
        filas_sel += [{"año": año, "puesto": i + 1, "ticker": t, "subida_12m_%": round(100 * cand[t], 1)}
                      for i, t in enumerate(orden[año][:PRINCIPAL])]
        print(f"  {año}: {len(cand)} candidatas de {len(miembros_en(corte))} | top 10: {' '.join(orden[año][:10])}")
    pd.DataFrame(filas_sel).to_csv(OUT / "seleccion_por_año.csv", index=False)

    print(f"Calculando operaciones Turtle de {len(ohlcv)} acciones (varios minutos)...")
    nucleos = max((os.cpu_count() or 2) - 1, 1)
    with ProcessPoolExecutor(max_workers=nucleos) as ex:
        filas = [f for fl in ex.map(PIT.trades_de, [(t, h, spy.index[-1]) for t, h in ohlcv.items()], chunksize=4)
                 for f in fl]
    tr = PIT.preparar(filas, ohlcv)
    tr = tr[tr["fecha_entrada"].isin(cal)].reset_index(drop=True)
    tr = tr[[t in miembros_en(d) or t in orden[d.year][:PRINCIPAL]
             for t, d in zip(tr["ticker"], tr["fecha_entrada"])]].reset_index(drop=True)
    P = pd.DataFrame({k: ohlcv[k]["Close"] for k in set(tr["ticker"])}).reindex(cal).ffill()
    prio = tr["atr_pct"].fillna(-1e18).to_dict()
    iniciar(tr, P, cal, prio)

    curvas = {"SPY": CAPITAL * spy.reindex(cal) / spy.reindex(cal).iloc[0]}
    mask500 = np.array([t in miembros_en(d) for t, d in zip(tr["ticker"], tr["fecha_entrada"])])
    for rk in RIESGOS:
        print(f"Simulando riesgo {rk:.2f}%...")
        curvas[f"Turtle 500 | {rk:.2f}%"] = turtle(mask500, rk)
        for k in GRUPOS:
            sel = {a: set(v[:k]) for a, v in orden.items()}
            curvas[f"Turtle top{k} | {rk:.2f}%"] = turtle(en_seleccion(sel), rk)
    for k in GRUPOS:
        curvas[f"Comprar y mantener top{k}"] = comprar_y_mantener({a: v[:k] for a, v in orden.items()}, ohlcv, cal)

    res = pd.DataFrame([{"tramo": tn, "cartera": n, **medir(eq, a, b)}
                        for tn, (a, b) in TRAMOS.items() for n, eq in curvas.items()])

    print(f"{AZAR} selecciones al azar por cada riesgo (lo mas lento)...")
    tareas = [(s, rk, elegibles) for rk in RIESGOS for s in range(AZAR)]
    with ProcessPoolExecutor(max_workers=nucleos, initializer=iniciar, initargs=(tr, P, cal, prio)) as ex:
        azar = []
        for i, x in enumerate(ex.map(job_azar, tareas, chunksize=2), 1):
            azar.append(x)
            if i % 40 == 0:
                print(f"  {i}/{len(tareas)}")
    az = pd.DataFrame(azar, columns=["riesgo", "cagr", "calmar", "sharpe"])
    res.round(2).to_csv(OUT / "resultados.csv", index=False)
    az.round(3).to_csv(OUT / "azar.csv", index=False)

    for tn in TRAMOS:
        print(f"\n--- {tn} ---")
        print(res[res.tramo == tn].drop(columns="tramo").round(2).to_string(index=False))

    def fila(tn, n):
        return res[(res.tramo == tn) & (res.cartera == n)].iloc[0]

    print(f"\nVEREDICTO (grupo de {PRINCIPAL})")
    mitades = ["2001-2013", "2014-hoy"]
    for rk in RIESGOS:
        n = f"Turtle top{PRINCIPAL} | {rk:.2f}%"
        mejora = all(fila(t, n).cagr > fila(t, f"Turtle 500 | {rk:.2f}%").cagr for t in mitades)
        a, f = az[az.riesgo == rk], fila("2001-hoy", n)
        pc, ps = 100 * (a.calmar < f.calmar).mean(), 100 * (a.sharpe < f.sharpe).mean()
        supera = all(fila(t, n).cagr > fila(t, "SPY").cagr and fila(t, n).maxdd >= fila(t, "SPY").maxdd
                     for t in mitades)
        print(f"  riesgo {rk:.2f}%: MEJORA frente a las 500: {'SI' if mejora else 'NO'} | "
              f"SELECCION: {'SI' if min(pc, ps) >= 95 else 'NO'} (percentil Calmar {pc:.0f}, Sharpe {ps:.0f}; "
              f"CAGR {f.cagr:.1f} vs mediana al azar {a.cagr.median():.1f}) | SUPERA SPY: {'SI' if supera else 'NO'}")

    plt.figure(figsize=(8, 6))
    for n, c in [("SPY", "#555555"), ("Turtle 500 | 0.50%", "#1d5fa7"), ("Turtle top50 | 0.50%", "#d1495b"),
                 ("Comprar y mantener top50", "#2a9d8f")]:
        plt.plot(curvas[n].index, curvas[n].values, label=n, color=c)
    plt.yscale("log")
    plt.title("Capital desde 2001 (36,000 iniciales, escala log)")
    plt.grid(alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "curvas.png", dpi=130)


if __name__ == "__main__":
    main()
