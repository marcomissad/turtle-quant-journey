#!/usr/bin/env python3
"""
Turtle en el S&P 500 de cada fecha: maximo 10 posiciones, 10% del capital en cada una. Desde 2001.

CRITERIOS, fijados antes de ver resultados (25/12/2026). Principal: prioridad ALTA_VOL (la de siempre).
  SUPERA SPY : CAGR mayor y caida maxima igual o menor en 2001-2013 y en 2014-hoy.
  PRIORIDAD  : ALTA_VOL aporta si queda en percentil >= 95 (Calmar y Sharpe) frente a 500 ordenes al azar.
Costo 0.10% ida y vuelta, efectivo sin intereses. Faltan precios de muchas empresas retiradas.
Simulador propio y rapido; se comprueba que coincide con portafolio_turtle.simular.
"""
import pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import portafolio_turtle as pt
import turtle_sp500_pit_test as PIT

CAPITAL, COSTO, N_POS, AZAR = 36000.0, 0.10, 10, 500
TRAMOS = {"2001-hoy": ("2001-01-01", None), "2001-2013": ("2001-01-01", "2013-12-31"), "2014-hoy": ("2014-01-01", None)}


def preparar_sim(tr, P, cal):
    col = {t: i for i, t in enumerate(P.columns)}
    di = {d: i for i, d in enumerate(cal)}
    T = [(col[r.ticker], r.precio_entrada, r.precio_parcial,
          r.precio_salida if pd.notna(r.fecha_salida) else None) for r in tr.itertuples()]
    ent, par, sal = [[[] for _ in cal] for _ in range(3)]
    for i, r in enumerate(tr.itertuples()):
        ent[di[r.fecha_entrada]].append(i)
        if r.fecha_parcial in di:
            par[di[r.fecha_parcial]].append(i)
        if r.fecha_salida in di:
            sal[di[r.fecha_salida]].append(i)
    return T, ent, par, sal, P.values.tolist()


def simular(S, prio, max_pos=N_POS):
    T, ent, par, sal, Pv = S
    cs = COSTO / 200
    cash, pos, held = CAPITAL, {}, set()
    curva, invertido, n_ent = [], [], 0
    for d in range(len(Pv)):
        fila = Pv[d]

        def salidas():
            nonlocal cash
            for i in par[d]:
                p = pos.get(i)
                if p and not p[3]:
                    v = p[0] * pt.PCT_PARCIAL
                    cash += v * T[i][2] * (1 - cs)
                    p[0] -= v
                    p[3] = True
            for i in sal[d]:
                p = pos.pop(i, None)
                if p:
                    cash += p[0] * T[i][3] * (1 - cs)
                    held.discard(T[i][0])

        def valor():
            v = 0.0
            for i, p in pos.items():
                px = fila[T[i][0]]
                if px == px:
                    p[2] = px
                v += p[0] * p[2] * p[1]
            return v

        salidas()
        equity = cash + valor()
        for i in sorted(ent[d], key=lambda i: -prio[i]):
            c, precio = T[i][0], T[i][1]
            if c in held or len(pos) >= max_pos:
                continue
            objetivo = equity / max_pos / precio
            acc = min(objetivo, cash / (precio * (1 + cs)))
            if acc < 0.5 * objetivo or acc <= 0:
                continue
            cash -= acc * precio * (1 + cs)
            px = fila[c]
            ok = px == px and px != 0
            pos[i] = [acc, precio / px if ok else 1.0, px if ok else precio, False]
            held.add(c)
            n_ent += 1
        salidas()
        eq = cash + valor()
        curva.append(eq)
        invertido.append(1 - cash / eq)
    return np.array(curva), float(np.mean(invertido)), n_ent


def medir(eq, ini, fin, cal):
    a = cal.searchsorted(pd.Timestamp(ini))
    b = len(cal) if fin is None else cal.searchsorted(pd.Timestamp(fin), side="right")
    e = eq[max(a - 1, 0):b]
    e = e / e[0]
    años = (cal[b - 1] - cal[max(a - 1, 0)]).days / 365.25
    cagr = (e[-1] ** (1 / años) - 1) * 100
    dd = (e / np.maximum.accumulate(e) - 1).min() * 100
    r = np.diff(e) / e[:-1]
    return {"cagr": cagr, "maxdd": dd, "sharpe": r.mean() / r.std() * 252 ** .5, "calmar": cagr / abs(dd)}


G = {}


def iniciar(S, n, cal):
    G.update(S=S, n=n, cal=cal)


def job(semilla):
    eq = simular(G["S"], np.random.default_rng(semilla).random(G["n"]).tolist())[0]
    return {f"{t}|{k}": v for t, (a, b) in TRAMOS.items() for k, v in medir(eq, a, b, G["cal"]).items()}


def main():
    fechas, miembros = PIT.lista_historica()
    ohlcv = pickle.load(open("sp500_pit_ohlcv.pkl", "rb"))
    spy = pt._bajar("SPY", "1999-01-01")[1]
    cal = spy.index[spy.index >= "2001-01-01"]
    with ProcessPoolExecutor(2) as ex:
        filas = [f for fl in ex.map(PIT.trades_de, [(t, h, spy.index[-1]) for t, h in ohlcv.items()], chunksize=4)
                 for f in fl]
    tr = PIT.preparar(filas, ohlcv)
    tr = tr[tr["fecha_entrada"].isin(cal)]
    ok = [t in miembros[np.searchsorted(fechas, np.datetime64(d), side="right") - 1]
          for t, d in zip(tr["ticker"], tr["fecha_entrada"])]
    tr = tr[ok].reset_index(drop=True)
    tr.to_pickle("trades_pit_500.pkl")
    P = pd.DataFrame({k: ohlcv[k]["Close"] for k in set(tr["ticker"])}).reindex(cal).ffill()
    S = preparar_sim(tr, P, cal)
    prio = tr["atr_pct"].fillna(-1e18).tolist()
    eq, inv, n = simular(S, prio)

    # comprobacion contra el simulador de siempre
    ref = pt.simular(tr, P, cal, CAPITAL, 1000.0, N_POS, COSTO, max_pct=100.0 / N_POS,
                     prioridad=dict(enumerate(prio)))[0]
    print("comprobacion: diferencia maxima con portafolio_turtle = %.6f%%" % (100 * np.abs(eq / ref.values - 1).max()))
    print(f"operaciones tomadas {n}, capital invertido en promedio {100 * inv:.0f}%, datos hasta {cal[-1].date()}")

    spy_eq = CAPITAL * spy.reindex(cal).values / spy.reindex(cal).values[0]
    with ProcessPoolExecutor(2, initializer=iniciar, initargs=(S, len(tr), cal)) as ex:
        az = pd.DataFrame(list(ex.map(job, range(AZAR), chunksize=10)))
    for t, (a, b) in TRAMOS.items():
        x, s = medir(eq, a, b, cal), medir(spy_eq, a, b, cal)
        print(f"\n--- {t} ---")
        for nom, m in [("Turtle 10 pos ALTA_VOL", x), ("SPY", s),
                       ("azar mediana", {k: az[f"{t}|{k}"].median() for k in x}),
                       ("azar p5", {k: az[f"{t}|{k}"].quantile(.05) for k in x}),
                       ("azar p95", {k: az[f"{t}|{k}"].quantile(.95) for k in x})]:
            print(f"{nom:26s}", {k: round(float(v), 2) for k, v in m.items()})
        print(f"percentil ALTA_VOL: Calmar {100 * (az[f'{t}|calmar'] < x['calmar']).mean():.0f}, "
              f"Sharpe {100 * (az[f'{t}|sharpe'] < x['sharpe']).mean():.0f} | ordenes al azar que superan SPY: "
              f"{100 * ((az[f'{t}|cagr'] > s['cagr']) & (az[f'{t}|maxdd'] >= s['maxdd'])).mean():.0f}%")


if __name__ == "__main__":
    main()
