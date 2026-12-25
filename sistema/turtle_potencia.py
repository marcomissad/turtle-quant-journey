#!/usr/bin/env python3
"""
Experimento 1: potencia estadistica y re-test de features con colas y clusters
================================================================================

Pregunta: el estudio de features dio "nada" (|rho| < 0.06). ¿Es porque NO HAY
señal, o porque el test NO TENIA POTENCIA para verla? Las dos cosas se ven
igual en una tabla de quintiles planos, pero implican decisiones distintas.

Por que el test original pudo ser debil (de la busqueda en libros/papers):
  - Los trades NO son independientes: en un mismo dia/semana varias acciones
    rompen a la vez y comparten el mismo mercado. El N efectivo es mucho menor
    que 8,554.
  - Un puñado de ganadores extremos (R 10-60) domina la media; el rho de
    Spearman y las medias por quintil son muy ruidosos con colas asi.
  - La ruptura ya filtra la muestra (restriccion de rango): las features casi
    no varian entre trades que ya pasaron el mismo filtro.

Que hace este script (todo se calcula por separado en TRAIN y en TEST):
  1. N EFECTIVO: agrupa los trades por semana de entrada, estima la correlacion
     intraclase (ICC) del R dentro de la semana y calcula
        N_eff = N / (1 + (m - 1) * ICC)       m = trades por semana
     Con N_eff calcula la CORRELACION MINIMA DETECTABLE (80% de potencia,
     5% de significancia):  rho_min ≈ 2.8 / sqrt(N_eff).
     Si rho_min es 0.08 y tus features tienen rho 0.02, el test no podia
     verlas aunque existieran: "sin potencia", no "sin señal".
  2. RE-TEST con tres variables de resultado:
        R            = r_combinado
        R_sem        = R menos el promedio de R de su semana (quita el efecto
                       "el mercado estuvo bien/mal esa semana"; deja solo lo que
                       distingue a un trade de sus compañeros de la misma semana)
        GRANDE       = 1 si R >= 3 (trade que llego a la toma parcial / cola
                       derecha), 0 si no
     Para cada feature: correlacion de Spearman, intervalo y estadistico t por
     BOOTSTRAP POR CLUSTER (se remuestrean semanas completas, 2,000 veces).
  3. Colas: probabilidad de GRANDE y R medio recortado (sin el 1% mas extremo
     de cada lado) por quintil de la feature (cortes de TRAIN aplicados a TEST),
     y cuanto aporta el 5% mejor de trades al R total.
  4. Feature de contexto "señales_dia" (cuantas señales hubo ese dia en toda la
     watchlist): ¿los dias con muchas rupturas simultaneas rinden distinto?

UMBRAL para tomar en serio una feature (correccion por 10-11 pruebas, Harvey-Liu-Zhu):
  |t| > 2.8 con el MISMO signo en TRAIN y en TEST, en al menos una de las
  variables R_sem o GRANDE. Un t de 2 en solo uno de los dos periodos es lo que
  esperarias por azar probando tantas cosas.

Uso:
    python turtle_potencia.py
    python turtle_potencia.py --boot 5000       (mas preciso, mas lento)
Requiere turtle_features.csv (lo genera turtle_features.py).
Guarda: turtle_potencia_resumen.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path(__file__).resolve().parent
FEATURES = ["riesgo_pct", "fuerza_rup", "rvol", "adx", "dist_ema200", "mom63", "dist_max52",
            "atr_pct", "cierre_rango", "rs_spy63", "senales_dia"]
UMBRAL_T = 2.8


def rank(s):
    return s.rank(method="average").to_numpy(dtype=float)


def n_efectivo(d):
    """N efectivo por correlacion intraclase de R dentro de la semana de entrada."""
    g = d.groupby("semana")["r_combinado"]
    n = len(d)
    k = g.ngroups
    media = d["r_combinado"].mean()
    ni = g.size().to_numpy(dtype=float)
    mi = g.mean().to_numpy()
    ssb = (ni * (mi - media) ** 2).sum()
    ssw = ((d["r_combinado"] - g.transform("mean")) ** 2).sum()
    msb = ssb / max(k - 1, 1)
    msw = ssw / max(n - k, 1)
    m0 = (n - (ni ** 2).sum() / n) / max(k - 1, 1)
    icc = max((msb - msw) / (msb + (m0 - 1) * msw), 0.0)
    m = n / k
    n_eff = n / (1 + (m - 1) * icc)
    return n, k, m, icc, n_eff


def corr_cluster_boot(x, y, cl, reps, rng):
    """Pearson sobre rangos (= Spearman) con bootstrap por cluster (semanas)."""
    codes, uniq = pd.factorize(cl)
    k = len(uniq)
    cnt = np.bincount(codes, minlength=k).astype(float)
    sx = np.bincount(codes, weights=x, minlength=k)
    sy = np.bincount(codes, weights=y, minlength=k)
    sxx = np.bincount(codes, weights=x * x, minlength=k)
    syy = np.bincount(codes, weights=y * y, minlength=k)
    sxy = np.bincount(codes, weights=x * y, minlength=k)

    def rho(idx_w):
        n = (cnt * idx_w).sum()
        a, b = (sx * idx_w).sum(), (sy * idx_w).sum()
        c = (sxy * idx_w).sum() - a * b / n
        vx = (sxx * idx_w).sum() - a * a / n
        vy = (syy * idx_w).sum() - b * b / n
        return c / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan

    r0 = rho(np.ones(k))
    bs = np.empty(reps)
    for i in range(reps):
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        bs[i] = rho(w)
    se = np.nanstd(bs)
    return r0, se, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(CARPETA / "turtle_features.csv"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    d = pd.read_csv(a.features, parse_dates=["fecha_entrada"])
    d = d.dropna(subset=["r_combinado"]).copy()
    d["semana"] = d["fecha_entrada"].dt.to_period("W").astype(str)
    d["senales_dia"] = d.groupby("fecha_entrada")["ticker"].transform("size")
    d["R_sem"] = d["r_combinado"] - d.groupby("semana")["r_combinado"].transform("mean")
    d["GRANDE"] = (d["r_combinado"] >= 3).astype(float)
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # ---------------- 1. N efectivo y potencia
    print("=" * 100)
    print("1. N EFECTIVO Y CORRELACION MINIMA DETECTABLE")
    print("=" * 100)
    filas = []
    for per in ["TRAIN", "TEST"]:
        s = d[d["periodo"] == per]
        n, k, m, icc, ne = n_efectivo(s)
        filas.append({"periodo": per, "trades": n, "semanas": k, "trades_x_semana": round(m, 1),
                      "ICC_semana": round(icc, 3), "N_efectivo": round(ne),
                      "rho_minimo_detectable": round(2.8 / np.sqrt(ne), 3),
                      "rho_min_si_fueran_independientes": round(2.8 / np.sqrt(n), 3)})
    print(pd.DataFrame(filas).to_string(index=False))
    print("\nLectura: si rho_minimo_detectable es mayor que el rho de tus features (todas < 0.06), el test original "
          "NO podia verlas aunque existieran.")

    # ---------------- 2. Re-test cluster-robusto
    print("\n" + "=" * 100)
    print("2. RE-TEST CON BOOTSTRAP POR SEMANA (t = rho / error estandar; umbral |t| > 2.8)")
    print("=" * 100)
    res = []
    for f in FEATURES:
        for y in ["r_combinado", "R_sem", "GRANDE"]:
            fila = {"feature": f, "resultado": {"r_combinado": "R"}.get(y, y)}
            for per in ["TRAIN", "TEST"]:
                s = d[d["periodo"] == per][[f, y, "semana"]].dropna()
                if s[f].nunique() < 5 or s[y].nunique() < 2:
                    fila[f"rho_{per}"], fila[f"t_{per}"] = np.nan, np.nan
                    continue
                r0, se, lo, hi = corr_cluster_boot(rank(s[f]), rank(s[y]), s["semana"].to_numpy(), a.boot, rng)
                fila[f"rho_{per}"] = round(r0, 3)
                fila[f"t_{per}"] = round(r0 / se, 2) if se > 0 else np.nan
            ok = (np.sign(fila["rho_TRAIN"]) == np.sign(fila["rho_TEST"])) and \
                 abs(fila["t_TRAIN"]) > UMBRAL_T and abs(fila["t_TEST"]) > UMBRAL_T
            fila["PASA"] = "SI" if ok else ""
            res.append(fila)
    r = pd.DataFrame(res)
    print(r.to_string(index=False))
    pasan = r[r["PASA"] == "SI"]
    print(f"\nFeatures que pasan (|t| > {UMBRAL_T} en TRAIN y TEST, mismo signo): "
          f"{', '.join(pasan['feature'] + ' [' + pasan['resultado'] + ']') if len(pasan) else 'NINGUNA'}")
    r.to_csv(CARPETA / "turtle_potencia_resumen.csv", index=False)

    # ---------------- 3. Colas por quintil
    print("\n" + "=" * 100)
    print("3. COLAS: P(R >= 3) y R medio recortado por quintil (cortes de TRAIN)")
    print("=" * 100)
    tr, te = d[d["periodo"] == "TRAIN"], d[d["periodo"] == "TEST"]

    def recortado(x):
        lo, hi = x.quantile(0.01), x.quantile(0.99)
        return x.clip(lo, hi).mean()

    filas = []
    for f in FEATURES:
        x = tr[f].dropna()
        cortes = np.unique(np.quantile(x, [0, .2, .4, .6, .8, 1]))
        if len(cortes) < 6:
            continue
        cortes[0], cortes[-1] = -np.inf, np.inf
        fila = {"feature": f}
        for nom, s in (("TR", tr), ("TE", te)):
            q = pd.cut(s[f], cortes, labels=False)
            p = s.groupby(q)["GRANDE"].mean() * 100
            m = s.groupby(q)["r_combinado"].apply(recortado)
            for i in range(5):
                fila[f"{nom}_P3_Q{i+1}"] = round(p.get(i, np.nan), 1)
            for i in (0, 4):
                fila[f"{nom}_Rrec_Q{i+1}"] = round(m.get(i, np.nan), 2)
        filas.append(fila)
    print(pd.DataFrame(filas).to_string(index=False))
    print("\nP3_Qk = % de trades con R >= 3 en el quintil k. Rrec = R medio recortado 1%/99%. Una feature util "
          "muestra P3 subiendo (o bajando) de Q1 a Q5 en TRAIN y TEST.")

    # ---------------- 4. Concentracion de la cola
    print("\n" + "=" * 100)
    print("4. CUANTO DEPENDE EL RESULTADO DE POCOS TRADES")
    print("=" * 100)
    for per in ["TRAIN", "TEST", "TODO"]:
        s = d if per == "TODO" else d[d["periodo"] == per]
        pos = s["r_combinado"].clip(lower=0).sort_values(ascending=False)
        tot = pos.sum()
        n = len(s)
        print(f"{per:5s}  trades {n} | R medio {s['r_combinado'].mean():.2f} | mediana {s['r_combinado'].median():.2f} | "
              f"top 1% de trades = {pos.head(max(n // 100, 1)).sum() / tot * 100:.0f}% del R positivo | "
              f"top 5% = {pos.head(max(n // 20, 1)).sum() / tot * 100:.0f}% | "
              f"R medio SIN el top 1% = {s['r_combinado'].sort_values().iloc[:-max(n // 100, 1)].mean():.2f}")
    print("\nRecordatorio: sesgo de supervivencia (watchlist = acciones fuertes de hoy). "
          "Si ninguna feature pasa Y el rho minimo detectable es mayor que 0.05, la conclusion correcta es "
          "'no se pudo detectar', no 'no existe'.")


if __name__ == "__main__":
    main()
