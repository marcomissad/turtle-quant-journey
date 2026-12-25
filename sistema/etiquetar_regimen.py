#!/usr/bin/env python3
"""
Etiquetar trades por regimen de mercado - Wall Street Radar
================================================================================

Paso 2 del plan de la cartilla "regimenes de mercado". Toma los CSV de trades
de cada backtest (Turtle, Darvas, Minervini, Elder) y le pone a cada trade el
regimen4 (ALCISTA / NO ALCISTA x VOL ALTA / BAJA) que regia el DIA DE ENTRADA,
leido de regimen_diario.csv (lo genera regimen_mercado.py).

Reglas fijadas de antemano (no se tocan mirando resultados):
  - El regimen de un trade es el de su fecha de entrada (ultimo dia de regimen
    en o antes de esa fecha; asi no se mira al futuro).
  - Por celda y sistema: n, R promedio, Win Rate, Profit Factor, y lo mismo
    separado en TRAIN / TEST (corte cronologico en la mediana de fechas de
    entrada de cada sistema, igual que los monkey tests).
  - Celdas con menos de MIN_TRADES (100) se marcan "POCA MUESTRA" y no se
    interpretan.
  - Esto SOLO describe. No dice si una celda "funciona": eso lo decide el
    monkey test por regimen (paso siguiente): percentil >= 95 en TRAIN y TEST.

Uso:
    python3 regimen_mercado.py --años 10 --csv regimen_diario.csv
    python3 etiquetar_regimen.py
    python3 etiquetar_regimen.py --sistemas turtle=backtest_turtle_resultado.csv minervini=backtest_minervini_resultado.csv

Salida: tabla en pantalla + etiquetado_regimen_resumen.csv (una fila por
sistema x celda x periodo) + un CSV de trades etiquetados por sistema
(etiquetado_<sistema>.csv) para el monkey test por regimen.

Requiere: pandas, numpy
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_TRADES = 100

SISTEMAS_DEFAULT = {
    "turtle": "backtest_turtle_resultado.csv",
    "darvas": "backtest_darvas_resultado.csv",
    "minervini": "backtest_minervini_resultado.csv",
    "elder": "backtest_elder_resultado.csv",
}

CELDAS = ["ALCISTA | VOL BAJA", "ALCISTA | VOL ALTA", "NO ALCISTA | VOL BAJA", "NO ALCISTA | VOL ALTA"]


def profit_factor(rs):
    rs = np.asarray(rs, dtype=float)
    gan, perd = rs[rs > 0].sum(), rs[rs < 0].sum()
    return (gan / abs(perd)) if perd != 0 else (np.inf if gan > 0 else 0.0)


def metricas(r):
    return {
        "n": len(r),
        "R_prom": round(float(np.mean(r)), 3) if len(r) else np.nan,
        "WinRate_%": round(float((np.asarray(r) > 0).mean() * 100), 1) if len(r) else np.nan,
        "PF": round(profit_factor(r), 2) if len(r) else np.nan,
    }


def etiquetar(df, regimen):
    df = df.copy()
    df["fecha_entrada"] = pd.to_datetime(df["fecha_entrada"])
    df = df[df["r_combinado"].notna()].sort_values("fecha_entrada")
    reg = regimen.sort_index()
    lab = pd.merge_asof(df, reg.rename("regimen4").reset_index().rename(columns={"fecha": "fecha_reg"}),
                        left_on="fecha_entrada", right_on="fecha_reg", direction="backward")
    # trades anteriores al primer dia con regimen quedan sin etiqueta
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimen", type=str, default="regimen_diario.csv")
    ap.add_argument("--sistemas", nargs="*", default=None,
                    help="pares nombre=archivo.csv; por defecto los 4 sistemas")
    ap.add_argument("--salida", type=str, default="etiquetado_regimen_resumen.csv")
    a = ap.parse_args()

    base = Path(__file__).resolve().parent
    preg = base / a.regimen
    if not preg.exists():
        print(f"No se encontro {preg}. Corre primero: python3 regimen_mercado.py --años 10")
        sys.exit(1)
    regimen = pd.read_csv(preg, parse_dates=["fecha"]).set_index("fecha")["regimen4"]

    if a.sistemas:
        sistemas = dict(s.split("=", 1) for s in a.sistemas)
    else:
        sistemas = SISTEMAS_DEFAULT

    filas = []
    for nombre, archivo in sistemas.items():
        p = base / archivo
        if not p.exists():
            print(f"[{nombre}] no existe {archivo}, se salta")
            continue
        lab = etiquetar(pd.read_csv(p), regimen)
        sin = lab["regimen4"].isna().sum()
        lab = lab[lab["regimen4"].notna()].copy()
        corte = lab["fecha_entrada"].median()
        lab["periodo"] = np.where(lab["fecha_entrada"] <= corte, "TRAIN", "TEST")
        lab.to_csv(base / f"etiquetado_{nombre}.csv", index=False)

        print(f"\n=== {nombre.upper()} === {len(lab)} trades con regimen "
              f"({lab['fecha_entrada'].min().date()} -> {lab['fecha_entrada'].max().date()}); "
              f"sin regimen (antes del arranque): {sin} | corte TRAIN/TEST: {corte.date()}")
        print(f"{'celda':<24}{'periodo':<8}{'n':>6}{'R prom':>9}{'WR %':>8}{'PF':>7}  nota")
        for celda in CELDAS:
            for per in ["TODO", "TRAIN", "TEST"]:
                sub = lab[lab["regimen4"] == celda]
                if per != "TODO":
                    sub = sub[sub["periodo"] == per]
                m = metricas(sub["r_combinado"].values)
                nota = "POCA MUESTRA" if m["n"] < MIN_TRADES else ""
                filas.append({"sistema": nombre, "celda": celda, "periodo": per, **m, "nota": nota})
                print(f"{celda:<24}{per:<8}{m['n']:>6}{m['R_prom']:>9}{m['WinRate_%']:>8}{m['PF']:>7}  {nota}")
        m = metricas(lab["r_combinado"].values)
        print(f"{'TODAS LAS CELDAS':<24}{'TODO':<8}{m['n']:>6}{m['R_prom']:>9}{m['WinRate_%']:>8}{m['PF']:>7}")

    if filas:
        pd.DataFrame(filas).to_csv(base / a.salida, index=False)
        print(f"\nGuardado: {a.salida} y etiquetado_<sistema>.csv")


if __name__ == "__main__":
    main()
