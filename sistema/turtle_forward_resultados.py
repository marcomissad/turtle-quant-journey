#!/usr/bin/env python3
"""
Resultados del registro hacia adelante del Turtle, sin tocar el registro original.

Lee turtle_forward_log.csv y escribe turtle_forward_log_resultados.csv (archivo nuevo).
Usa simular_gestion de turtle_gestion_salida.py (mismas reglas de salida del backtest).

Splits y dividendos: Yahoo reajusta el historial, asi que el precio guardado puede no coincidir.
Aqui la entrada es el cierre AJUSTADO de la fecha de la señal y stop/riesgo se recalculan sobre
esa misma serie. La columna factor_ajuste = cierre ajustado / precio guardado; si se aleja de 1
en mas de 2%, revisar ese ticker.

R: cerrada = R realizado. Abierta = R a precio actual (con el 50% en 3R si ya se tomo el parcial).
No incluye comisiones ni gaps contra el stop. No es una prueba de ventaja: la muestra es corta.

Uso (en la carpeta Sectores):  python turtle_forward_resultados.py
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from turtle_gestion_salida import simular_gestion

AQUI = Path(__file__).resolve().parent
ENTRADA = AQUI / "turtle_forward_log.csv"
SALIDA = AQUI / "turtle_forward_log_resultados.csv"


def descargar(ticker):
    h = yf.Ticker(ticker).history(period="2y", auto_adjust=True)
    h = h[h["Close"].notna()]
    if h.empty:
        raise ValueError("sin datos")
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    ahora = datetime.now(ZoneInfo("America/New_York"))
    # descartar la vela de hoy si la rueda no ha cerrado
    if h.index[-1].date() == ahora.date() and ahora.hour < 16:
        h = h.iloc[:-1]
    return h


def evaluar(fila, h):
    fecha = pd.Timestamp(fila["fecha_senal"])
    if fecha not in h.index:
        return {"estado": "ERROR: fecha sin datos"}
    entrada = float(h.loc[fecha, "Close"])
    r = simular_gestion(h, fecha, entrada, sistema=fila["sistema"])
    if "error" in r:
        return {"estado": "ERROR: " + r["error"]}
    cerrada = r["fecha_salida"] is not None
    precio = r["precio_salida"] if cerrada else r["precio_actual"]
    rem = (float(precio) - entrada) / float(r["riesgo_inicial"])
    total = 1.5 + 0.5 * rem if r["parcial_tomado"] else rem
    return {
        "estado": "CERRADA" if cerrada else "ABIERTA",
        "entrada_ajustada": round(entrada, 2),
        "factor_ajuste": round(entrada / float(fila["precio"]), 4),
        "parcial_tomado": bool(r["parcial_tomado"]),
        "fecha_salida": r["fecha_salida"],
        "precio_salida": r["precio_salida"],
        "R": round(float(total), 2),
    }


def resumen(df, titulo):
    d = df.dropna(subset=["R"])
    print(f"\n{titulo}: {len(df)} señales, {len(d)} evaluadas")
    for nombre, g in [("cerradas", d[d.estado == "CERRADA"]), ("abiertas", d[d.estado == "ABIERTA"]), ("todas", d)]:
        if len(g):
            print(f"  {nombre:9s} n={len(g):3d}  R medio={g.R.mean():+.2f}  R total={g.R.sum():+.1f}  positivas={100 * (g.R > 0).mean():.0f}%")


def main():
    log = pd.read_csv(ENTRADA)
    cache, filas = {}, []
    for _, f in log.iterrows():
        t = f["ticker"]
        try:
            if t not in cache:
                cache[t] = descargar(t)
            res = evaluar(f, cache[t])
        except Exception as e:
            res = {"estado": f"ERROR: {e}"}
        filas.append({**f.to_dict(), **res})
    out = pd.DataFrame(filas)
    for c in ("R", "factor_ajuste"):
        if c not in out.columns:
            out[c] = float("nan")
    out.to_csv(SALIDA, index=False)

    for tipo, g in out.groupby("tipo_señal"):
        resumen(g, tipo)
    raros = out[(out.factor_ajuste - 1).abs() > 0.02]
    if len(raros):
        print("\nREVISAR (ajuste > 2%, posible split):")
        print(raros[["ticker", "fecha_senal", "precio", "entrada_ajustada", "factor_ajuste"]].to_string(index=False))
    err = out[out.estado.astype(str).str.startswith("ERROR")]
    if len(err):
        print("\nERRORES:")
        print(err[["ticker", "fecha_senal", "estado"]].to_string(index=False))
    print("\nOJO: las perdedoras cierran antes que las ganadoras; mira 'todas', no solo 'cerradas'.")
    print(f"Guardado en {SALIDA.name}")


if __name__ == "__main__":
    main()
