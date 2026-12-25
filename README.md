# Mi camino hacia el trading cuantitativo: el sistema Turtle

Este repositorio documenta cómo pongo a prueba un sistema de seguimiento de tendencia: qué mide, qué resultados dio
y qué **no** funcionó. No es una recomendación de inversión.

**Resumen honesto:** con los criterios fijados antes de mirar los resultados, el sistema **no demostró superar al S&P 500**.

## El sistema (solo compras)

| Regla | Valor |
|---|---|
| Entrada | Cierre sobre el máximo de 20 días (S1) o 55 días (S2) |
| Stop inicial | Entrada − 2 × ATR20, evaluado al cierre |
| Toma parcial | 50% a 3R; el stop pasa al precio de entrada |
| Salida | Canal de 10 días (S1) o 20 días (S2) |
| Filtro S1 | Se salta la señal si la anterior fue ganadora |
| Cartera | Máximo 30 posiciones, primero las de mayor ATR% |

## Resultados

Cartera simulada de 36,000 USD, costo de 0.10% ida y vuelta, 780 acciones fuera de mi watchlist. CAGR (caída máxima):

| Cartera | 2016–2026 | 2000–2026 |
|---|---|---|
| SPY con dividendos | 15.9% (−33.7%) | 8.3% (−55.2%) |
| Turtle, riesgo 0.20% | 10.0% (−19.2%) | 10.8% (−30.9%) |
| Turtle, riesgo 0.50% | 12.9% (−27.3%) | 13.7% (−55.6%) |

En mi watchlist de 159 acciones da 30.8% al año, pero esa lista la elegí sabiendo qué acciones habían subido.
No la uso como expectativa.

### Otras pruebas

- **Regla de salto de S1:** saltar toda la ruptura mejoró el Calmar en 2016–2022 y 2022–2026, pero el intervalo de la
  diferencia mensual (−0.28% a +0.74%) incluye el cero. No cambié la regla.
- **Riesgo por operación:** para no caer más de 20% (95% de las simulaciones, suponiendo 25% menos de retorno),
  el riesgo recomendado es 0.058% por operación, con una ganancia mediana cercana a 4% al año.
- **Registro hacia adelante (señales anotadas, sin operar):** hasta el 25/12/2026 las señales tomadas promedian
  −0.65R, con 18% positivas. Es poco tiempo para concluir.

## Lo que probé y descarté

Meta-etiquetado y ML, filtros de régimen, sector y fuerza relativa, cortos, piramidación, optimización de parámetros
y combinaciones con otros sistemas. Ninguno mostró una mejora suficiente para cambiar las reglas.

## Límites

- Las 780 acciones también son sobrevivientes: faltan las que quebraron o dejaron de cotizar. Eso favorece a la Turtle.
- No se modelan los saltos de precio más allá del stop, impuestos ni comisiones mínimas por orden.
- Los datos vienen de Yahoo Finance y no se incluyen. Sin esos archivos, las pruebas no se reproducen tal cual.

## Ruta

1. Cerrar pendientes del análisis (en curso).
2. Ejecución en paper con IBKR (`ib_async`).
3. Replicar el backtest en QuantConnect Lean.
4. Universo histórico que incluya acciones retiradas.
5. Contexto con herramientas de IA, sin cambiar las reglas.

## Contenido

- `sistema/`: señales, gestión de salida, backtest, simulador de cartera y pruebas (`*_test.py`).
- `registro/`: señales anotadas día a día y su resultado.

## Cómo está hecho

El código se escribió con ayuda de IA (Claude). Las reglas y las decisiones son mías, y las pruebas sobre mis datos
las ejecuto yo.

```
pip install -r requirements.txt
```
