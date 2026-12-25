# Mi camino hacia el trading cuantitativo: el sistema Turtle

Este repositorio documenta cómo pongo a prueba un sistema de seguimiento de tendencia: qué mide, qué resultados dio
y qué **no** funcionó. No es una recomendación de inversión.

**Resultado principal:** usando solo las acciones que estaban en el S&P 500 en cada fecha, el sistema
**no supera al índice**. Con la lista de empresas de hoy parecía superarlo.

| Riesgo 0.50% por operación | 2016–2026 | 2000–2026 |
|---|---|---|
| Turtle con la lista de hoy (sesgada) | 17.4% | 12.7% |
| Turtle con la lista de cada fecha | 5.3% | 2.2% |
| SPY con dividendos | 15.0% | 8.1% |

Mismas reglas y mismo periodo (ganancia anual compuesta). La diferencia es el sesgo de supervivencia.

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

### S&P 500 con la composición de cada fecha (`turtle_sp500_pit_test.py`)

Criterio fijado antes de ver los resultados: "supera al S&P" solo si, con la lista histórica, tiene mayor CAGR que SPY
y una caída máxima igual o menor en las dos ventanas. No lo cumple con ninguno de los dos riesgos.

Cartera de 36,000 USD, costo de 0.10% ida y vuelta. CAGR (caída máxima), datos hasta el 24/12/2026:

| Cartera | 2016–2026 | 2000–2026 |
|---|---|---|
| SPY con dividendos | 15.0% (−33.7%) | 8.1% (−55.2%) |
| Turtle 0.20%, lista de cada fecha | 5.6% (−24.3%) | 3.5% (−39.2%) |
| Turtle 0.50%, lista de cada fecha | 5.3% (−29.8%) | 2.2% (−60.2%) |
| Turtle 0.20%, lista de hoy (sesgada) | 10.6% (−22.5%) | 9.2% (−34.8%) |
| Turtle 0.50%, lista de hoy (sesgada) | 17.4% (−25.8%) | 12.7% (−53.1%) |

La operación promedio sigue siendo positiva (+0.15R desde 2016, +0.16R desde 2000), pero en cartera no alcanza
para igualar al índice. Yahoo tiene precio para el 88.9% de los miembros desde 2016 y el 68.9% desde 2000.

### Pruebas anteriores, con cifras infladas

Antes medí el sistema sobre listas de acciones actuales. Las dejo como registro, **no como expectativa**:

| Universo | SPY | Turtle 0.20% | Turtle 0.50% |
|---|---|---|---|
| 780 acciones actuales, 2016–2026 | 15.9% | 10.0% | 12.9% |
| 780 acciones actuales, 2000–2026 | 8.3% | 10.8% | 13.7% |

En mi watchlist de 159 acciones, elegida sabiendo cuáles habían subido, daba 30.8% al año.

### Otras pruebas

Las dos primeras usan mi watchlist, así que sus rendimientos también están inflados.

- **Regla de salto de S1:** saltar toda la ruptura mejoró el Calmar en 2016–2022 y 2022–2026, pero el intervalo de la
  diferencia mensual (−0.28% a +0.74%) incluye el cero. No cambié la regla.
- **Riesgo por operación:** para no caer más de 20% (95% de las simulaciones, suponiendo 25% menos de retorno),
  el riesgo calculado fue 0.058% por operación, con una ganancia mediana cercana a 4% al año. Con la lista
  histórica es de esperar menos ganancia; falta recalcularlo.
- **Registro hacia adelante (señales anotadas, sin operar):** hasta el 25/12/2026 las señales tomadas promedian
  −0.65R, con 18% positivas. Es poco tiempo para concluir.

## Lo que probé y descarté

Meta-etiquetado y ML, filtros de régimen, sector y fuerza relativa, cortos, piramidación, optimización de parámetros
y combinaciones con otros sistemas. Ninguno mostró una mejora suficiente para cambiar las reglas.

## Límites

- Faltan precios de muchas empresas retiradas. Es probable que eso todavía favorezca a la Turtle.
- Un símbolo reutilizado puede traer precios de otra empresa.
- Todavía no hay operativa en paper.
- No se modelan los saltos de precio más allá del stop, impuestos ni comisiones mínimas por orden.
- Los datos vienen de Yahoo Finance y no se incluyen. Sin esos archivos, las pruebas no se reproducen tal cual.

## Ruta

1. Cerrar pendientes del análisis (en curso).
2. Ejecución en paper con IBKR (`ib_async`).
3. Replicar el backtest en QuantConnect Lean.
4. Universo histórico: composición por fecha hecha; faltan precios de acciones retiradas.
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
