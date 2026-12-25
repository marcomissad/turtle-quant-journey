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

![Turtle contra SPY desde 2001](docs/turtle_vs_spy.png)

*Gráfico con la lista de cada fecha, de 2001 al 23/10/2026. Por el periodo, sus cifras difieren un poco de las tablas.*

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

## Ficha de métricas

Lista de cada fecha, 2001 al 23/10/2026. Sharpe y Sortino con tasa libre de riesgo 0. (`turtle_sp500_metricas.py`)

| Métrica | SPY | Turtle 0.20% | Turtle 0.50% |
|---|---|---|---|
| Ganancia anual | 9.0% | 3.8% | 2.4% |
| Volatilidad anual | 19.0% | 13.1% | 17.4% |
| Varianza anual | 0.036 | 0.017 | 0.030 |
| Sharpe / Sortino | 0.55 / 0.78 | 0.35 / 0.48 | 0.22 / 0.31 |
| Calmar | 0.16 | 0.10 | 0.04 |
| Caída máxima | −55.2% | −39.2% | −60.2% |
| Índice Ulcer | 14.3 | 14.0 | 20.1 |
| Años bajo el máximo (racha mayor) | 4.9 | 5.5 | 6.3 |
| VaR 99% / CVaR 99% diario | −3.3% / −4.9% | −2.3% / −2.8% | −3.0% / −4.0% |
| Asimetría / curtosis en exceso diaria | 0.02 / 13.0 | −0.39 / 1.9 | −0.55 / 5.6 |
| Meses / años positivos | 64% / 81% | 55% / 65% | 55% / 65% |
| Beta / correlación con SPY | 1.00 / 1.00 | 0.48 / 0.70 | 0.63 / 0.69 |
| Alfa anual (CAPM) | 0.0% | −0.4% | −2.7% |

| Por operación | Turtle 0.20% | Turtle 0.50% |
|---|---|---|
| Operaciones tomadas | 6,436 | 3,366 |
| Ganadoras | 38% | 38% |
| Ganancia / pérdida media | +1.79R / −0.92R | +1.73R / −0.92R |
| Factor de beneficio | 1.20 | 1.14 |
| Esperanza (IC95) | 0.11R (0.03 a 0.20) | 0.08R (−0.01 a 0.17) |
| Mediana | −0.44R | −0.46R |
| Pérdidas seguidas, máximo | 52 | 47 |
| Esperanza sin el 5% mejor | −0.13R | −0.15R |

Monte Carlo (10,000 trayectorias de 10 años, bloques de 63 días):

| | SPY | Turtle 0.20% | Turtle 0.50% |
|---|---|---|---|
| Ganancia anual mediana | 9.2% | 3.8% | 2.6% |
| Probabilidad de caer más de 20% | 96% | 87% | 99% |
| Probabilidad de caer más de 40% | 33% | 13% | 49% |
| Probabilidad de perder en 10 años | 5% | 16% | 32% |
| Probabilidad de superar al SPY | — | 5% | 2% |

![Ganancia por año, volatilidad y caídas](docs/metricas_turtle.png)

## Variantes para intentar mejorarlo

Todas con la lista de cada fecha. Ganancia anual (caída máxima) desde 2001.

| Prueba | Resultado | SPY |
|---|---|---|
| Turtle solo en las 50 líderes del año, riesgo 0.50% | 2.9% (−43.0%) | 8.9% (−55.2%) |
| Turtle con 10 posiciones de 10% cada una | 1.8% (−65.6%) | 9.0% (−55.2%) |

- **Líderes:** elegidas cada enero por su subida de 12 meses. Frente a 200 selecciones al azar quedaron en el
  percentil 36 de Calmar y 28 de Sharpe; se exigía 95. (`turtle_sp500_lideres_test.py`)
- **10 posiciones:** el 88% del capital estuvo invertido en promedio, así que el dinero parado no explica el
  resultado. Ninguno de 500 órdenes de prioridad al azar superó al SPY. (`turtle_sp500_10pos_test.py`)

## Comparaciones sin reglas Turtle

| Sistema | Ganancia anual (caída máxima), 2001–2026 |
|---|---|
| SPY comprar y mantener | 9.0% (−55.2%) |
| Cruce EMA 50/200 en SPY | 7.6% (−36.3%) |
| Cruce EMA 50/200 en las 500 | 9.2% (−50.3%) |
| Las 500 a partes iguales | 12.1% (−56.1%) |

- El cruce en SPY cayó menos gracias a 2001–2013; desde 2014 ganó 7.1% contra 13.6%.
- Las filas con acciones individuales están infladas: en 2001 solo había precios para 210 de 500 empresas.
- Rotar cada mes a las 50 que más subieron el mes anterior dio 9.3%, menos que la mediana de 1,000 carteras al azar
  (10.1%). Se midió a fin de mes, hasta septiembre de 2026. (`turtle_sp500_rotacion_test.py`)

## Qué aprendí

- Una lista de acciones de hoy puede hacer que un sistema parezca ganador cuando no lo es.
- Caer menos y ganar más son objetivos distintos. Hay que elegir cuál se busca antes de probar.
- Probar muchas variantes hasta que una gane es fácil. Por eso fijo el criterio antes de mirar.

## También probé antes, con listas actuales

Meta-etiquetado y ML, filtros de régimen, sector y fuerza relativa, cortos, piramidación, optimización de parámetros
y combinaciones con otros sistemas. Ninguno mostró una mejora suficiente para cambiar las reglas.

## Límites

- Faltan precios de muchas empresas retiradas. Es probable que eso todavía favorezca a la Turtle.
- Un símbolo reutilizado puede traer precios de otra empresa.
- Todavía no hay operativa en paper.
- No se modelan los saltos de precio más allá del stop, impuestos ni comisiones mínimas por orden.
- Los datos vienen de Yahoo Finance y no se incluyen. Sin esos archivos, las pruebas no se reproducen tal cual.

## Ruta

1. Análisis en acciones del S&P 500: cerrado, no supera al índice.
2. Ejecución en paper con IBKR (`ib_async`).
3. Replicar el backtest en QuantConnect Lean.
4. Universo histórico: composición por fecha hecha; faltan precios de acciones retiradas.
5. Contexto con herramientas de IA, sin cambiar las reglas.

## Contenido

- `sistema/`: señales, gestión de salida, backtest, simulador de cartera y pruebas (`*_test.py`).
- `registro/`: señales anotadas día a día y su resultado.

## Sobre este proyecto

Es mi proyecto personal para aprender trading cuantitativo. Las preguntas, las reglas y las decisiones sobre qué
probar y qué descartar son mías.

```
pip install -r requirements.txt
```
