#!/usr/bin/env python3
"""
RRG (Relative Rotation Graph) cuantificado - Wall Street Radar
================================================================

Calcula JdK RS-Ratio y JdK RS-Momentum para:
  1) Los 11 ETFs SPDR sectoriales del S&P 500 vs SPY.
  2) Los 16 sectores tematicos personalizados de la watchlist de Marco
     (cada uno representado por una canasta equiponderada de sus
     tickers) vs SPY.

Vector de velocidad (agregado 28/08/2026, a pedido de Marco: "ser mas
precisos con los sectores para ver cuales estan cambiando y anticipar
entradas"). Hasta ahora el sistema solo miraba EN QUE cuadrante esta
cada sector hoy, y si cambio de cuadrante respecto de ayer (rollover,
via `append_quadrant_history`) -- eso confirma un cruce DESPUES de que
ya paso. Lo que pide la literatura estandar de RRG (StockCharts,
Optuma, etc.) para anticipar es la "heading"/"velocidad" del punto: la
direccion y magnitud del ultimo movimiento en el plano (rs_ratio,
rs_mom), no solo su posicion.
  - `velocidad`: magnitud del vector entre la ultima lectura y la
    anterior -- que tan rapido se esta moviendo el sector en el plano.
  - `rumbo_deg`: angulo del vector en grados (0=derecha/hacia mas
    RS-Ratio, 90=arriba/hacia mas momentum, 180=izquierda, -90=abajo).
  - `alerta_cruce`: proyecta el vector actual hacia adelante y calcula
    en cuantas ruedas (al ritmo del ultimo movimiento) cruzaria la
    linea de 100 que lo saca del cuadrante actual -- ej. un sector en
    LEADING con rs_mom cayendo rapido puede seguir tecnicamente en
    Leading hoy pero ya mostrar "cruzaria a WEAKENING en ~2 ruedas al
    ritmo actual", que es la anticipacion real que antes no existia.
    Es una proyeccion LINEAL simple (no un pronostico robusto) -- sirve
    como alerta temprana a vigilar, no como señal de entrada por si
    sola. Requiere Regla R4 y el resto del checklist igual que todo el
    sistema.

Aceleracion de fuerza relativa + Breadth (agregado 28/08/2026, a pedido
de Marco tras investigar "estrategias de rotacion de sectores para
anticipar cambios dia a dia" -- ver
`INVESTIGACION_MEJORAS_FILOSOFIA_20260828.md`). Dos señales adicionales,
construibles con los mismos precios que ya se descargan aca (a
diferencia de dark pool / options flow, que la investigacion identifico
como interesantes pero NO construibles sin un proveedor de datos pago
que no tenemos):

  1. ACELERACION (columnas `ret_20d`, `ret_60d`, `accel_rel`,
     `accel_clasif`): compara el retorno relativo a SPY de los ultimos
     20 dias contra el de los ultimos 60 dias. Si el spread de 20d es
     mayor al de 60d, el sector esta ACELERANDO su fuerza relativa --
     señal de anticipacion segun la literatura de rotacion sectorial
     (un sector puede seguir tecnicamente en Lagging/Improving en el
     RRG pero ya mostrar aceleracion antes de que el cuadrante cambie).
  2. BREADTH (columnas `breadth_pct`, `breadth_n`, `breadth_clasif`,
     solo para las 16 canastas tematicas de la watchlist -- los ETFs
     SPDR no tienen componentes individuales en este script): de los
     tickers de cada canasta, que % esta por encima de su SMA50. Un
     sector subiendo con >=60%% de sus componentes participando es
     rotacion "AMPLIA" (sostenible); con menos, es "ESTRECHA" (pocas
     acciones grandes arrastrando el promedio, mas vulnerable a
     revertir) -- distincion documentada en la literatura de sector
     rotation (breadth thrust) que hasta ahora el sistema no media
     porque cada canasta se trataba solo como un promedio, sin ver
     cuantos componentes individuales estaban realmente participando.

Ambas son señales de CONTEXTO/anticipacion, no de entrada -- siguen
exigiendo Regla R4 y el resto del checklist. Sin casos reales
validados todavia.

Uso:
    python3 rrg_sectores.py --outdir .

Salidas:
    rrg_spdr.png                gráfico de cuadrantes ETFs SPDR
    rrg_sectores_watchlist.png  gráfico de cuadrantes sectores personalizados
    rrg_spdr.csv                tabla numérica (RS-Ratio, RS-Momentum, cuadrante,
                                 velocidad, rumbo_deg, alerta_cruce, ret_20d,
                                 ret_60d, accel_rel, accel_clasif)
    rrg_sectores_watchlist.csv  (mismo + breadth_pct, breadth_n, breadth_clasif)

Requiere: yfinance, pandas, numpy, matplotlib
    pip install yfinance pandas numpy matplotlib --break-system-packages
"""

import argparse
import time
import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def _mercado_abierto_ahora():
    """Chequeo de horario regular (9:30-16:00) en hora de Nueva York, sin
    depender de la zona horaria de la maquina. Corregido 06/10/2026: antes
    asumia Lima = ET, lo que falla en horario de verano de EEUU."""
    ahora = datetime.now(ZoneInfo("America/New_York"))
    if ahora.weekday() >= 5:
        return False
    minutos = ahora.hour * 60 + ahora.minute
    return 9 * 60 + 30 <= minutos < 16 * 60


def _advertir_si_vela_de_hoy_sin_cerrar(price_df):
    """Avisa (sin bloquear) si la ultima fila de price_df es la de HOY y el
    mercado sigue abierto -- agregado 21/09/2026 a pedido de Marco, tras
    confirmar que yf.download() con velas diarias devuelve la barra de HOY
    como una vela VIVA (Close = precio actual, todavia moviendose) mientras
    el mercado esta abierto, no una vela ya cerrada. El resto del sistema
    (cuadrante RRG, rs_ratio, rs_momentum, alertas de cruce) esta diseñado
    asumiendo velas diarias ya cerradas -- una lectura corrida a media
    sesion es provisional y puede cambiar varias veces mas antes del cierre
    real (mismo fenomeno que ya se vio hoy con los hipos de datos de
    intraday_movers.py en los primeros minutos de sesion, aplicado aqui a
    la vela diaria completa en vez de solo el volumen)."""
    if price_df is None or price_df.empty:
        return
    try:
        ultima_fecha = pd.Timestamp(price_df.index.max()).date()
    except Exception:
        return
    if ultima_fecha == datetime.now(ZoneInfo("America/New_York")).date() and _mercado_abierto_ahora():
        print(
            "\n" + "=" * 78 +
            "\nAVISO: la vela de HOY todavia no cerro (mercado abierto ahora mismo).\n"
            "El cuadrante RRG, rs_ratio/rs_momentum y las alertas de cruce de esta\n"
            "corrida usan el precio ACTUAL de hoy, no un cierre real -- son una foto\n"
            "PROVISIONAL que puede seguir cambiando hasta las 16:00 ET. Para una\n"
            "lectura validada (la que alimenta Cartillas y Tesis semanales), corre\n"
            "este script de nuevo despues del cierre.\n" + "=" * 78 + "\n"
        )


BENCHMARK = "SPY"

SPDR_SECTORS = {
    "XLK": "Tecnologia",
    "XLF": "Financieras",
    "XLE": "Energia",
    "XLV": "Salud",
    "XLI": "Industriales",
    "XLY": "Consumo Discrecional",
    "XLP": "Consumo Basico",
    "XLU": "Utilities",
    "XLB": "Materiales",
    "XLC": "Comunicaciones",
    "XLRE": "Real Estate",
    # NUEVO 09/09/2026, a pedido de Marco tras comparar el sistema contra repos
    # de RRG en GitHub (BennyThadikaran/RRG-Lite, An0n1mity/RRGPy): IWM (ETF del
    # Russell 2000, small caps) contra SPY como indicador de CONTEXTO de apetito
    # de riesgo -- no es un sector mas, es una lectura de risk-on/risk-off del
    # mercado completo. Si IWM lidera a SPY = small caps liderando = apetito de
    # riesgo/expansion; si se atrasa = risk-off/flight-to-quality. Un ticker
    # extra, no un universo nuevo que mantener (se descarto construir un
    # scanner de RS Rating estilo IBD sobre todo el mercado de EE.UU. por
    # costo/beneficio, ver discusion 09/09/2026).
    "IWM": "Russell_2000 (contexto risk-on/off, no sector)",
}

# NUEVO 12/09/2026, a pedido de Marco tras revisar un documento sobre
# rotacion sectorial por ciclo economico (Fidelity 4 fases, Investment
# Clock de RLAM): clasificacion Ciclico/Defensivo por cada SPDR sectorial,
# usando la MISMA tabla que trajo Marco (no una clasificacion propia
# inventada) -- Fidelity ubica a Consumo Discrecional/Industriales/Real
# Estate/Financieras como lideres de "Recuperacion Temprana" (ciclico),
# Tecnologia/Comunicaciones/Industriales como lideres de "Expansion"
# (ciclico/growth), Energia/Materiales como lideres de "Ciclo Tardio" via
# poder de fijar precios de commodities (ciclico, mecanismo distinto:
# inflacion, no defensividad), y Salud/Consumo Basico/Utilities como los
# UNICOS que aparecen como lideres tanto en "Ciclo Tardio" COMO en
# "Recesion" en la tabla de Marco -- ese doble liderazgo en fases opuestas
# es la firma clasica de un sector defensivo real. Coincide con la
# clasificacion estandar de la industria (Fidelity Sector Investing).
SPDR_CICLO = {
    "XLY": "Ciclico",     # Consumo Discrecional -- lider Recuperacion Temprana
    "XLI": "Ciclico",     # Industriales -- lider en 2 fases (Temprana + Expansion)
    "XLRE": "Ciclico",    # Real Estate -- lider Recuperacion Temprana
    "XLF": "Ciclico",     # Financieras -- lider Recuperacion Temprana
    "XLK": "Ciclico",     # Tecnologia -- lider Expansion
    "XLC": "Ciclico",     # Comunicaciones -- lider Expansion
    "XLE": "Ciclico",     # Energia -- lider Ciclo Tardio (via precios commodity)
    "XLB": "Ciclico",     # Materiales -- lider Ciclo Tardio (via precios commodity)
    "XLV": "Defensivo",   # Salud -- lider en Ciclo Tardio Y Recesion (firma defensiva)
    "XLP": "Defensivo",   # Consumo Basico -- lider en Ciclo Tardio Y Recesion (firma defensiva)
    "XLU": "Defensivo",   # Utilities -- lider Recesion
}

WATCHLIST_SECTORS = {
    # 31/08/2026: reagrupacion corregida tras investigar GICS + metodologia RRG
    # (StockCharts ChartSchool) y validar con correlacion real de retornos 1y:
    #   - CDNS: sacado de Software_SaaS_Vertical (antes Software_Empresarial_Defensivo), movido aqui.
    #     Correlacion con semis (TSM 0.40, NVDA 0.38) > con el grupo defensivo
    #     del que salio (WDAY 0.25, PAYX 0.23) -- coherente con que Cadence
    #     vende herramientas EDA, ligadas al ciclo de inversion de semis.
    "Semiconductores": ["ARM", "NVDA", "AMD", "INTC", "AVGO", "MRVL", "MU", "TSM", "QCOM", "ON",
                          "ASML", "LRCX", "AMAT", "TXN", "NXPI", "INDI", "CDNS",
                          # 05/10/2026 (a pedido de Marco): KLAC, ONTO, COHU, FORM, AEHR estaban
                          # en la watchlist pero sin sector (salian NaN en adx_scanner). Yahoo Finance
                          # y TradingView los clasifican como Semiconductor Equipment & Materials,
                          # mismo grupo que LRCX/AMAT/ASML. Sin validar correlacion real 1y todavia.
                          "KLAC", "ONTO", "COHU", "FORM", "AEHR"],
    # PSTG actualizado 12/09/2026: NO esta delistado -- Pure Storage se
    # renombro a "Everpure, Inc." el 23/02/2026 y paso de NASDAQ:PSTG a
    # NYSE:P (mismo papel, mismo negocio, solo cambio de ticker/nombre).
    # Confirmado via WebSearch tras el error "possibly delisted" de
    # yfinance tomado por vsa_scanner.py -- yfinance simplemente no
    # reconoce el ticker viejo. dip_scanner_fast.py todavia tiene "PSTG"
    # en su set `delisted` -- corregir ahi tambien si vuelve a dar error.
    "Almacenamiento_Memoria": ["WDC", "SNDK", "STX", "P"],
    # CSCO: sacado de Software_Cloud_Datos (antes Software_BigData_AI_Ent), movido aqui. GICS lo clasifica
    # como "Communications Equipment" (hardware de red), no software. Su
    # correlacion con el grupo de software de datos era casi nula/negativa
    # (SNOW 0.02, NOW 0.03, CRM -0.06) vs. fuerte con este grupo (ANET 0.46,
    # ALAB 0.31, CIEN 0.30) -- era la clasificacion mas ruidosa del sistema.
    # JNPR sacado 12/09/2026: delisted -- HPE completo la adquisicion de Juniper
    # Networks en 2026, el ticker ya no cotiza de forma independiente. Confirmado
    # via vsa_scanner.py (yfinance "possibly delisted") y ya estaba en el set
    # `delisted` de dip_scanner_fast.py.
    # POET agregado 05/10/2026 (a pedido de Marco): fotonica / interposer optico,
    # sin sector antes. Yahoo/TradingView lo ponen en Semiconductores, pero su negocio
    # (integracion fotonica para transceivers) es el de AAOI/LITE/COHR. Sin validar
    # correlacion real 1y todavia.
    "Redes_Opticas": ["CIEN", "COHR", "AAOI", "ANET", "CRDO", "ALAB", "LITE", "FN", "CSCO", "POET"],
    # VRT se movio de aqui a "Shovel_Sellers_Power_Cooling" el 01/09/2026 --
    # correlacion real 1y con este grupo era solo 0.36 promedio (SMCI 0.38,
    # NBIS 0.46, CRWV 0.50, PLTR 0.13, DELL 0.31, HPE 0.37) vs. 0.67 con el
    # grupo de power/cooling (NVT/PWR/GEV/ETN) -- mismo criterio de este
    # archivo, no duplicar un ticker en dos grupos cuando correlaciona mejor
    # en otro lado.
    "Infra_AI_Datacenters": ["SMCI", "NBIS", "CRWV", "PLTR", "DELL", "HPE"],
    "Computacion_Cuantica": ["IONQ", "RGTI", "QBTS"],
    "Cripto_Fintech": ["COIN", "RIOT", "MARA", "HOOD", "IREN", "MSTR", "SOFI", "AFRM", "CLSK"],
    # OKTA agregado 05/10/2026 (a pedido de Marco): identidad y acceso (Yahoo: Software -
    # Infrastructure; TradingView: Packaged Software). Se agrupa con seguridad por
    # modelo de negocio. Sin validar correlacion real 1y todavia.
    "Ciberseguridad": ["PANW", "CRWD", "FTNT", "ZS", "NET", "S", "OKTA"],
    # IBM se queda: se investigo si tambien deberia salir (hibrido hardware/
    # consultoria/software segun GICS), pero la correlacion real lo contradice
    # -- IBM correlaciona MAS con NOW (0.46) y CRM (0.41) que CSCO con este
    # mismo grupo antes de moverlo (0.20-0.03). Evidencia > narrativa aqui.
    #
    # Renombrado 31/08/2026 (a pedido de Marco): "Software_BigData_AI_Ent" era
    # una mezcla de buzzwords sin criterio claro. Nuevo nombre describe lo que
    # realmente comparten: software cloud-native de datos/aplicaciones
    # empresariales. rrg_quadrant_history.csv migrado (64 filas) para no
    # perder el historial de cuadrantes acumulado bajo el nombre viejo.
    # ACN agregado 01/10/2026, a pedido de Marco tras el gap de +17-19% en
    # resultados Q4 FY2026 (EPS $3.29 vs $3.19 esp., ingresos $18.68B +6.2%
    # YoY, book-to-bill 1.2x) + partnership de seguridad en IA con Anthropic
    # ($1B+ de cada lado). Se agrupa junto a IBM por el mismo criterio ya
    # documentado arriba para IBM: modelo de negocio hibrido hardware/
    # consultoria/software con fuerte empuje de IA empresarial -- mismo perfil
    # que NOW/CRM (software+servicios enterprise). Pendiente: validar
    # correlacion real de retornos 1y contra el resto del grupo en la proxima
    # revision (mismo estandar que el resto de este dict).
    "Software_Cloud_Datos": ["DDOG", "SNOW", "NOW", "CRM", "MDB", "IBM", "ACN"],
    # TSLA: antes duplicado en Megacap_Tech Y Automotriz_EV -- distorsionaba
    # el promedio de ambos grupos. Correlacion real es ambigua (GOOGL 0.39 ~
    # RIVN 0.38, genuino hibrido), pero un ticker no deberia contarse dos
    # veces en el mismo RRG; se deja solo en Megacap_Tech.
    # NFLX agregado 29/09/2026, a pedido de Marco. Va en Megacap_Tech (no se
    # crea grupo propio para un solo ticker): large-cap de consumo/tech,
    # correlacion esperada con META/GOOGL por streaming y publicidad. Sin
    # validar correlacion real de retornos 1y todavia -- mismo pendiente que
    # AGX/APP/UBER/MRK/BNTX cuando se agregaron.
    "Megacap_Tech": ["META", "MSFT", "AAPL", "GOOGL", "AMZN", "TSLA", "BABA", "NFLX"],
    "Automotriz_EV": ["RIVN", "LCID", "LI", "NIO", "GM", "F"],
    # NVAX, OSCR, TXG agregados 11/09/2026, a pedido de Marco tras el catalizador
    # de rotacion sectorial defensiva hacia Salud (Morningstar, ver
    # WSR_CIERRE_20260911.md Seccion 4bis) que impulso a MRNA +5.38-8.5% junto
    # con estos 3 el mismo dia. NVAX (vacunas, mismo perfil que MRNA) y OSCR
    # (aseguradora de salud, mismo perfil que UNH/HUM) encajan limpio por
    # modelo de negocio y se quedan en Salud_Farma.
    # MRK y BNTX agregados 17/09/2026, a pedido de Marco tras el catalizador de
    # la vacuna oncologica individualizada de Moderna+Merck (V940/mRNA-4157,
    # "intismeran autogene", combinada con Keytruda) -- resultado Fase 3
    # positivo en melanoma anunciado 19/08/2026 (MRNA +150-177% ese dia, MRK
    # +12%). BNTX sube por "read-across" del mismo catalizador (su propio
    # programa de vacuna oncologica no tiene datos hasta 2027 como minimo, y
    # el 17/09 tenia noticia propia NEGATIVA -- fin de un estudio de vacuna
    # colorrectal + recorte de guia 2026 -- asi que no es una historia limpia
    # como MRNA/MRK). NVAX se queda donde estaba: confirmado que NO tiene
    # programa de vacuna oncologica, su movimiento es beta de sector, no
    # catalizador propio (ver Reporte_Apertura_17092026.md). MRK encaja
    # limpio por modelo de negocio (farma grande diversificada, mismo perfil
    # que LLY/JNJ/PFE). BNTX igual que MRNA (biotech de vacunas mRNA puro).
    # Pendiente: validar correlacion real de retornos 1y de los 2 contra el
    # resto del grupo en la proxima revision (mismo estandar que el resto de
    # este dict) -- se agregan ahora por criterio de negocio/tema, sin ese
    # paso todavia, igual que se hizo con AGX y APP/UBER.
    "Salud_Farma": ["UNH", "LLY", "JNJ", "MRNA", "HUM", "HIMS", "NVO", "PFE",
                     "NVAX", "OSCR", "MRK", "BNTX",
                     # BIIB agregado 23/10/2026, a pedido de Marco: ruptura S1/S2 del 22/10 (cierre 253.84
                     # sobre 244.65), #27 semana / #52 ano del S&P 500. Reporta resultados 28/10 antes de
                     # la apertura. Sin validar correlacion real 1y con el grupo todavia.
                     "BIIB"],
    # NUEVO 15/09/2026, a pedido de Marco: TXG (10x Genomics, herramientas de
    # secuenciacion genomica) ya se habia marcado como "el caso mas dudoso"
    # de Salud_Farma al agregarse el 11/09 -- negocio de equipos/instrumentos
    # de laboratorio, no farma/biotech/aseguradora, con drivers de demanda
    # distintos (capex de investigacion, no aprobaciones de la FDA ni
    # reembolsos). El 15/09 el adx_scanner mostro el sintoma concreto: TXG
    # con tendencia fuerte alcista y fortaleciendose (ADX 44.3) mientras
    # Salud_Farma completo marcaba alerta_sectorial=True (Weakening) -- la
    # etiqueta no reflejaba el comportamiento real del ticker. Se separa
    # junto con ISRG y GEHC, que por modelo de negocio (equipos/dispositivos
    # medicos, no farma ni aseguradora) encajan mejor aqui que en Salud_Farma
    # -- ISRG antes vivia en Salud_Farma (ver nota en Robotica_Automatizacion
    # mas abajo, actualizada), GEHC tambien. Grupo chico (3 tickers) a
    # proposito -- se agranda si en el futuro se suman mas nombres de
    # herramientas/equipos de salud (ej. otros de secuenciacion genomica).
    # Pendiente: validar correlacion real de retornos 1y entre los 3 (mismo
    # estandar que el resto de este dict) en la proxima revision.
    # ILMN agregado 17/09/2026, a pedido de Marco: es exactamente el caso que
    # la nota del 15/09 ya anticipaba ("se agranda si en el futuro se suman
    # mas nombres de herramientas/equipos de salud, ej. otros de secuenciacion
    # genomica"). Encaja aqui por el mismo motivo que TXG -- Illumina vende
    # los secuenciadores (NovaSeq) que hacen falta para fabricar cada dosis
    # individualizada de vacuna neoantigeno (contexto: catalizador oncologico
    # mRNA de MRNA/MRK, ver nota nueva en Salud_Farma) -- es el nombre
    # "picks and shovels" del tema, no depende de que gane un solo laboratorio.
    # Pendiente: validar correlacion real de retornos 1y contra TXG/ISRG/GEHC
    # en la proxima revision (mismo estandar del resto de este dict).
    "Salud_Equipos_Herramientas": ["TXG", "ISRG", "GEHC", "ILMN"],
    "Aeroespacial_Defensa": ["RKLB", "ASTS", "RDW", "SPCE", "LMT", "NOC", "LUNR"],
    "Mineria_Metales": ["BVN", "NEM", "GDX", "WPM", "FCX"],
    "Energia_Nuclear_Power": ["CEG", "BE", "VST", "TLN", "NRG", "OKLO", "SMR"],
    # ROP y ADSK se quedan: tambien se sospechaba que no encajaban, pero
    # correlacionan ~0.6 con ADP/PAYX/WDAY (software vertical real) y ADSK
    # tiene correlacion ~0 con NVDA (0.015) -- no son cíclicos de semis.
    # Renombrado 31/08/2026 (a pedido de Marco): "Software_Empresarial_Defensivo"
    # era ambiguo (¿defensivo de qué?). Nuevo nombre describe el criterio real:
    # software vertical/SaaS de nicho (RRHH, contabilidad, diseño, PLM).
    # rrg_quadrant_history.csv migrado (64 filas) para no perder el historial.
    "Software_SaaS_Vertical": ["INTU", "ADP", "PAYX", "WDAY", "ADSK", "ROP"],
    "Otros": ["BB", "BBY", "URI"],
    "Energia_Petroleo_Gas": ["XOM", "CVX", "COP", "OXY", "SLB", "PSX", "MPC", "APA"],
    # NUEVO 11/09/2026, a pedido de Marco tras ver un heatmap del Russell
    # 2000 con el cluster completo de "Residential Construction" en verde
    # parejo y fuerte (IBP +10.25%, DFH +5.32%, BZH +7.20%, etc. -- 11
    # nombres, ninguno en rojo). Homebuilders es de los sectores mas
    # sensibles a tasas hipotecarias que existen -- funciona como
    # termometro en vivo de si el mercado le esta creyendo al pivot de la
    # Fed (tesis macro documentada en Revision_Tesis_Fundamental_Macro_
    # 20260911.md, Seccion 0). Se descarto usar solo un ETF proxy (ITB) --
    # Marco prefirio agregar los "majors" del sector directamente porque
    # podrian volverse oportunidad de entrada por si mismos, no solo
    # senal de contexto. DHI/LEN/PHM/NVR = los 4 homebuilders mas grandes/
    # liquidos por capitalizacion (a diferencia de los micro-caps del
    # Russell 2000 en la imagen, como GRBK/HOV/LGIH, que no son operables
    # con el mismo volumen/liquidez). Pendiente: correr scanners tecnicos
    # (composite_rating, vcp, rs_line) sobre estos 4 para tener primera
    # lectura de fuerza relativa antes de considerar entrada.
    "Construccion_Residencial_Vivienda": ["DHI", "LEN", "PHM", "NVR"],
    # NUEVO 31/08/2026, a pedido de Marco: "hay algo que capture sectores en
    # auge como robotica/humanoides antes de que exploten?" -- el sistema no
    # tenia NINGUN bucket de robotica, era un hueco real. Investigacion:
    # teoria "picks and shovels" (invertir en proveedores de componentes, no
    # en el fabricante final -- menos riesgo que apostar a quien gana la
    # carrera de humanoides) + framework de S-curve (en fase temprana de un
    # tema, los proveedores de hardware/infra capturan valor primero).
    # Universo de partida: holdings de ETFs BOTZ/ROBO/IRBO + articulos sobre
    # cuello de botella real de la cadena de suministro humanoide (harmonic
    # drives / engranajes de articulaciones, con lead times de 6+ meses).
    # Validado con correlacion real de retornos 1y antes de confirmar (mismo
    # metodo que el resto de este dict): candidatos descartados por
    # correlacionar MEJOR con un grupo ya existente que entre si --
    # ALGM (Allegro, sensores) correlaciona 0.76 con Semiconductores vs 0.63
    # con el grupo robotica -- se deja fuera (candidato para Semiconductores
    # en el futuro, no agregado aun). AVAV (AeroVironment, dronesd/defensa)
    # correlaciona 0.56 con Aeroespacial_Defensa vs 0.41 aqui -- mismo caso.
    # PATH (UiPath) descartado por correlacion baja con TODO (0.09-0.24) --
    # es automatizacion de SOFTWARE (RPA), negocio distinto a robotica de
    # hardware, no pertenece al tema. ISRG ya vive en Salud_Equipos_Herramientas
    # (correlaciona mejor ahi -- 0.23 con el grupo salud viejo -- que en
    # robotica, 0.11; grupo renombrado/separado el 15/09/2026) -- no se
    # duplica.
    # Quedan 9 tickers con correlacion de grupo 0.38-0.68 (todos "picks and
    # shovels" de la cadena de robotica, no marcas finales de robots):
    # NOVT/RRX/ALNT/PH = motion control y mecanica (motores, actuadores,
    # hidraulica); AMBA/CGNX/OUST = vision/sensores (chips de vision, maquina
    # vision, lidar); MP = tierras raras (imanes de los motores); SYM =
    # unico "robot completo" del grupo (almacenes automatizados, Symbotic).
    "Robotica_Automatizacion": ["NOVT", "RRX", "ALNT", "PH", "AMBA", "OUST", "CGNX", "MP", "SYM"],
    # NUEVO 02/09/2026: PATH (UiPath) se habia descartado de Robotica_
    # Automatizacion el 31/08 por baja correlacion (0.09-0.24, es RPA de
    # software, no hardware). A pedido de Marco se valido una canasta
    # propia con sus pares publicos mas cercanos (PEGA, APPN) -- correlacion
    # de retornos 1y: PATH-PEGA 0.488, PATH-APPN 0.466, PEGA-APPN 0.537,
    # todas por encima del umbral (~0.35-0.4) usado en el resto del dict.
    "Automatizacion_Software_RPA": ["PATH", "PEGA", "APPN"],
    # NUEVO 01/09/2026, a pedido de Marco tras investigar que commodity/sector
    # tiene ventaja estacional real en septiembre (post caso "cacao en agosto"
    # de Bruno Chang). Oro: descartado, cae en 8 de los ultimos 10 septiembres
    # (senales mixtas de la Fed sobre tasas). Plata: evidencia insuficiente/
    # inconsistente, no se agrega. Petroleo (commodity puro): sin ventaja
    # direccional clara en septiembre (mes de MENOR volatilidad del año para
    # WTI) -- por eso NO se agrega un ticker de crudo aqui, el tailwind de
    # petroleo ya esta cubierto por Energia_Petroleo_Gas (equities, no
    # commodity). Gas natural: unico con evidencia concreta y con driver
    # fundamental real (no solo coincidencia de calendario) -- temporada de
    # huracanes del Atlantico (jun-nov, pico en septiembre) amenaza
    # recurrentemente produccion del Golfo de Mexico (ej. huracan Ida 2021
    # cerro 96% produccion crudo / 94% gas natural en esa zona) + arranca
    # llenado de inventarios pre-invierno. Ventana documentada: comprar 2-sep,
    # vender 20-oct, retorno acumulado +56.09% en los ultimos 10 años.
    # UNG = ETF de gas natural (proxy tradeable, no requiere operar futuros
    # directamente). Grupo de 1 solo ticker -- igual que "Otros" tiene pocos,
    # el RRG lo trata igual (RS vs SPY), simplemente no hay promedio de grupo.
    "Estacional_Gas_Natural": ["UNG"],
    # NUEVO 01/09/2026, a pedido de Marco tras subir una nota (Reuters via
    # post) sobre "shovel sellers" de power/cooling para data centers de IA
    # -- la idea "picks and shovels": en vez de apostar a que chip/nube gana,
    # invertir en los proveedores de infraestructura fisica que le venden a
    # TODOS por igual. Los nombres que menciona la nota original (Delta
    # Electronics TWSE, Hainan Jinpan SSE, HD Hyundai KRX) no cotizan en
    # bolsas de EE.UU. de forma accesible -- se investigaron equivalentes
    # tradeables del mismo tema real (power delivery + liquid cooling para
    # data centers), validados con correlacion real de retornos 1y antes de
    # agregar (mismo metodo que el resto de este dict):
    #   NVT (nVent Electric, liquid cooling/PDUs), PWR (Quanta Services,
    #   construccion de infraestructura electrica/grid), GEV (GE Vernova,
    #   turbinas/transformadores/generacion), ETN (Eaton, power+thermal
    #   combinado tras comprar Boyd Thermal), VRT (Vertiv, ecosistema
    #   power+cooling completo, co-diseña con Nvidia) -- correlacion cruzada
    #   0.61-0.75 entre ellos, y solo 0.29-0.45 con SMCI/DELL/PLTR (grupo
    #   Infra_AI_Datacenters), confirmando que es un tema distinto real, no
    #   una duplicacion. RS Rating al agregarlos (vcp_scanner): NVT 90, PWR
    #   81, GEV 72, VRT 63, ETN 54 -- NVT y PWR son los mas fuertes
    #   tecnicamente del grupo a esta fecha.
    # AGX (Argan Inc) agregado 11/09/2026, a pedido de Marco tras detectarlo
    # en un heatmap del Russell 2000 (+4.70% ese dia, uno de los movimientos
    # mas fuertes del mercado). Argan es una EPC (engineering-procurement-
    # construction) que construye plantas de generacion electrica a gas --
    # mismo rol de "picks and shovels" de power delivery para el cuello de
    # botella energetico de datacenters de IA que el resto de este grupo
    # (NVT/PWR/GEV/ETN/VRT). Pendiente: validar correlacion real de retornos
    # 1y contra el resto del grupo en la proxima revision (mismo estandar
    # que el resto de este dict), se agrega ahora por criterio de negocio.
    "Shovel_Sellers_Power_Cooling": ["NVT", "PWR", "GEV", "ETN", "VRT", "AGX"],
    # NUEVO 02/09/2026, a pedido de Marco tras revisar el informe
    # "Marco_Seleccion_Acciones_Patrick_1.docx" (cartera buy-and-hold de tesis IA):
    # APP (AppLovin, adtech/software publicitario con motor de recomendacion AXON) y
    # UBER (movilidad/logistica, plataforma de dos lados) no estaban en NINGUN grupo de
    # la watchlist. A diferencia del resto de este dict, se agregan SIN el proceso
    # completo de validacion por correlacion 1y (no hay grupo tematico existente al que
    # pertenezcan con claridad -- adtech y movilidad no tienen bucket propio todavia) --
    # quedan como grupo de 2 solo para tener cobertura de RRG/scanners mientras se
    # decide si ameritan sus propios buckets o se buscan companeros de tema reales
    # (ej. TTD/MGNI para APP via adtech; LYFT/DASH para UBER via plataformas). Ver
    # METODOLOGIA_BUY_AND_HOLD_PENDIENTE.md para el contexto completo del origen.
    "Nuevos_Sin_Clasificar_20260902": ["APP", "UBER"],
}

# NUEVO 12/09/2026, a pedido de Marco -- misma logica de SPDR_CICLO pero
# aplicada a los grupos tematicos propios (mas granular/mas ruidoso que
# los SPDR estandar). "Neutral" se usa explicitamente cuando el grupo
# mezcla nombres genuinamente defensivos con nombres genuinamente ciclicos
# -- mismo criterio de honestidad que ya se aplica en el resto de este
# archivo (ej. la nota sobre Salud_Farma mezclando UNH/JNJ/PFE defensivos
# clasicos con MRNA/HIMS/NVAX/OSCR/TXG growth-especulativo, ver
# WSR_CIERRE_20260911.md Seccion 4bis) -- forzar un solo tag a un grupo
# mixto seria menos honesto que declararlo Neutral. Pendiente: si algun
# grupo Neutral empieza a importar para una decision concreta, separarlo
# en 2 subgrupos en vez de dejarlo mixto (mismo criterio de todo el
# archivo: no duplicar/forzar cuando la evidencia dice que son 2 cosas).
WATCHLIST_CICLO = {
    "Semiconductores": "Ciclico",
    "Almacenamiento_Memoria": "Ciclico",
    "Redes_Opticas": "Ciclico",
    "Infra_AI_Datacenters": "Ciclico",
    "Computacion_Cuantica": "Ciclico",
    "Cripto_Fintech": "Ciclico",
    "Ciberseguridad": "Ciclico",
    "Software_Cloud_Datos": "Ciclico",
    "Megacap_Tech": "Neutral",     # mezcla AAPL/MSFT (cashflow estable) con TSLA/AMZN (discrecional ciclico)
    "Automotriz_EV": "Ciclico",
    "Salud_Farma": "Neutral",      # mezcla UNH/JNJ/PFE (defensivo clasico) con MRNA/HIMS/NVAX/OSCR (growth-especulativo)
    "Salud_Equipos_Herramientas": "Neutral",  # NUEVO 15/09/2026: TXG/GEHC/ISRG, equipos/instrumentos de salud (no farma ni aseguradora) -- growth de calidad (ISRG) mezclado con mas especulativo (TXG)
    "Aeroespacial_Defensa": "Neutral",  # mezcla LMT/NOC (defensa, gasto gubernamental estable) con RKLB/ASTS/SPCE/LUNR (especulativo)
    "Mineria_Metales": "Ciclico",
    "Energia_Nuclear_Power": "Neutral",  # mezcla CEG/VST/NRG/TLN (utility estable) con OKLO/SMR (pre-revenue especulativo)
    "Software_SaaS_Vertical": "Neutral",  # mezcla ADP/PAYX/INTU (demanda inelastica) con WDAY/ADSK/ROP (growth ciclico)
    "Otros": "Ciclico",
    "Energia_Petroleo_Gas": "Ciclico",
    "Robotica_Automatizacion": "Ciclico",
    "Automatizacion_Software_RPA": "Ciclico",
    "Estacional_Gas_Natural": "Ciclico",
    "Shovel_Sellers_Power_Cooling": "Ciclico",
    "Nuevos_Sin_Clasificar_20260902": "Ciclico",
    "Construccion_Residencial_Vivienda": "Ciclico",
}

RRG_WINDOW = 10
TAIL_LENGTH = 8
LOOKBACK_DAYS = 140
QUADRANT_HISTORY_FILE = "rrg_quadrant_history.csv"
PRICE_CACHE_FILE = "rrg_price_cache.csv"
FETCH_LOG_FILE = "rrg_fetch_log.csv"

QUADRANT_COLORS = {
    "Leading": "#2e7d32",
    "Weakening": "#f9a825",
    "Lagging": "#c62828",
    "Improving": "#1565c0",
}


def _load_price_cache(path=PRICE_CACHE_FILE):
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df
    except Exception:
        return pd.DataFrame()


def _save_price_cache(df, path=PRICE_CACHE_FILE):
    df.to_csv(path)


def _load_fetch_log(path=FETCH_LOG_FILE):
    p = Path(path)
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p)
        return dict(zip(df["ticker"], df["fecha"]))
    except Exception:
        return {}


def _save_fetch_log(log_dict, path=FETCH_LOG_FILE):
    pd.DataFrame({"ticker": list(log_dict.keys()), "fecha": list(log_dict.values())}).to_csv(path, index=False)


MAX_REINTENTOS_LOTE = 3   # NUEVO 26/09/2026 (ver nota mas abajo)
ESPERA_ENTRE_REINTENTOS_SEG = 25


def download_prices(tickers, lookback_days=LOOKBACK_DAYS, chunk_size=20, use_cache=True,
                     cache_path=PRICE_CACHE_FILE, fetch_log_path=FETCH_LOG_FILE):
    # yf.download() trata "end" como EXCLUSIVO (trae datos hasta ANTES de esa
    # fecha, sin incluirla). Si "end" es hoy, la barra de HOY queda fuera aunque
    # el mercado ya haya cerrado -- por eso el resumen quedaba fechado "ayer".
    # Se suma 1 dia para que la barra de la fecha actual si quede incluida.
    now = datetime.now()
    end = now + timedelta(days=1)
    start = now - timedelta(days=int(lookback_days * 1.6))
    today_str = now.strftime("%Y-%m-%d")
    tickers = list(dict.fromkeys(tickers))

    # CACHE INCREMENTAL EN DISCO: una descarga de ~130 tickers de una sola vez
    # (o incluso en lotes) puede demorar mas que el tiempo disponible por
    # corrida en este entorno. En vez de perder todo el progreso si se corta a
    # la mitad, cada lote se guarda en `rrg_price_cache.csv` apenas se baja, y
    # se marca en `rrg_fetch_log.csv` que ese ticker ya se intento hoy.
    # OJO: no se puede usar "el ticker ya tiene una fila de HOY en el precio"
    # como criterio de frescura, porque en premarket (antes de que abra el
    # mercado) yfinance todavia no tiene la barra diaria de hoy para NADIE --
    # eso hacia que el cache pareciera vacio y se re-descargara todo de cero
    # en cada corrida. Por eso se usa un log aparte de "ultimo intento".
    cache = _load_price_cache(cache_path) if use_cache else pd.DataFrame()
    fetch_log = _load_fetch_log(fetch_log_path) if use_cache else {}
    today_ts = pd.Timestamp(today_str)
    # BUG CORREGIDO (24/07/2026, ver WSR_AUDITORIA_CIERRE_20260724.md): antes,
    # "already_fresh" solo chequeaba que fetch_log dijera "intentado hoy", sin
    # verificar que el cache tuviera de verdad la barra de HOY. Una corrida
    # premarket (antes del open) marca el ticker como "intentado hoy" pero el
    # cache que guarda solo llega hasta el cierre de AYER (yfinance no tiene la
    # barra de hoy todavia). Una segunda corrida el mismo dia DESPUES del
    # cierre confiaba ciegamente en ese "ya intentado" y nunca volvia a pedir
    # el dato real de cierre de hoy -- el RRG quedaba fechado "ayer" sin ningun
    # aviso. Ahora se exige ADEMAS que la ultima fecha cacheada para ese
    # ticker sea >= hoy, no solo que se haya "intentado".
    already_fresh = set()
    for t in tickers:
        if fetch_log.get(t) != today_str or t not in cache.columns:
            continue
        col = cache[t].dropna()
        if not col.empty and col.index.max() >= today_ts:
            already_fresh.add(t)

    pending = [t for t in tickers if t not in already_fresh]
    if already_fresh:
        print(f"  {len(already_fresh)} tickers ya intentados hoy ({today_str}), "
              f"faltan {len(pending)}...", flush=True)

    n_chunks = (len(pending) + chunk_size - 1) // chunk_size if pending else 0
    for i in range(0, len(pending), chunk_size):
        batch = pending[i:i + chunk_size]
        chunk_num = i // chunk_size + 1
        print(f"  Lote {chunk_num}/{n_chunks} ({len(batch)} tickers)...", flush=True)

        # REINTENTO CON ESPERA (26/09/2026, detectado por Marco: una corrida de
        # validar_confluencia_rrg_multiplazo.py fallo con los 151 tickers de
        # los 8 lotes reportando "Failed downloads" al mismo tiempo -- ese
        # patron (TODO el lote entero fallando, no un ticker suelto) es
        # rate-limiting/bloqueo temporal de Yahoo, no datos realmente
        # faltantes (un ticker delistado individual no tira TODO el lote
        # junto). Antes, un lote entero fallido se pasaba por alto en
        # silencio y el script seguia con lo que ya tuviera en cache -- sin
        # avisar que la corrida en realidad no bajo nada nuevo. Ahora
        # reintenta hasta MAX_REINTENTOS_LOTE veces con espera antes de
        # rendirse, y si aun asi falla, lo dice explicitamente (no lo deja
        # pasar como si fuera silencio normal).
        batch_closes = {}
        for intento in range(1, MAX_REINTENTOS_LOTE + 1):
            try:
                raw = yf.download(
                    batch,
                    start=start.strftime("%Y-%m-%d"),
                    end=end.strftime("%Y-%m-%d"),
                    progress=False,
                    auto_adjust=True,
                    group_by="ticker",
                    threads=True,
                )
            except Exception as e:
                print(f"    Lote {chunk_num} fallo (intento {intento}/{MAX_REINTENTOS_LOTE}): {e}", flush=True)
                raw = None

            if raw is not None:
                if len(batch) == 1:
                    try:
                        batch_closes[batch[0]] = raw["Close"]
                    except Exception:
                        pass
                else:
                    for t in batch:
                        try:
                            batch_closes[t] = raw[t]["Close"]
                        except Exception:
                            pass

            if batch_closes or intento == MAX_REINTENTOS_LOTE:
                break
            print(f"    Lote {chunk_num}: 0/{len(batch)} tickers con datos en el intento {intento} "
                  f"(probable bloqueo/rate-limit temporal de Yahoo, no tickers delistados de verdad -- "
                  f"un delisting real no tumba el lote ENTERO) -- esperando {ESPERA_ENTRE_REINTENTOS_SEG}s "
                  f"y reintentando...", flush=True)
            time.sleep(ESPERA_ENTRE_REINTENTOS_SEG)

        if not batch_closes:
            print(f"    Lote {chunk_num}: SIN DATOS tras {MAX_REINTENTOS_LOTE} intentos -- Yahoo probablemente "
                  f"sigue bloqueando. Este lote queda afuera de esta corrida (se sigue usando lo que haya "
                  f"en cache, si existe) -- probar de nuevo mas tarde.", flush=True)

        if batch_closes:
            batch_df = pd.DataFrame(batch_closes)
            cache = batch_df if cache.empty else cache.combine_first(batch_df)
            # combine_first no sobreescribe columnas nuevas del lado derecho si
            # el indice no coincide del todo -- reindexar union de fechas.
            cache = cache.reindex(sorted(set(cache.index) | set(batch_df.index)))
            for col in batch_df.columns:
                cache[col] = batch_df[col].combine_first(cache.get(col, pd.Series(dtype=float)))
            if use_cache:
                _save_price_cache(cache, cache_path)
        # marcar TODOS los tickers del lote como "intentados hoy", incluso si
        # alguno fallo (ej. delisted) -- si no, un ticker sin datos (PSTG,
        # JNPR) se reintentaria cada corrida sin necesidad.
        for t in batch:
            fetch_log[t] = today_str
        if use_cache:
            _save_fetch_log(fetch_log, fetch_log_path)

    all_closes = cache[[t for t in tickers if t in cache.columns]] if not cache.empty else pd.DataFrame()
    df = all_closes.copy()
    df = df.dropna(axis=1, how="all")
    df = df.dropna(how="all")
    df = df.ffill().dropna(how="any")
    return df


def build_basket(price_df, tickers):
    valid = [t for t in tickers if t in price_df.columns]
    if not valid:
        return None
    sub = price_df[valid].dropna()
    if sub.empty:
        return None
    normed = sub / sub.iloc[0] * 100.0
    return normed.mean(axis=1)


def jdk_rs_ratio(security, benchmark, window=RRG_WINDOW):
    rs = (security / benchmark) * 100.0
    rolling_mean = rs.rolling(window).mean()
    rolling_std = rs.rolling(window).std()
    return 100 + (rs - rolling_mean) / rolling_std


def jdk_rs_momentum(rs_ratio, window=RRG_WINDOW):
    roc = rs_ratio.diff()
    rolling_mean = roc.rolling(window).mean()
    rolling_std = roc.rolling(window).std()
    return 100 + (roc - rolling_mean) / rolling_std


ETA_INMINENTE = 3   # ruedas -- cruce muy cercano
ETA_VIGILAR = 7      # ruedas -- cruce probable esta semana


def compute_velocity(out):
    """Vector de velocidad entre la ultima lectura y la anterior de
    (rs_ratio, rs_mom). Devuelve (velocidad, rumbo_deg, dx, dy) o
    (None, None, None, None) si no hay al menos 2 lecturas."""
    if len(out) < 2:
        return None, None, None, None
    dx = float(out["rs_ratio"].iloc[-1] - out["rs_ratio"].iloc[-2])
    dy = float(out["rs_mom"].iloc[-1] - out["rs_mom"].iloc[-2])
    velocidad = round(float(np.hypot(dx, dy)), 3)
    rumbo_deg = round(float(np.degrees(np.arctan2(dy, dx))), 1)
    return velocidad, rumbo_deg, dx, dy


def eta_cruce(valor_actual, delta, eje_hacia_100=True):
    """Ruedas estimadas (proyeccion LINEAL simple) hasta que `valor_actual`
    cruce 100 al ritmo de `delta` por rueda. None si el movimiento no va
    hacia 100 (delta=0 o alejandose)."""
    if delta is None or delta == 0:
        return None
    eta = (100.0 - valor_actual) / delta
    if eta <= 0:
        return None
    return round(eta, 1)


def alerta_cruce(cuadrante, rs_ratio, rs_mom, dx, dy):
    """Segun el cuadrante actual, identifica cual de los dos ejes (100 en
    rs_ratio o en rs_mom) sacaria al sector del cuadrante si sigue al
    ritmo actual, y en cuantas ruedas -- la anticipacion que antes no
    existia (antes solo se veia el cruce DESPUES de que ya paso, via
    `append_quadrant_history`)."""
    if dx is None or dy is None:
        return "sin datos suficientes (se necesitan >=2 lecturas)"

    # Que eje es el que "importa" para salir de cada cuadrante:
    #  Leading   -> sale si rs_mom cae bajo 100 (a Weakening)
    #  Weakening -> sale si rs_ratio cae bajo 100 (a Lagging)
    #  Lagging   -> sale si rs_mom sube sobre 100 (a Improving)
    #  Improving -> sale si rs_ratio sube sobre 100 (a Leading)
    mapa = {
        "Leading":   ("rs_mom", rs_mom, dy, "WEAKENING"),
        "Weakening": ("rs_ratio", rs_ratio, dx, "LAGGING"),
        "Lagging":   ("rs_mom", rs_mom, dy, "IMPROVING"),
        "Improving": ("rs_ratio", rs_ratio, dx, "LEADING"),
    }
    eje, valor, delta, destino = mapa.get(cuadrante, (None, None, None, None))
    if eje is None:
        return "cuadrante desconocido"

    eta = eta_cruce(valor, delta)
    if eta is None:
        return f"sin cruce inminente (alejandose o estable del borde de {destino})"
    if eta <= ETA_INMINENTE:
        return f"ALERTA: cruzaria a {destino} en ~{eta} rueda(s) al ritmo actual"
    if eta <= ETA_VIGILAR:
        return f"vigilar: cruzaria a {destino} en ~{eta} ruedas si mantiene el ritmo"
    return f"cruce lejano (~{eta} ruedas) hacia {destino} al ritmo actual"


CICLO_MADURO_RUEDAS = 15   # Marks Cap. 8-9: ruedas consecutivas en el mismo
                            # cuadrante para considerar el pendulo "extendido"
CONSENSO_MADURO_BREADTH = 85.0  # % de componentes sobre SMA -- "casi todos
                                  # adentro" (Marks Cap. 5-6: cuando nadie ve
                                  # riesgo, ahi esta el riesgo)


def _load_quadrant_history(path=QUADRANT_HISTORY_FILE):
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


def compute_quadrant_duration(hist_df, grupo, sector, cuadrante_actual):
    """Ruedas CONSECUTIVAS (desde la mas reciente hacia atras, sin contar la
    lectura de HOY que todavia no esta en el historial al momento de llamar
    esta funcion) que el sector lleva en `cuadrante_actual`, segun
    rrg_quadrant_history.csv. Aplica el pendulo de Marks (Cap. 8-9,
    "Awareness of the Pendulum"): no solo EN QUE cuadrante esta un sector,
    sino CUANTO TIEMPO lleva ahi -- mas tiempo extendido, mas cerca de
    revertir, independiente de que tan buena luzca la narrativa fundamental.
    Se suma 1 al final para incluir la lectura de HOY (que confirma el mismo
    cuadrante que ya traia)."""
    if hist_df is None or hist_df.empty:
        return 1
    sub = hist_df[(hist_df["grupo"] == grupo) & (hist_df["sector"] == sector)].sort_values("fecha")
    if sub.empty:
        return 1
    ruedas = 0
    for cuadrante in reversed(sub["cuadrante"].tolist()):
        if cuadrante != cuadrante_actual:
            break
        ruedas += 1
    return ruedas + 1


def extension_pendulo(rs_ratio, rs_mom):
    """Distancia euclidiana del punto (rs_ratio, rs_mom) al centro (100,100)
    -- que tan extremo/estirado esta el swing actual (Marks Cap. 9). Sirve
    de contexto adicional a `alerta_cruce` (velocidad/direccion) y a
    `ruedas_en_cuadrante` (persistencia): un sector puede llevar pocas
    ruedas en Leading pero ya estar muy extendido si el movimiento fue
    brusco, o muchas ruedas sin estar tan extendido si fue gradual."""
    return round(float(np.hypot(rs_ratio - 100, rs_mom - 100)), 2)


def alerta_consenso_maduro(cuadrante, ruedas_en_cuadrante, breadth_pct):
    """Version SECTOR del 'Consensus Temperature Gauge' (documento
    Second-Level Thinking): Leading sostenido + breadth casi total = 'nadie
    ve riesgo aqui', que es exactamente donde Marks dice que esta el riesgo
    real (Cap. 5-6, "Recognizing/Controlling Risk"). No es señal de salida
    ni de entrada -- es alerta de auditoria de riesgo, sigue exigiendo
    Regla R4 para cualquier accion."""
    if cuadrante != "Leading" or breadth_pct is None or pd.isna(breadth_pct):
        return None
    if ruedas_en_cuadrante >= CICLO_MADURO_RUEDAS and breadth_pct >= CONSENSO_MADURO_BREADTH:
        return (f"CONSENSO MADURO ({ruedas_en_cuadrante} ruedas en Leading, "
                f"breadth {breadth_pct}%) -- pendulo extendido, vigilar riesgo "
                f"de reversion (Marks Cap. 5-9)")
    return None


def classify_quadrant(rs_ratio, rs_mom):
    if rs_ratio >= 100 and rs_mom >= 100:
        return "Leading"
    if rs_ratio >= 100 and rs_mom < 100:
        return "Weakening"
    if rs_ratio < 100 and rs_mom < 100:
        return "Lagging"
    return "Improving"


def compute_rrg_table(price_df, benchmark_series, groups, window=RRG_WINDOW, tail=TAIL_LENGTH):
    results = {}
    summary_rows = []
    for name, series in groups.items():
        if series is None or len(series.dropna()) < window * 2:
            continue
        aligned = pd.concat([series, benchmark_series], axis=1, join="inner").dropna()
        aligned.columns = ["sec", "bench"]
        rs_ratio = jdk_rs_ratio(aligned["sec"], aligned["bench"], window)
        rs_mom = jdk_rs_momentum(rs_ratio, window)
        out = pd.DataFrame({"rs_ratio": rs_ratio, "rs_mom": rs_mom}).dropna()
        if out.empty:
            continue
        results[name] = out.tail(tail)
        last = out.iloc[-1]
        cuadrante = classify_quadrant(last["rs_ratio"], last["rs_mom"])
        velocidad, rumbo_deg, dx, dy = compute_velocity(out)
        summary_rows.append({
            "sector": name,
            "rs_ratio": round(last["rs_ratio"], 2),
            "rs_momentum": round(last["rs_mom"], 2),
            "cuadrante": cuadrante,
            "velocidad": velocidad,
            "rumbo_deg": rumbo_deg,
            "alerta_cruce": alerta_cruce(cuadrante, last["rs_ratio"], last["rs_mom"], dx, dy),
            "extension_pendulo": extension_pendulo(last["rs_ratio"], last["rs_mom"]),
            "fecha": out.index[-1].strftime("%Y-%m-%d"),
        })
    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values("sector").reset_index(drop=True)
    return results, summary


BREADTH_SMA = 50
BREADTH_UMBRAL = 60.0  # %% de componentes sobre su SMA50 para considerar "amplia"
ACCEL_WINDOWS = (20, 60)


def compute_acceleration(price_df, benchmark_series, groups, windows=ACCEL_WINDOWS):
    """Compara el retorno relativo a SPY de los ultimos `windows[0]` dias
    contra el de los ultimos `windows[1]` dias, por grupo (ETF o canasta).
    Spread positivo = el sector esta ACELERANDO su fuerza relativa."""
    short, long = windows
    rows = []
    for name, series in groups.items():
        if series is None:
            continue
        aligned = pd.concat([series, benchmark_series], axis=1, join="inner").dropna()
        aligned.columns = ["sec", "bench"]
        if len(aligned) < long + 1:
            continue
        sec, bench = aligned["sec"], aligned["bench"]

        ret_sec_short = sec.iloc[-1] / sec.iloc[-(short + 1)] - 1.0
        ret_bench_short = bench.iloc[-1] / bench.iloc[-(short + 1)] - 1.0
        ret_sec_long = sec.iloc[-1] / sec.iloc[-(long + 1)] - 1.0
        ret_bench_long = bench.iloc[-1] / bench.iloc[-(long + 1)] - 1.0

        rel_short = ret_sec_short - ret_bench_short
        rel_long = ret_sec_long - ret_bench_long
        accel_rel = rel_short - rel_long

        if accel_rel > 0:
            clasif = "ACELERANDO (fuerza relativa ganando ritmo)"
        elif accel_rel < 0:
            clasif = "DESACELERANDO (fuerza relativa perdiendo ritmo)"
        else:
            clasif = "SIN CAMBIO"

        rows.append({
            "sector": name,
            "ret_20d": round(ret_sec_short * 100, 2),
            "ret_60d": round(ret_sec_long * 100, 2),
            "accel_rel": round(accel_rel * 100, 2),
            "accel_clasif": clasif,
        })
    return pd.DataFrame(rows)


def compute_breadth(price_df, ticker_groups, sma=BREADTH_SMA, umbral=BREADTH_UMBRAL):
    """Para cada canasta (nombre -> lista de tickers), % de componentes
    cuyo ultimo cierre esta por encima de su propia SMA de `sma` dias.
    Requiere que cada ticker tenga >= sma+1 filas de precio en price_df."""
    rows = []
    for name, tickers in ticker_groups.items():
        validos = [t for t in tickers if t in price_df.columns]
        if not validos:
            continue
        sobre, total = 0, 0
        for t in validos:
            col = price_df[t].dropna()
            if len(col) < sma + 1:
                continue
            sma_val = col.iloc[-sma:].mean()
            total += 1
            if col.iloc[-1] > sma_val:
                sobre += 1
        if total == 0:
            continue
        pct = round(sobre / total * 100, 1)
        if pct >= umbral:
            clasif = "AMPLIA (participacion sana)"
        else:
            clasif = "ESTRECHA (pocos componentes liderando, vigilar)"
        rows.append({
            "sector": name,
            "breadth_pct": pct,
            "breadth_n": f"{sobre}/{total}",
            "breadth_clasif": clasif,
        })
    return pd.DataFrame(rows)


def plot_rrg(results, title, outpath, labels=None):
    fig, ax = plt.subplots(figsize=(11, 9))

    all_ratios = np.concatenate([df["rs_ratio"].values for df in results.values()])
    all_moms = np.concatenate([df["rs_mom"].values for df in results.values()])
    pad_x = max(1.0, (all_ratios.max() - all_ratios.min()) * 0.2)
    pad_y = max(1.0, (all_moms.max() - all_moms.min()) * 0.2)
    xmin, xmax = all_ratios.min() - pad_x, all_ratios.max() + pad_x
    ymin, ymax = all_moms.min() - pad_y, all_moms.max() + pad_y
    xmin, xmax = min(xmin, 98), max(xmax, 102)
    ymin, ymax = min(ymin, 98), max(ymax, 102)

    fx = (100 - xmin) / (xmax - xmin)
    ax.axhspan(100, ymax, xmin=fx, xmax=1, facecolor=QUADRANT_COLORS["Leading"], alpha=0.08)
    ax.axhspan(ymin, 100, xmin=fx, xmax=1, facecolor=QUADRANT_COLORS["Weakening"], alpha=0.08)
    ax.axhspan(ymin, 100, xmin=0, xmax=fx, facecolor=QUADRANT_COLORS["Lagging"], alpha=0.08)
    ax.axhspan(100, ymax, xmin=0, xmax=fx, facecolor=QUADRANT_COLORS["Improving"], alpha=0.08)

    ax.axhline(100, color="gray", linewidth=1)
    ax.axvline(100, color="gray", linewidth=1)

    ax.text(xmax - pad_x * 0.15, ymax - pad_y * 0.1, "LEADING", ha="right", va="top",
            fontsize=11, fontweight="bold", color=QUADRANT_COLORS["Leading"])
    ax.text(xmax - pad_x * 0.15, ymin + pad_y * 0.1, "WEAKENING", ha="right", va="bottom",
            fontsize=11, fontweight="bold", color=QUADRANT_COLORS["Weakening"])
    ax.text(xmin + pad_x * 0.15, ymin + pad_y * 0.1, "LAGGING", ha="left", va="bottom",
            fontsize=11, fontweight="bold", color=QUADRANT_COLORS["Lagging"])
    ax.text(xmin + pad_x * 0.15, ymax - pad_y * 0.1, "IMPROVING", ha="left", va="top",
            fontsize=11, fontweight="bold", color=QUADRANT_COLORS["Improving"])

    cmap = plt.get_cmap("tab20")
    for i, (name, df) in enumerate(results.items()):
        color = cmap(i % 20)
        x = df["rs_ratio"].values
        y = df["rs_mom"].values
        ax.plot(x, y, "-", color=color, linewidth=1.6, alpha=0.85)
        ax.scatter(x[:-1], y[:-1], color=color, s=14, alpha=0.5)
        ax.scatter(x[-1], y[-1], color=color, s=90, edgecolor="black", zorder=5)
        label = labels.get(name, name) if labels else name
        ax.annotate(label, (x[-1], y[-1]), textcoords="offset points", xytext=(6, 6),
                    fontsize=9, fontweight="bold", color=color)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("JdK RS-Ratio (fuerza relativa vs SPY)")
    ax.set_ylabel("JdK RS-Momentum (momentum de la fuerza relativa)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def append_quadrant_history(spdr_summary, wl_summary, path=QUADRANT_HISTORY_FILE):
    """Guarda el cuadrante de HOY por sector/ETF en un historial acumulado.
    Permite detectar rollovers (ej. Leading->Weakening) dia a dia, algo que
    el CSV de snapshot (que se sobreescribe cada corrida) no puede dar."""
    cols = ["sector", "rs_ratio", "rs_momentum", "cuadrante", "velocidad", "rumbo_deg", "alerta_cruce", "fecha"]
    rows = []
    if not spdr_summary.empty:
        tmp = spdr_summary[[c for c in cols if c in spdr_summary.columns]].copy()
        tmp.insert(0, "grupo", "SPDR")
        rows.append(tmp)
    if not wl_summary.empty:
        tmp = wl_summary[[c for c in cols if c in wl_summary.columns]].copy()
        tmp.insert(0, "grupo", "Watchlist")
        rows.append(tmp)
    if not rows:
        return
    today = pd.concat(rows, ignore_index=True)
    p = Path(path) if not isinstance(path, Path) else path
    if p.exists():
        prev = pd.read_csv(p)
        # evita duplicar si se corre mas de una vez el mismo dia para el mismo grupo/sector
        key_cols = ["grupo", "sector", "fecha"]
        prev_keys = set(map(tuple, prev[key_cols].values.tolist()))
        today_filtered = today[~today[key_cols].apply(tuple, axis=1).isin(prev_keys)]
        combined = pd.concat([prev, today_filtered], ignore_index=True)
    else:
        combined = today
    combined.to_csv(p, index=False)
    return p


def _print_alertas_cruce(summary):
    if summary.empty or "alerta_cruce" not in summary.columns:
        return
    inminentes = summary[summary["alerta_cruce"].astype(str).str.startswith("ALERTA", na=False)]
    vigilar = summary[summary["alerta_cruce"].astype(str).str.startswith("vigilar", na=False)]
    if not inminentes.empty:
        print(f"\n  ALERTA cruce inminente (<= {ETA_INMINENTE} ruedas al ritmo actual):")
        for _, r in inminentes.iterrows():
            print(f"    {r['sector']} ({r['cuadrante']}) -- {r['alerta_cruce']}")
    if not vigilar.empty:
        print(f"\n  Vigilar (cruce probable en <= {ETA_VIGILAR} ruedas):")
        for _, r in vigilar.iterrows():
            print(f"    {r['sector']} ({r['cuadrante']}) -- {r['alerta_cruce']}")


def _print_accel_breadth(summary, label):
    if summary.empty:
        return
    if "accel_clasif" in summary.columns:
        acelerando = summary[summary["accel_clasif"].astype(str).str.startswith("ACELERANDO", na=False)]
        if not acelerando.empty:
            acelerando = acelerando.sort_values("accel_rel", ascending=False)
            print(f"\n  {label} acelerando fuerza relativa (20d vs 60d):")
            for _, r in acelerando.iterrows():
                print(f"    {r['sector']} -- accel_rel {r['accel_rel']:+.2f} "
                      f"(ret20d {r['ret_20d']:+.2f}%, ret60d {r['ret_60d']:+.2f}%)")
    if "breadth_clasif" in summary.columns:
        estrecha = summary[summary["breadth_clasif"].astype(str).str.startswith("ESTRECHA", na=False)]
        if not estrecha.empty:
            print(f"\n  {label} con breadth ESTRECHA (pocos componentes liderando, vigilar):")
            for _, r in estrecha.iterrows():
                print(f"    {r['sector']} ({r['cuadrante']}) -- {r['breadth_n']} sobre SMA{BREADTH_SMA} "
                      f"({r['breadth_pct']}%)")


def _print_consenso_maduro(summary):
    if summary.empty or "alerta_consenso_maduro" not in summary.columns:
        return
    maduros = summary[summary["alerta_consenso_maduro"].notna()]
    if not maduros.empty:
        print("\n  CONSENSO MADURO (pendulo extendido, Marks Cap. 5-9):")
        for _, r in maduros.iterrows():
            print(f"    {r['sector']} -- {r['alerta_consenso_maduro']} "
                  f"(extension_pendulo {r['extension_pendulo']})")


def _print_ciclo_defensivo_breadth(summary, label):
    """Agrega, por Ciclico/Defensivo/Neutral, cuantos sectores estan en
    cuadrante 'liderando' (Leading+Improving) vs 'rezagando' (Weakening+
    Lagging) -- lectura rapida de si la rotacion de HOY es pro-ciclica
    (apetito de riesgo) o defensiva (aversion al riesgo), sin tener que
    adivinar primero en que fase del ciclo economico estamos (a diferencia
    del enfoque de "Investment Clock" que exige diagnosticar la fase
    ANTES de saber que sector deberia liderar -- esto lo mide directo)."""
    if summary.empty or "ciclo" not in summary.columns or "cuadrante" not in summary.columns:
        return
    sub = summary.dropna(subset=["ciclo", "cuadrante"])
    if sub.empty:
        return

    LIDERANDO = {"Leading", "Improving"}
    REZAGANDO = {"Weakening", "Lagging"}

    print(f"\n  Breadth Ciclico/Defensivo ({label}):")
    for tipo in ["Ciclico", "Defensivo", "Neutral"]:
        grupo = sub[sub["ciclo"] == tipo]
        if grupo.empty:
            continue
        n_lid = grupo["cuadrante"].isin(LIDERANDO).sum()
        n_rez = grupo["cuadrante"].isin(REZAGANDO).sum()
        total = len(grupo)
        print(f"    {tipo}: {n_lid}/{total} liderando (Leading+Improving) | "
              f"{n_rez}/{total} rezagando (Weakening+Lagging)")

    ciclicos = sub[sub["ciclo"] == "Ciclico"]
    defensivos = sub[sub["ciclo"] == "Defensivo"]
    if not ciclicos.empty and not defensivos.empty:
        pct_ciclico_lid = ciclicos["cuadrante"].isin(LIDERANDO).mean()
        pct_defensivo_lid = defensivos["cuadrante"].isin(LIDERANDO).mean()
        if pct_ciclico_lid - pct_defensivo_lid >= 0.25:
            print(f"    *** ROTACION PRO-CICLICA: los ciclicos lideran mucho mas que los defensivos "
                  f"({pct_ciclico_lid*100:.0f}% vs {pct_defensivo_lid*100:.0f}%) -- consistente con "
                  f"apetito de riesgo / fase de recuperacion o expansion.")
        elif pct_defensivo_lid - pct_ciclico_lid >= 0.25:
            print(f"    *** ROTACION DEFENSIVA: los defensivos lideran mucho mas que los ciclicos "
                  f"({pct_defensivo_lid*100:.0f}% vs {pct_ciclico_lid*100:.0f}%) -- consistente con "
                  f"aversion al riesgo / fase de ciclo tardio o recesion.")
        else:
            print(f"    Sin sesgo claro entre ciclicos ({pct_ciclico_lid*100:.0f}% liderando) y "
                  f"defensivos ({pct_defensivo_lid*100:.0f}% liderando) -- mercado mixto/en transicion.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--window", type=int, default=RRG_WINDOW)
    parser.add_argument("--tail", type=int, default=TAIL_LENGTH)
    args = parser.parse_args()

    all_tickers = set([BENCHMARK]) | set(SPDR_SECTORS.keys())
    for tks in WATCHLIST_SECTORS.values():
        all_tickers |= set(tks)

    print("Descargando precios de %d tickers..." % len(all_tickers))
    price_df = download_prices(sorted(all_tickers))
    print("Precios descargados: %d filas x %d tickers" % price_df.shape)
    _advertir_si_vela_de_hoy_sin_cerrar(price_df)

    benchmark_series = price_df[BENCHMARK]

    # Cargar el historial de cuadrantes ANTES de que esta corrida le agregue
    # la fila de HOY (mas abajo, via append_quadrant_history) -- necesario
    # para que compute_quadrant_duration cuente ruedas PREVIAS reales, no se
    # auto-incluya de forma duplicada.
    quadrant_hist_df = _load_quadrant_history(args.outdir + "/" + QUADRANT_HISTORY_FILE)

    spdr_groups = {t: price_df[t] for t in SPDR_SECTORS if t in price_df.columns}
    spdr_results, spdr_summary = compute_rrg_table(price_df, benchmark_series, spdr_groups,
                                                     window=args.window, tail=args.tail)
    plot_rrg(spdr_results, "RRG - ETFs Sectoriales SPDR vs SPY (%s)" % datetime.now().strftime("%Y-%m-%d"),
              args.outdir + "/rrg_spdr.png", labels=SPDR_SECTORS)
    if not spdr_summary.empty:
        spdr_summary["nombre"] = spdr_summary["sector"].map(SPDR_SECTORS)
        spdr_summary["ciclo"] = spdr_summary["sector"].map(SPDR_CICLO)
    spdr_accel = compute_acceleration(price_df, benchmark_series, spdr_groups)
    if not spdr_summary.empty and not spdr_accel.empty:
        spdr_summary = spdr_summary.merge(spdr_accel, on="sector", how="left")
    spdr_summary.to_csv(args.outdir + "/rrg_spdr.csv", index=False)
    print("\n=== RRG SPDR (resumen) ===")
    print(spdr_summary.to_string(index=False))
    _print_alertas_cruce(spdr_summary)
    _print_accel_breadth(spdr_summary, "SPDR")
    _print_ciclo_defensivo_breadth(spdr_summary, "SPDR")

    watchlist_groups = {name: build_basket(price_df, tks) for name, tks in WATCHLIST_SECTORS.items()}
    watchlist_groups = {k: v for k, v in watchlist_groups.items() if v is not None}
    wl_results, wl_summary = compute_rrg_table(price_df, benchmark_series, watchlist_groups,
                                                 window=args.window, tail=args.tail)
    plot_rrg(wl_results, "RRG - Sectores Tematicos Watchlist vs SPY (%s)" % datetime.now().strftime("%Y-%m-%d"),
              args.outdir + "/rrg_sectores_watchlist.png")
    wl_accel = compute_acceleration(price_df, benchmark_series, watchlist_groups)
    wl_breadth = compute_breadth(price_df, WATCHLIST_SECTORS)
    if not wl_summary.empty:
        wl_summary["ciclo"] = wl_summary["sector"].map(WATCHLIST_CICLO)
        if not wl_accel.empty:
            wl_summary = wl_summary.merge(wl_accel, on="sector", how="left")
        if not wl_breadth.empty:
            wl_summary = wl_summary.merge(wl_breadth, on="sector", how="left")
        wl_summary["ruedas_en_cuadrante"] = wl_summary.apply(
            lambda r: compute_quadrant_duration(quadrant_hist_df, "Watchlist", r["sector"], r["cuadrante"]),
            axis=1,
        )
        breadth_col = wl_summary["breadth_pct"] if "breadth_pct" in wl_summary.columns else None
        wl_summary["alerta_consenso_maduro"] = wl_summary.apply(
            lambda r: alerta_consenso_maduro(
                r["cuadrante"], r["ruedas_en_cuadrante"],
                r["breadth_pct"] if "breadth_pct" in wl_summary.columns else None,
            ),
            axis=1,
        )
    wl_summary.to_csv(args.outdir + "/rrg_sectores_watchlist.csv", index=False)
    print("\n=== RRG Sectores Watchlist (resumen) ===")
    print(wl_summary.to_string(index=False))
    _print_alertas_cruce(wl_summary)
    _print_accel_breadth(wl_summary, "Watchlist")
    _print_consenso_maduro(wl_summary)
    _print_ciclo_defensivo_breadth(wl_summary, "Watchlist")

    hist_path = append_quadrant_history(spdr_summary, wl_summary, path=args.outdir + "/" + QUADRANT_HISTORY_FILE)

    print("\nArchivos generados:")
    print("  " + args.outdir + "/rrg_spdr.png")
    print("  " + args.outdir + "/rrg_sectores_watchlist.png")
    print("  " + args.outdir + "/rrg_spdr.csv")
    print("  " + args.outdir + "/rrg_sectores_watchlist.csv")
    if hist_path:
        print("  " + str(hist_path) + " (historial de cuadrantes actualizado)")


if __name__ == "__main__":
    main()
