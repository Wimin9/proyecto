# proyecto
Análisis histórico y Machine Learning del Club América (2000–2026)
Proyecto de ciencia de datos en Python que analiza 1,172 partidos del Club América,
497 partidos de torneos cortos y 880 registros de jugadores. Combina programación
orientada a objetos, almacenamiento en SQLite, procesamiento Map-Reduce simulado,
web scraping y modelos de Machine Learning supervisados y no supervisados.
Contenido
Requisitos e instalación
Uso
Estructura del repositorio
Cómo funciona
Datos
Resultados
Pruebas
Limitaciones
Requisitos e instalación
Requiere Python 3.10 o superior.
```bash
git clone <URL-DE-ESTE-REPOSITORIO>
cd <carpeta-del-repositorio>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Dependencias: `pandas`, `numpy`, `scikit-learn`, `openpyxl`, `matplotlib`,
`beautifulsoup4` y `pytest`. El scraping es opcional: si no hay red o falta
BeautifulSoup, el programa continúa con los datos locales.
Uso
Ejecución completa
```bash
python main.py
```
Opciones:
Opción	Valor por defecto	Descripción
`--datos`	`data`	Carpeta con los tres archivos `.xlsx`
`--salida`	`resultados`	Carpeta de salida (BD, CSV y métricas)
`--figuras`	`docs/figuras`	Carpeta donde se guardan las gráficas
Al terminar se imprime en consola el top 5 de temporadas, las métricas de los cuatro
modelos y el 11 ideal histórico.
Uso como biblioteca
```python
from club_america import AnalizadorClubAmerica

app = AnalizadorClubAmerica(ruta_datos="data", salida="resultados")
app.cargar()
anual = app.resumen_anual()          # DataFrame por año (Map-Reduce)
metricas = app.entrenar_modelos()    # entrena y evalúa los 4 modelos
once = app.mejor_once()              # List[JugadorEstadistica]

print(anual.head())
print(metricas["clasificador"])
print(once[0].nombre, once[0].indice_aporte)
```
Consultas SQL sobre la base generada
```python
from club_america.almacen import AlmacenSQLite

db = AlmacenSQLite("resultados/club_america_historico.db")
print(db.consultar("""
    SELECT "Año", COUNT(*) AS pj, SUM("Puntos") AS pts
    FROM partidos_historicos
    WHERE "Es_Oficial" = 1
    GROUP BY "Año" ORDER BY pts DESC LIMIT 5
"""))
```
Tablas: `partidos_historicos`, `torneos_clausura`, `planteles_jugadores`.
Estructura del repositorio
```
├── main.py                      # Punto de entrada (línea de comandos)
├── requirements.txt
├── club_america/
│   ├── __init__.py
│   ├── modelos_datos.py         # JugadorEstadistica (dataclass)
│   ├── cargador.py              # CargadorDatos: lectura y limpieza de Excel
│   ├── almacen.py               # AlmacenSQLite: persistencia y consultas
│   ├── mapreduce.py             # ProcesadorMapReduce: agregación anual
│   ├── scraper.py               # ScraperWeb: extracción de contexto externo
│   ├── ml.py                    # ModeloBase y 4 modelos de ML
│   ├── graficas.py              # GeneradorGraficas (matplotlib)
│   └── analizador.py            # AnalizadorClubAmerica (fachada)
├── data/                        # Los 3 archivos .xlsx de entrada
├── tests/test_proyecto.py
├── resultados/                  # Salidas: .db, CSV, metricas.json
└── docs/
    ├── diagrama_clases.dot|png  # Diagrama UML de clases
    ├── figuras/                 # Gráficas generadas
    └── dashboard_club_america.html
```
Cómo funciona
El flujo de `AnalizadorClubAmerica.ejecutar_todo()` es:
Carga y limpieza (`CargadorDatos`). Lee los tres Excel, convierte tipos y
calcula `Dif`, `Puntos` (V=3, E=1, D=0), `Es_Oficial` (excluye amistosos) y
`Rival`. El resultado se recalcula desde el marcador para no depender de
etiquetas inconsistentes.
Almacenamiento (`AlmacenSQLite`). Guarda los DataFrames limpios en SQLite.
Map-Reduce (`ProcesadorMapReduce`). Map: particiona los partidos oficiales
por año. Reduce: cada partición, procesada en un hilo, produce PJ, V, E, D,
GF, GC, diferencia, puntos y efectividad (%).
Web scraping (`ScraperWeb`). Obtiene el título de la página de Wikipedia del
club, con manejo de errores si no hay conexión.
Modelos de ML (`ml.py`). Todos heredan de `ModeloBase` e implementan
`entrenar()` y `evaluar()`:
Clase	Tipo	Qué hace
`RegresorEfectividad`	Supervisado (regresión)	Explica la efectividad anual con goles a favor y en contra por partido. Compara regresión lineal y Random Forest con validación cruzada de 5 particiones.
`ClasificadorResultado`	Supervisado (clasificación)	Predice Victoria/Empate/Derrota con información previa al partido: localía, competición, forma de los últimos 5 partidos, diferencia de goles reciente e historial contra el rival. Partición temporal (entrena hasta 2018, prueba 2019–2026) y comparación con un baseline de clase mayoritaria.
`SegmentadorTemporadas`	No supervisado	K-Means (k=3) sobre efectividad y tasas de gol por partido. Etiqueta los clusters como alto, medio y bajo rendimiento según su efectividad media.
`SegmentadorJugadores`	No supervisado	K-Means (k=3) sobre titularidades, goles y asistencias de jugadores de campo con al menos 30 partidos. Perfiles: ofensivos, pilares de la plantilla y rotación.
11 ideal (`mejor_once`). Se calcula con los datos (formación 1-4-3-3) y
ordena por `indice_aporte = PT + 3 × (goles + asistencias)`. Los porteros se
ordenan por titularidades.
Salidas. Escribe en `resultados/` los archivos `resumen_anual.csv`,
`temporadas_segmentadas.csv`, `jugadores_segmentados.csv`, `metricas.json` y la
base SQLite, y genera cinco figuras en `docs/figuras/`.
Diagrama de clases
Está en `docs/diagrama_clases.png`. Para regenerarlo desde el código fuente
(requiere Graphviz):
```bash
dot -Tpng -Gdpi=170 docs/diagrama_clases.dot -o docs/diagrama_clases.png
```
Datos
Archivo	Contenido
`Historial_Partidos_America_2000_2026-v15.xlsx`	1,172 partidos de todas las competiciones (hoja `Todos los Partidos`). No hay registros de 2001.
`Historial_Partidos_Club_America-v5.xlsx`	497 partidos de torneos cortos 2002–2026
`club_america_dataset_jugadores-v10.xlsx`	Estadísticas por jugador y torneo, 1996–2026 (hoja `in`). Se descarta un registro de posición "Desconocido".
En el dataset de jugadores los porteros usan `goles_o_ge` como goles encajados y los
nombres vienen abreviados (por ejemplo "P. Aguilar"), por lo que un mismo jugador con
dos abreviaturas distintas se contaría como dos.
Resultados
Resultados de la última ejecución (también en `resultados/metricas.json`):
Modelo	Métrica	Valor
Regresión lineal (24 temporadas, CV 5)	R² / MAE	0.660 / 3.19 puntos porcentuales
Random Forest regresor (CV 5)	R²	0.432
Clasificador de resultado (test 2019–2026, n=336)	Exactitud	45.54 %
Baseline (siempre "Victoria")	Exactitud	51.49 %
Clasificador con balanceo de clases	Exactitud / F1 macro	33.93 % / 0.322
K-Means de temporadas	Silhouette (k=3)	0.347
K-Means de jugadores (80 jugadores)	Silhouette	0.573
Mejores temporadas oficiales por efectividad: 2023 (68.94 %) y 2021 (68.18 %).
Sobre el clasificador: la versión original incluía los goles a favor y en contra
del propio partido como variables, lo que equivale a darle el marcador para predecir
el resultado y producía 100 % de exactitud. Esa fuga de información se eliminó. Con
variables previas al partido el modelo no supera al baseline en exactitud, lo
cual es esperable: el resultado de un partido tiene mucho componente aleatorio y las
variables disponibles son pocas.
Pruebas
```bash
pytest -q
```
Verifican las propiedades de `JugadorEstadistica`, la consistencia de la carga, que
Map-Reduce conserve el número de partidos, que las variables del clasificador no
contengan información del partido a predecir y que el 11 ideal tenga 11 jugadores.
Limitaciones
Las 24 temporadas con al menos 20 partidos son una muestra pequeña para la regresión
y el clustering de temporadas; 2026 está incompleta.
La silhouette de k=3 (0.347) es ligeramente menor que la de k=2 (0.386) y k=4
(0.388), por lo que los tres segmentos son una elección interpretativa y no una
separación nítida.
El Map-Reduce es una simulación con hilos en una sola máquina, no un clúster real.
El 11 ideal depende del criterio de ranking elegido y de la calidad de los nombres
en el dataset.
