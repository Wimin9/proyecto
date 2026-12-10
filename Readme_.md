# Análisis histórico y Machine Learning del Club América (2000–2026)

Aplicación de **Desarrollo de Aplicaciones de Análisis de Datos** en Python, HTML y CSS enfocada en el historial de partidos y planteles del Club América. Combina programación orientada a objetos (POO), limpieza y transformación de datos (ETL), almacenamiento relacional en SQLite, procesamiento por particiones estilo Map-Reduce, modelos de Machine Learning supervisados y no supervisados, y una interfaz web interactiva conectada a los datos procesados.

## Contenido

- [Qué es y para qué sirve cada componente](#qué-es-y-para-qué-sirve-cada-componente)
- [Archivos CSV: qué contienen y cómo se relacionan](#archivos-csv-qué-contienen-y-cómo-se-relacionan)
- [Cómo funciona la aplicación de extremo a extremo](#cómo-funciona-la-aplicación-de-extremo-a-extremo)
- [Requisitos e instalación](#requisitos-e-instalación)
- [Uso](#uso)
- [Modelos, resultados y limitaciones](#modelos-resultados-y-limitaciones)

## Qué es y para qué sirve cada componente

### `Club_america_proyecto.py` (Núcleo analítico, base de datos y Machine Learning)

Es el **módulo principal de procesamiento y análisis en Python** de la aplicación. Está diseñado con programación orientada a objetos (`JugadorEstadistica` y `AnalizadorClubAmerica`) y cumple las siguientes funciones:

- **Carga y limpieza de datos (`CSV`)**: Lee los tres archivos CSV (`Historial_Partidos_America_2000_2026-v15.csv`, `Historial_Partidos_Club_America-v5.csv` y `club_america_dataset_jugadores-v10.csv`), depura valores nulos, normaliza tipos numéricos y calcula indicadores clave como diferencia de goles (`Dif`), puntos (`Victoria=3`, `Empate=1`, `Derrota=0`), filtro de partidos oficiales (`Es_Oficial`, excluyendo amistosos) y participaciones de gol (`g_plus_a`).
- **Almacenamiento en SQLite**: Persiste las tablas limpias en una base de datos relacional local (`club_america_historico.db`) con las tablas `partidos_historicos`, `torneos_clausura` y `planteles_jugadores`.
- **Procesamiento Map-Reduce anual**: Divide los partidos oficiales por año (`Map`) y consolida `PJ`, `V`, `E`, `D`, `GF`, `GC`, diferencia, puntos y porcentaje de efectividad (`Reduce`).
- **Extracción de contexto web (opcional)**: Consulta metadatos de referencia en línea con manejo seguro de excepciones si no hay conexión o `beautifulsoup4` no está instalado.
- **Modelos de Machine Learning**:
  - **Regresión (`RandomForestRegressor`)**: Modela y evalúa la efectividad anual del equipo.
  - **Clasificación (`RandomForestClassifier`)**: Clasifica resultados de partidos según variables del encuentro.
  - **Clustering (`KMeans` con `StandardScaler`)**: Agrupa temporadas históricas por nivel de rendimiento y segmenta perfiles de jugadores de campo.
- **Reporte y 11 ideal histórico**: Construye instancias de `JugadorEstadistica` para los referentes históricos por posición e imprime en consola el resumen de temporadas, métricas de los modelos y la alineación destacada.

### `conexion.py` (Puente ETL hacia la interfaz web)

Es el **script de integración de datos** que conecta los archivos CSV con la capa visual de la aplicación. Se encarga de leer los conjuntos de datos, aplicar transformaciones y agregaciones, almacenar en SQLite y exportar los archivos estructurados (`datos_tablero.json` y `datos_tablero.js`) que alimentan el tablero web sin depender de lectura directa de CSV desde el navegador.

### `Club_America_proyecto.html` y `styles.css` (Interfaz web de visualización)

- **`Club_America_proyecto.html`** es el **tablero interactivo** donde el usuario consulta indicadores históricos, filtros por temporada o competición, comparativas y gráficas del rendimiento del Club América.
- **`styles.css`** define la **presentación visual y maquetación** del tablero web (paleta de colores, tipografía, tarjetas de métricas, tablas y diseño adaptable).

## Archivos CSV: qué contienen y cómo se relacionan

Los tres archivos CSV funcionan como las **fuentes de datos tabulares** de la aplicación y se complementan entre sí para cubrir tanto los resultados colectivos por partido como las estadísticas individuales por futbolista:

1. **`Historial_Partidos_America_2000_2026-v15.csv`**
   - **Qué contiene**: Registro histórico general de partidos del Club América (2000–2026, alrededor de 1,172 encuentros) en distintas competiciones (`Liga / Copa`), incluyendo fecha, año, condición (`Local` / `Visitante`), goles a favor (`GF América`), goles en contra (`GC América`) y resultado.
   - **Para qué se usa**: Es la fuente principal para calcular puntos, efectividad anual mediante Map-Reduce, evolución histórica y entrenamiento de modelos sobre partidos.

2. **`Historial_Partidos_Club_America-v5.csv`**
   - **Qué contiene**: Subconjunto enfocado en partidos de torneos cortos / Clausura (alrededor de 497 encuentros de referencia).
   - **Para qué se usa**: Complementa el historial general para analizar el comportamiento en torneos cortos y poblar la tabla `torneos_clausura`.

3. **`club_america_dataset_jugadores-v10.csv`**
   - **Qué contiene**: Estadísticas individuales de jugadores por torneo (alrededor de 880 registros), con campos como nombre (`jugador`), demarcación (`posicion`: `Portero`, `Defensa`, `Centrocampista`, `Delantero`), partidos jugados (`pj`), titularidades (`pt`), goles o goles encajados (`goles_o_ge`), asistencias (`asistencias`) y tarjetas (`tarjetas`).
   - **Para qué se usa**: Aporta la perspectiva individual de la plantilla para agrupar perfiles con `K-Means`, medir participaciones de gol y enriquecer las vistas de jugadores en el tablero.

### Cómo se relacionan entre sí

Los archivos no están unidos por una clave primaria directa de partido-jugador, sino que **se relacionan por contexto temporal (años y torneos) y dominio deportivo**: los dos CSV de partidos describen *el desempeño colectivo del equipo* en cada encuentro y temporada, mientras que el CSV de jugadores detalla *la participación y aporte individual* en los torneos. Ambos flujos se integran tanto en el procesamiento de `Club_america_proyecto.py` como en la exportación de `conexion.py` hacia `Club_America_proyecto.html`.

## Cómo funciona la aplicación de extremo a extremo

1. **Ingesta de datos**: Los tres archivos `.csv` proporcionan los registros históricos de partidos y planteles.
2. **Flujo de análisis y ML (`Club_america_proyecto.py`)**:
   - Carga y limpia los CSV con `pandas` y `numpy`.
   - Guarda las tablas resultantes en SQLite (`club_america_historico.db`).
   - Ejecuta el procesamiento Map-Reduce anual sobre los partidos oficiales.
   - Entrena y evalúa los modelos de regresión, clasificación y clustering (`K-Means`) mostrando los resultados en consola.
3. **Flujo de visualización web (`conexion.py` → `Club_America_proyecto.html` + `styles.css`)**:
   - `conexion.py` procesa los CSV y genera los archivos de datos (`datos_tablero.json` / `datos_tablero.js`) listos para consumo en el frontend.
   - `Club_America_proyecto.html` lee esos datos y aplica `styles.css` para desplegar el tablero interactivo en el navegador.

## Requisitos e instalación

Requiere **Python 3.10 o superior**.

```bash
git clone <URL-DE-ESTE-REPOSITORIO>
cd <carpeta-del-repositorio>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn beautifulsoup4
```

*(Nota: `beautifulsoup4` es opcional; si no está disponible o no hay internet, la aplicación continúa operando con los archivos locales).*

## Uso

### 1. Ejecutar el análisis y los modelos en Python

Desde la carpeta principal del proyecto:

```bash
python Club_america_proyecto.py
```

### 2. Generar datos y abrir el tablero web

1. Ejecuta el script de conexión para generar los archivos de datos del tablero:
   ```bash
   python conexion.py
   ```
2. Abre `Club_America_proyecto.html` en tu navegador junto con `styles.css` y los archivos generados.

## Modelos, resultados y limitaciones

- **Modelos implementados**:
  - **Regresión (`RandomForestRegressor`)**: Estima la efectividad anual en temporadas con al menos 20 partidos oficiales.
  - **Clasificación (`RandomForestClassifier`)**: Evalúa el resultado del encuentro (Victoria, Empate o Derrota) en partidos oficiales.
  - **Clustering no supervisado (`K-Means`, $k=3$)**: Clasifica temporadas históricas (*Época Dorada*, *Competitividad Alta* y *Transición*) y agrupa jugadores de campo con al menos 30 partidos disputados.
- **Limitaciones**:
  - El tamaño de muestra anual (24 temporadas con al menos 20 partidos; 2026 con registro parcial) es acotado para modelos anuales.
  - Algunos nombres en el dataset de jugadores aparecen abreviados (por ejemplo, `"P. Aguilar"`), lo que puede separar registros de un mismo futbolista si no se normalizan previamente.
  - El procesamiento Map-Reduce opera de forma local/simulada por particiones anuales y no sobre un clúster distribuido.