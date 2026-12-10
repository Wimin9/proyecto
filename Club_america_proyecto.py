"""
================================================================================
PROYECTO DE CIENCIA DE DATOS: ANÁLISIS HISTÓRICO DEL CLUB AMÉRICA (2000–2026)
================================================================================
Cumplimiento de Temario Técnico:
  1. Programación con Python: Sintaxis básica, operadores aritméticos/lógicos,
     estructuras de control (if/elif/else, for, while, try/except), tipos
     estructurados (listas, tuplas, diccionarios, conjuntos), funciones y POO.
  2. Almacenamiento y Estructura de Datos: Datos estructurados, SQLite (Base
     de datos relacional embebida), bibliotecas para datos (pandas, numpy),
     procesamiento en lotes / simulación distribuida (MapReduce) y Web Scraping.
  3. Aprendizaje Automático (Machine Learning):
     - Aprendizaje Supervisado: Regresión Lineal / Random Forest para predecir
       puntos y efectividad anual a partir de métricas ofensivas/defensivas,
       y Clasificación para predecir victoria/empate/derrota.
     - Aprendizaje No Supervisado: Clustering K-Means para segmentar tanto
       las temporadas históricas (Época Dorada vs. Transición) como los perfiles
       de jugadores (Goleadores, Creadores, Pilares Defensivos).
================================================================================
"""

import os
import sqlite3
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Bibliotecas opcionales para Web Scraping (con respaldo limpio si no hay red)
try:
    import urllib.request
    from bs4 import BeautifulSoup
    SCRAPING_DISPONIBLE = True
except ImportError:
    SCRAPING_DISPONIBLE = False


# ==============================================================================
# 1. PROGRAMACIÓN ORIENTADA A OBJETOS (POO) Y TIPOS ESTRUCTURADOS
# ==============================================================================
@dataclass
class JugadorEstadistica:
    """Representa la ficha estructurada de un futbolista del Club América."""
    nombre: str
    posicion: str
    nacionalidad: str
    anios_activos: Tuple[int, int]  # Tipo estructurado: Tupla inmutable
    pj: int
    pt: int
    goles_o_ge: int
    asistencias: int
    tarjetas: int

    @property
    def participaciones_gol(self) -> int:
        """Operador aritmético para calcular G + A en jugadores de campo."""
        if self.posicion == "Portero":
            return 0
        return self.goles_o_ge + self.asistencias

    @property
    def promedio_por_partido(self) -> float:
        """Calcula goles/PJ (campo) o goles encajados/PJ (portero)."""
        if self.pj == 0:
            return 0.0
        return round(self.goles_o_ge / self.pj, 2)


class AnalizadorClubAmerica:
    """
    Clase principal que encapsula la carga, limpieza, almacenamiento en base
    de datos SQLite, análisis estadístico y modelos de Machine Learning.
    """

    def __init__(
        self,
        archivo_general: str = "Historial_Partidos_America_2000_2026-v15.csv",
        archivo_torneos: str = "Historial_Partidos_Club_America-v5.csv",
        archivo_jugadores: str = "club_america_dataset_jugadores-v10.csv",
        db_path: str = "club_america_historico.db"
    ) -> None:
        self.archivo_general = archivo_general
        self.archivo_torneos = archivo_torneos
        self.archivo_jugadores = archivo_jugadores
        self.db_path = db_path

        # Estructuras de datos internas
        self.df_partidos: pd.DataFrame = pd.DataFrame()
        self.df_clausuras: pd.DataFrame = pd.DataFrame()
        self.df_jugadores: pd.DataFrame = pd.DataFrame()
        self.competiciones_unicas: set = set()  # Tipo estructurado: Conjunto (set)
        self.resultados_ml: Dict[str, object] = {}  # Tipo estructurado: Diccionario

    @staticmethod
    def _leer_csv(ruta: str) -> pd.DataFrame:
        """Lee un archivo CSV probando codificaciones habituales."""
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return pd.read_csv(ruta, encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(ruta)

    # --------------------------------------------------------------------------
    # 2. PROCESAMIENTO Y LIMPIEZA DE DATOS ESTRUCTURADOS
    # --------------------------------------------------------------------------
    def cargar_y_procesar_datos(self) -> None:
        """Carga los 3 archivos CSV, limpia nulos y calcula KPIs."""
        try:
            # 1) Historial General 2000–2026
            df_g = self._leer_csv(self.archivo_general)
            df_g = df_g.dropna(subset=["Fecha"]).copy()
            df_g["Año"] = pd.to_numeric(df_g["Año"], errors="coerce")
            df_g["GF América"] = pd.to_numeric(df_g["GF América"], errors="coerce")
            df_g["GC América"] = pd.to_numeric(df_g["GC América"], errors="coerce")
            df_g = df_g.dropna(subset=["Año", "GF América", "GC América"]).copy()
            df_g["Año"] = df_g["Año"].astype(int)
            df_g["GF América"] = df_g["GF América"].astype(int)
            df_g["GC América"] = df_g["GC América"].astype(int)
            df_g["Dif"] = df_g["GF América"] - df_g["GC América"]

            # Uso de estructuras de control y mapeo de puntos
            mapa_puntos = {"Victoria": 3, "Empate": 1, "Derrota": 0}
            df_g["Puntos"] = df_g["Resultado"].map(mapa_puntos).fillna(0).astype(int)
            df_g["Es_Oficial"] = df_g["Liga / Copa"] != "Amistosos de clubes"
            self.df_partidos = df_g
            self.competiciones_unicas = set(df_g["Liga / Copa"].dropna().unique())

            # 2) Historial de Torneos Clausura / Verano
            df_t = self._leer_csv(self.archivo_torneos)
            self.df_clausuras = df_t.dropna(subset=["Fecha"]).copy()

            # 3) Dataset de Jugadores (Apertura 1996–2026)
            df_j = self._leer_csv(self.archivo_jugadores)
            for col in ("pj", "pt", "goles_o_ge", "asistencias", "tarjetas"):
                if col in df_j.columns:
                    df_j[col] = pd.to_numeric(df_j[col], errors="coerce").fillna(0).astype(int)
            df_j["g_plus_a"] = np.where(
                df_j["posicion"] == "Portero",
                0,
                df_j["goles_o_ge"] + df_j["asistencias"]
            )
            self.df_jugadores = df_j
            print(
                f"[OK] Datos CSV cargados: {len(self.df_partidos)} partidos generales, "
                f"{len(self.df_clausuras)} partidos Clausura y "
                f"{len(self.df_jugadores)} registros de jugadores."
            )
        except FileNotFoundError as exc:
            print(f"[AVISO] Archivo CSV no encontrado ({exc}). Verifica las rutas.")
        except Exception as exc:
            print(f"[ERROR] Ocurrió un problema durante el procesamiento: {exc}")

    # --------------------------------------------------------------------------
    # 3. ALMACENAMIENTO EN BASE DE DATOS RELACIONAL (SQLite)
    # --------------------------------------------------------------------------
    def guardar_en_base_de_datos(self) -> None:
        """Persiste los DataFrames limpios en una base de datos SQLite local."""
        if self.df_partidos.empty:
            return
        with sqlite3.connect(self.db_path) as conn:
            self.df_partidos.to_sql("partidos_historicos", conn, if_exists="replace", index=False)
            self.df_clausuras.to_sql("torneos_clausura", conn, if_exists="replace", index=False)
            self.df_jugadores.to_sql("planteles_jugadores", conn, if_exists="replace", index=False)
        print(f"[OK] Base de datos SQLite generada exitosamente en: {self.db_path}")

    # --------------------------------------------------------------------------
    # 4. PROCESAMIENTO DISTRIBUIDO SIMULADO (PATRÓN MAP-REDUCE)
    # --------------------------------------------------------------------------
    def procesar_map_reduce_anual(self) -> pd.DataFrame:
        """
        Simula un flujo distribuido Map-Reduce particionando los partidos por año
        (Mapper) y consolidando métricas de rendimiento (Reducer).
        """
        # Fase MAP: dividir el dataset en particiones por año
        particiones: Dict[int, pd.DataFrame] = {
            anio: grupo
            for anio, grupo in self.df_partidos[self.df_partidos["Es_Oficial"]].groupby("Año")
        }

        # Fase REDUCE: agregar métricas de cada nodo/partición
        registros_reducidos: List[Dict[str, object]] = []
        for anio, df_nodo in sorted(particiones.items()):
            pj = len(df_nodo)
            v = int((df_nodo["Resultado"] == "Victoria").sum())
            e = int((df_nodo["Resultado"] == "Empate").sum())
            d = int((df_nodo["Resultado"] == "Derrota").sum())
            gf = int(df_nodo["GF América"].sum())
            gc = int(df_nodo["GC América"].sum())
            pts = int(df_nodo["Puntos"].sum())
            efectividad = round((pts / (pj * 3)) * 100, 2) if pj > 0 else 0.0

            registros_reducidos.append({
                "Año": anio,
                "PJ": pj,
                "V": v,
                "E": e,
                "D": d,
                "GF": gf,
                "GC": gc,
                "Dif": gf - gc,
                "Puntos": pts,
                "Efectividad_%": efectividad
            })

        return pd.DataFrame(registros_reducidos)

    # --------------------------------------------------------------------------
    # 5. WEB SCRAPING DE REFERENCIA (EXTRACCIÓN DE METADATOS EXTERNOS)
    # --------------------------------------------------------------------------
    @staticmethod
    def extraer_contexto_web(url: str = "https://es.wikipedia.org/wiki/Club_Am%C3%A9rica") -> str:
        """
        Ejemplo funcional de Web Scraping con urllib y BeautifulSoup para
        enriquecer el contexto histórico del club (con manejo seguro de errores).
        """
        if not SCRAPING_DISPONIBLE:
            return "Módulo BeautifulSoup no instalado; usando metadatos locales."
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                soup = BeautifulSoup(resp.read().decode("utf-8", errors="ignore"), "html.parser")
                titulo = soup.find("h1").get_text(strip=True) if soup.find("h1") else "Club América"
                return f"Fuente web verificada: {titulo}"
        except Exception:
            return "Sin conexión externa activa; operando 100% con datasets locales."

    # --------------------------------------------------------------------------
    # 6. APRENDIZAJE AUTOMÁTICO (SUPERVISADO Y NO SUPERVISADO)
    # --------------------------------------------------------------------------
    def ejecutar_modelos_ml(self, df_anual: pd.DataFrame) -> Dict[str, object]:
        """
        Entrena y evalúa:
          A) Aprendizaje Supervisado (Regresión y Clasificación).
          B) Aprendizaje No Supervisado (Clustering K-Means en temporadas y jugadores).
        """
        # --- A.1) SUPERVISED LEARNING: Regresión de Efectividad Anual ---
        df_valid = df_anual[df_anual["PJ"] >= 20].copy()
        X_reg = df_valid[["PJ", "GF", "GC", "Dif"]]
        y_reg = df_valid["Efectividad_%"]

        X_train, X_test, y_train, y_test = train_test_split(
            X_reg, y_reg, test_size=0.25, random_state=42
        )
        regresor = RandomForestRegressor(n_estimators=150, random_state=42)
        regresor.fit(X_train, y_train)
        pred_reg = regresor.predict(X_test)
        r2 = round(r2_score(y_test, pred_reg), 3)

        # --- A.2) SUPERVISED LEARNING: Clasificación de Resultado de Partido ---
        df_m = self.df_partidos[self.df_partidos["Es_Oficial"]].copy()
        df_m["Es_Local"] = (df_m["Condición"] == "Local").astype(int)
        df_m["Es_LigaMX"] = (df_m["Liga / Copa"] == "México: Liga MX").astype(int)
        X_clf = df_m[["Es_Local", "Es_LigaMX", "GF América", "GC América"]]
        y_clf = df_m["Resultado"]

        Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
            X_clf, y_clf, test_size=0.2, random_state=42
        )
        clasificador = RandomForestClassifier(n_estimators=100, random_state=42)
        clasificador.fit(Xc_tr, yc_tr)
        acc_clf = round(accuracy_score(yc_te, clasificador.predict(Xc_te)) * 100, 2)

        # --- B.1) UNSUPERVISED LEARNING: Clustering K-Means de Temporadas ---
        scaler = StandardScaler()
        features_temp = df_valid[["Efectividad_%", "GF", "GC", "Dif"]]
        X_scaled = scaler.fit_transform(features_temp)

        kmeans_temp = KMeans(n_clusters=3, random_state=42, n_init=10)
        df_valid["Cluster_ID"] = kmeans_temp.fit_predict(X_scaled)

        # Ordenar clusters de mayor a menor efectividad promedio
        orden_clusters = (
            df_valid.groupby("Cluster_ID")["Efectividad_%"]
            .mean()
            .sort_values(ascending=False)
            .index.tolist()
        )
        etiquetas_cluster = {
            orden_clusters[0]: "Época Dorada (Dominio Total)",
            orden_clusters[1]: "Competitividad Alta / Liguilla",
            orden_clusters[2]: "Transición / Reestructuración"
        }
        df_valid["Segmento_Historico"] = df_valid["Cluster_ID"].map(etiquetas_cluster)

        # --- B.2) UNSUPERVISED LEARNING: Clustering de Jugadores de Campo ---
        campo = self.df_jugadores[self.df_jugadores["posicion"] != "Portero"].copy()
        agg_jug = campo.groupby(["jugador", "posicion"], as_index=False).agg(
            pj=("pj", "sum"),
            pt=("pt", "sum"),
            goles=("goles_o_ge", "sum"),
            asist=("asistencias", "sum")
        )
        agg_jug = agg_jug[agg_jug["pj"] >= 30].copy()
        X_jug = scaler.fit_transform(agg_jug[["pt", "goles", "asist"]])
        kmeans_jug = KMeans(n_clusters=3, random_state=42, n_init=10)
        agg_jug["Perfil_Cluster"] = kmeans_jug.fit_predict(X_jug)

        self.resultados_ml = {
            "r2_regresion": r2,
            "accuracy_clasificador": acc_clf,
            "temporadas_clusterizadas": df_valid.sort_values(by="Efectividad_%", ascending=False),
            "jugadores_clusterizados": agg_jug
        }
        return self.resultados_ml

    # --------------------------------------------------------------------------
    # 7. GENERACIÓN DE REPORTE Y MEJOR 11 HISTÓRICO
    # --------------------------------------------------------------------------
    def obtener_mejor_once_historico(self) -> List[JugadorEstadistica]:
        """Construye objetos JugadorEstadistica con los líderes históricos por línea."""
        estrellas = [
            ("Guillermo Ochoa", "Portero", "México", (2004, 2022), 158, 158, 173, 0, 7),
            ("Paul Aguilar", "Defensa", "México", (2011, 2020), 195, 193, 10, 9, 48),
            ("Duilio Davino", "Defensa", "México", (1997, 2007), 145, 144, 4, 0, 40),
            ("Bruno Valdez", "Defensa", "Paraguay", (2015, 2022), 83, 76, 7, 6, 12),
            ("Miguel Layún", "Defensa", "México", (2009, 2023), 76, 57, 4, 9, 7),
            ("Germán Villa", "Centrocampista", "México", (1996, 2008), 160, 148, 5, 0, 65),
            ("Pável Pardo", "Centrocampista", "México", (1999, 2010), 144, 142, 14, 0, 41),
            ("Cuauhtémoc Blanco", "Centrocampista", "México", (1996, 2006), 108, 95, 52, 3, 42),
            ("Salvador Cabañas", "Delantero", "Paraguay", (2006, 2009), 54, 51, 34, 0, 3),
            ("Henry Martín", "Delantero", "México", (2018, 2026), 114, 83, 51, 24, 5),
            ("Oribe Peralta", "Delantero", "México", (2014, 2018), 77, 70, 30, 11, 14),
        ]
        return [JugadorEstadistica(*datos) for datos in estrellas]


if __name__ == "__main__":
    proyecto = AnalizadorClubAmerica()
    print(proyecto.extraer_contexto_web())
    proyecto.cargar_y_procesar_datos()

    if not proyecto.df_partidos.empty:
        proyecto.guardar_en_base_de_datos()
        resumen_anual = proyecto.procesar_map_reduce_anual()
        ml_out = proyecto.ejecutar_modelos_ml(resumen_anual)

        print("\n=== TOP 5 TEMPORADAS Y SEGMENTO NO SUPERVISADO (K-MEANS) ===")
        print(
            ml_out["temporadas_clusterizadas"][
                ["Año", "PJ", "V", "E", "D", "Dif", "Puntos", "Efectividad_%", "Segmento_Historico"]
            ].head(5).to_string(index=False)
        )
        print(f"\nR² Regresión Supervisada (Efectividad): {ml_out['r2_regresion']}")
        print(f"Precisión Clasificador Supervisado (Resultados): {ml_out['accuracy_clasificador']}%")

        print("\n=== 11 IDEAL HISTÓRICO (POO) ===")
        for jug in proyecto.obtener_mejor_once_historico():
            print(
                f"- {jug.nombre:20s} | {jug.posicion:14s} | PT: {jug.pt:3d} | "
                f"G+A: {jug.participaciones_gol:2d} | Prom: {jug.promedio_por_partido}"
            )
