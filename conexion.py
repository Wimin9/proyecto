import json
import sqlite3
import numpy as np
import pandas as pd


def fmt_periodo(anio_min: int, anio_max: int) -> str:
    return f"{anio_min}–{anio_max}" if anio_min != anio_max else f"{anio_min}"


def ejecutar_pipeline_csv(
    csv_jugadores: str = "club_america_dataset_jugadores-v10.csv",
    csv_v5: str = "Historial_Partidos_Club_America-v5.csv",
    csv_v15: str = "Historial_Partidos_America_2000_2026-v15.csv",
    db_path: str = "club_america_csv.db",
    json_out: str = "datos_tablero.json",
    js_out: str = "datos_tablero.js",
) -> dict:
    # 1. EXTRACCIÓN Y LIMPIEZA (ETL)
    df_jug = pd.read_csv(csv_jugadores)
    for col in ["anio", "pj", "pt", "goles_o_ge", "asistencias", "tarjetas"]:
        df_jug[col] = pd.to_numeric(df_jug[col], errors="coerce").fillna(0).astype(int)

    df_jug["jugador"] = df_jug["jugador"].astype(str).str.strip()
    df_jug["posicion"] = df_jug["posicion"].astype(str).str.strip()

    df_v5_raw = pd.read_csv(csv_v5)
    df_v5_clean = pd.DataFrame(
        [
            {
                "torneo_liga": str(df_v5_raw.iloc[i, 0]).strip(),
                "hoja": str(df_v5_raw.iloc[i, 1]).strip(),
            }
            for i in range(3, min(28, len(df_v5_raw)))
        ]
    )

    df_v15_raw = pd.read_csv(csv_v15)
    df_v15_clean = pd.DataFrame(
        [
            {
                "anio": str(df_v15_raw.iloc[i, 0]).strip(),
                "competicion": str(df_v15_raw.iloc[i, 1]).strip(),
            }
            for i in range(4, min(74, len(df_v15_raw)))
        ]
    )

    # 2. MAP (emitir registros normalizados)
    mapped_rows = []
    for _, r in df_jug.iterrows():
        es_gk = r["posicion"].lower() == "portero"
        goles = 0 if es_gk else int(r["goles_o_ge"])
        ge = int(r["goles_o_ge"]) if es_gk else 0
        asist = 0 if es_gk else int(r["asistencias"])
        mapped_rows.append(
            {
                "jugador": r["jugador"],
                "posicion": r["posicion"],
                "es_gk": es_gk,
                "anio": int(r["anio"]),
                "pj": int(r["pj"]),
                "pt": int(r["pt"]),
                "goles": goles,
                "ge": ge,
                "asistencias": asist,
                "ga": goles + asist,
                "tarjetas": int(r["tarjetas"]),
            }
        )

    df_mapped = pd.DataFrame(mapped_rows)

    # 3. REDUCE (consolidar métricas por jugador y posición)
    df_reduced = df_mapped.groupby(["jugador", "posicion", "es_gk"], as_index=False).agg(
        anio_min=("anio", "min"),
        anio_max=("anio", "max"),
        pj=("pj", "sum"),
        pt=("pt", "sum"),
        goles=("goles", "sum"),
        ge=("ge", "sum"),
        asistencias=("asistencias", "sum"),
        ga=("ga", "sum"),
        tarjetas=("tarjetas", "sum"),
    )

    df_reduced["ratio_g_pj"] = np.where(
        df_reduced["pj"] > 0, np.round(df_reduced["goles"] / df_reduced["pj"], 2), 0.0
    )
    df_reduced["ratio_ge_pj"] = np.where(
        df_reduced["pj"] > 0, np.round(df_reduced["ge"] / df_reduced["pj"], 2), 0.0
    )
    df_reduced["pct_titular"] = np.where(
        df_reduced["pj"] > 0, np.round((df_reduced["pt"] / df_reduced["pj"]) * 100, 1), 0.0
    )

    # 4. PERSISTENCIA EN SQLITE
    conn = sqlite3.connect(db_path)
    df_jug.to_sql("jugadores_apertura", conn, if_exists="replace", index=False)
    df_v5_clean.to_sql("catalogo_torneos_v5", conn, if_exists="replace", index=False)
    df_v15_clean.to_sql("catalogo_anio_competicion_v15", conn, if_exists="replace", index=False)
    df_reduced.to_sql("resumen_map_reduce_jugadores", conn, if_exists="replace", index=False)
    conn.close()

    # 5. CONSTRUCCIÓN DE CATÁLOGO DINÁMICO DESDE MAP-REDUCE
    campo = df_reduced[~df_reduced["es_gk"]].copy()
    porteros = df_reduced[df_reduced["es_gk"] & (df_reduced["pj"] >= 30)].copy()

    top_ga = campo.sort_values("ga", ascending=False).head(6)
    top_med = campo[campo["posicion"] == "Centrocampista"].sort_values(["pt", "ga"], ascending=False).head(6)
    top_def = campo[campo["posicion"] == "Defensa"].sort_values(["pt", "ga"], ascending=False).head(5)
    top_gk = porteros.sort_values("ratio_ge_pj", ascending=True).head(5)

    players_catalog_csv = {
        "ga": {
            "chartTitle": "Líderes en Goles + Asistencias en Apertura (Generado con Map-Reduce desde CSV)",
            "labels": top_ga["jugador"].tolist(),
            "dataset1Label": "Goles",
            "dataset1": top_ga["goles"].tolist(),
            "dataset2Label": "Asistencias",
            "dataset2": top_ga["asistencias"].tolist(),
            "cards": [
                {
                    "rank": i + 1,
                    "name": r["jugador"],
                    "period": fmt_periodo(int(r["anio_min"]), int(r["anio_max"])),
                    "mainStat": f"{int(r['ga'])} G+A",
                    "subStat": f"{int(r['goles'])} Goles • {int(r['asistencias'])} Asistencias en {int(r['pj'])} PJ",
                    "badge": f"{r['ratio_g_pj']:.2f} G/PJ",
                }
                for i, (_, r) in enumerate(top_ga.head(5).iterrows())
            ],
        },
        "mfc": {
            "chartTitle": "Centrocampistas Más Destacados (Titularidades y G+A — CSV Map-Reduce)",
            "labels": top_med["jugador"].tolist(),
            "dataset1Label": "Partidos Titular (PT)",
            "dataset1": top_med["pt"].tolist(),
            "dataset2Label": "Goles + Asistencias",
            "dataset2": top_med["ga"].tolist(),
            "cards": [
                {
                    "rank": i + 1,
                    "name": r["jugador"],
                    "period": fmt_periodo(int(r["anio_min"]), int(r["anio_max"])),
                    "mainStat": f"{int(r['pt'])} PT",
                    "subStat": f"{int(r['pj'])} PJ • {int(r['ga'])} G+A ({int(r['goles'])}G / {int(r['asistencias'])}A)",
                    "badge": f"{r['pct_titular']:.1f}% Titularidad",
                }
                for i, (_, r) in enumerate(top_med.head(5).iterrows())
            ],
        },
        "dfc": {
            "chartTitle": "Defensas Más Destacados por Titularidad y Aporte (CSV Map-Reduce)",
            "labels": top_def["jugador"].tolist(),
            "dataset1Label": "Partidos Titular (PT)",
            "dataset1": top_def["pt"].tolist(),
            "dataset2Label": "Goles + Asistencias",
            "dataset2": top_def["ga"].tolist(),
            "cards": [
                {
                    "rank": i + 1,
                    "name": r["jugador"],
                    "period": fmt_periodo(int(r["anio_min"]), int(r["anio_max"])),
                    "mainStat": f"{int(r['pt'])} PT",
                    "subStat": f"{int(r['pj'])} PJ • {int(r['ga'])} G+A • {int(r['tarjetas'])} Tarjetas",
                    "badge": f"{r['pct_titular']:.1f}% Titularidad",
                }
                for i, (_, r) in enumerate(top_def.head(5).iterrows())
            ],
        },
        "gk": {
            "chartTitle": "Solidez en Portería — Goles Encajados / PJ (CSV Map-Reduce)",
            "labels": top_gk["jugador"].tolist(),
            "dataset1Label": "Goles Encajados / PJ",
            "dataset1": top_gk["ratio_ge_pj"].tolist(),
            "dataset2Label": None,
            "cards": [
                {
                    "rank": i + 1,
                    "name": r["jugador"],
                    "period": fmt_periodo(int(r["anio_min"]), int(r["anio_max"])),
                    "mainStat": f"{r['ratio_ge_pj']:.2f} GE/PJ",
                    "subStat": f"{int(r['pj'])} PJ • {int(r['pt'])} PT • {int(r['ge'])} GE",
                    "badge": f"{r['pct_titular']:.1f}% Titularidad",
                }
                for i, (_, r) in enumerate(top_gk.head(5).iterrows())
            ],
        },
    }

    payload = {
        "metadata": {
            "pipeline": "ETL (pandas) -> SQLite -> Map-Reduce -> JSON/JS",
            "db_sqlite": db_path,
            "registros_jugadores_csv": int(len(df_jug)),
            "jugadores_reducidos": int(len(df_reduced)),
            "torneos_v5": int(len(df_v5_clean)),
            "desgloses_v15": int(len(df_v15_clean)),
        },
        "playersCatalog": players_catalog_csv,
    }

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(js_out, "w", encoding="utf-8") as f:
        f.write("window.DATOS_PROYECTO_CSV = " + json.dumps(payload, ensure_ascii=False, indent=2) + ";
")

    print(f"Listo: {db_path}, {json_out} y {js_out} generados con {len(df_jug)} registros de jugadores.")
    return payload


if __name__ == "__main__":
    ejecutar_pipeline_csv()
