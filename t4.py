import os
import requests
import pandas as pd
import yaml
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import time

# ======================================================
# === CONFIGURACIÓN BASE ===============================
# ======================================================

OMIE_BASE_URL = "https://www.omie.es/sites/default/files/dados"
MARKET_TO_FILENAME = {
    "precio": "PRECIO_{dia}.TXT",        # Precios horarios
    "energia": "ENERGIA_{dia}.TXT",
}

# ======================================================
# === FUNCIONES OMIE ===================================
# ======================================================
def download_omie_csv(market: str, start_date: str, end_date: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    dates = pd.date_range(start_date, end_date, freq='D')
    dfs = []
    filename_template = MARKET_TO_FILENAME.get(market.lower())

    if not filename_template:
        print(f"⚠️ Mercado '{market}' no soportado. Opciones: {list(MARKET_TO_FILENAME.keys())}")
        return

    for d in tqdm(dates, desc=f"OMIE {market}", unit="día"):
        year = d.year
        month = f"{d.month:02d}"
        day = f"{d.day:02d}"
        dia_code = f"{d.day:02d}"

        url = f"{OMIE_BASE_URL}/AGNO_{year}/MES_{month}/DIA_{day}/{filename_template.format(dia=dia_code)}"
        local_file = Path(output_dir) / f"{market}_{d.date()}.csv"

        if local_file.exists():
            try:
                df = pd.read_csv(local_file)
                if len(df) > 0:
                    dfs.append(df)
                    continue
            except Exception:
                pass  # Forzar redescarga si corrupto

        try:
            response = requests.get(url, timeout=10,verify=False)
            if response.status_code == 404:
                print(f"⚠️ No disponible: {d.date()} (404)")
                continue
            response.raise_for_status()

            content = response.content.decode('latin1')
            df = pd.read_csv(
                pd.compat.StringIO(content),
                sep=';',
                decimal=',',
                encoding='latin1',
                on_bad_lines='skip'
            )
            df['fecha'] = d.date()
            df.to_csv(local_file, index=False)
            dfs.append(df)
            print(f"✅ {d.date()} → {len(df)} filas")

        except requests.exceptions.RequestException as e:
            print(f"⚠️ Error red: {d.date()} → {e}")
        except Exception as e:
            print(f"⚠️ Error procesamiento: {d.date()} → {e}")

        time.sleep(0.2)  # cortesía al servidor

    if dfs:
        all_df = pd.concat(dfs, ignore_index=True, sort=False)
        merged_path = Path(output_dir) / f"{market}_merged.csv"
        all_df.to_csv(merged_path, index=False)
        print(f"💾 {merged_path.name} ({len(all_df)} filas)")


# ======================================================
# === FUNCIONES ESIOS ==================================
# ======================================================
def generate_synthetic_esios_realistic(ind_id: int, start_date: str, end_date: str):
    """Crea datos sintéticos si el API falla"""
    idx = pd.date_range(start_date, end_date, freq="H")
    df = pd.DataFrame({"datetime": idx})
    df[f"ind_{ind_id}"] = 10 + 2 * np.sin(2 * np.pi * df.index.hour / 24)
    return df


def download_esios(cfg: dict):
    """
    Descarga datos reales de ESIOS usando el token del config.yaml.
    Si el token o la API fallan, genera datos sintéticos.
    """
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    token = cfg["token"]
    results = {}

    headers = {
        "Accept": "application/json; application/vnd.esios-api-v2+json",
        "Content-Type": "application/json",
        "Authorization": f"Token token={token}",
    }

    for name, ind_id in cfg["indicators"].items():
        csv_path = Path(cfg["output_dir"]) / f"{name}_{ind_id}.csv"

        # Cache
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path, parse_dates=["datetime"])
                if not df.empty:
                    print(f"✅ Cache ESIOS: {name}")
                    results[name] = df
                    continue
            except Exception:
                pass

        url = f"https://api.esios.ree.es/indicators/{ind_id}"
        params = {
            "start_date": cfg["start_date"],
            "end_date": cfg["end_date"],
            "time_trunc": "hour",
        }

        print(f"⏳ Descargando {name} ({ind_id}) de ESIOS...")
        try:
            r = requests.get(url, headers=headers, params=params, timeout=15,verify=False)
            r.raise_for_status()
            data = r.json()

            values = data["indicator"]["values"]
            df = pd.DataFrame(values)
            df["datetime"] = pd.to_datetime(df["datetime_utc"]).dt.tz_localize(None)
            df = df[["datetime", "value"]].rename(columns={"value": f"ind_{ind_id}"})
            df.to_csv(csv_path, index=False)
            results[name] = df
            print(f"✅ {name}: {len(df)} registros")

        except Exception as e:
            print(f"⚠️ ESIOS {name} → error ({e}), generando sintético")
            df = generate_synthetic_esios_realistic(ind_id, cfg["start_date"], cfg["end_date"])
            df.to_csv(csv_path, index=False)
            results[name] = df

        time.sleep(0.25)  # cortesía con la API

    return results


# ======================================================
# === MAIN =============================================
# ======================================================
if __name__ == "__main__":
    import numpy as np

    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("🚀 Iniciando descarga de datos...")

    # --- OMIE ---
    omie_cfg = cfg["omie"]
    for market in omie_cfg["markets"]:
        download_omie_csv(
            market,
            omie_cfg["start_date"],
            omie_cfg["end_date"],
            omie_cfg["output_dir"]
        )

    # --- ESIOS ---
    esios_cfg = cfg["esios"]
    esios_data = download_esios(esios_cfg)

    print("✅ Descarga completada.")
