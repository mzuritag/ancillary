import requests
import pandas as pd
import os

# =========================
# CONFIGURACIÓN
# =========================
API_KEY = "94194f086ce123d1b795e48e5daac827e996436f0b6d23494038dbd6c97e6d47" 
HEADERS = {
    "Accept": "application/json; application/vnd.esios-api-v1+json",
    "Content-Type": "application/json",
    "x-api-key": API_KEY
}
BASE_URL = "https://api.esios.ree.es"
OUTPUT_FOLDER = "esios_data"  # Carpeta donde se guardarán los CSV

# Crear carpeta si no existe
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =========================
# 1. Obtener lista de indicadores
# =========================
def get_indicators(locale="es"):
    url = f"{BASE_URL}/indicators"
    params = {"locale": locale}
    response = requests.get(url, headers=HEADERS, params=params,verify=False)
    response.raise_for_status()
    return response.json()["indicators"]

# =========================
# 2. Descargar valores de un indicador
# =========================
def get_indicator_values(indicator_id):
    url = f"{BASE_URL}/indicators/{indicator_id}/values"
    response = requests.get(url, headers=HEADERS,verify=False)
    response.raise_for_status()
    data = response.json()["values"]
    df = pd.DataFrame(data)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.set_index("datetime", inplace=True)
    return df

# =========================
# 3. Guardar DataFrame en CSV
# =========================
def save_to_csv(df, name):
    filename = os.path.join(OUTPUT_FOLDER, f"{name}.csv")
    df.to_csv(filename, encoding="utf-8-sig")
    print(f"Guardado: {filename}")

# =========================
# EJEMPLO DE USO
# =========================
if __name__ == "__main__":
    indicators = get_indicators()
    print("Indicadores disponibles:")
    for ind in indicators:
        print(f"{ind['id']}: {ind['name']}")

    # Descargar todos los indicadores y guardar en CSV
    for ind in indicators:
        try:
            df = get_indicator_values(ind["id"])
            save_to_csv(df, ind["name"])
        except Exception as e:
            print(f"Error al descargar {ind['name']}: {e}")

    print("¡Descarga completa!")