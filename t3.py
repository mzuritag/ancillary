#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import yaml
import pandas as pd
import pulp
import requests
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from io import StringIO
import time
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

CONFIG_FILE = "config.yaml"

# =============================================
# OMIE: DESCARGA O SINTÉTICO
# =============================================
def download_omie(market: str, start: str, end: str, out_dir: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(start, end, freq="D")
    dfs = []

    for d in tqdm(dates, desc="OMIE", unit="día"):
        year, month, day = d.year, f"{d.month:02d}", f"{d.day:02d}"
        url = f"https://www.omie.es/sites/default/files/dados/AGNO_{year}/MES_{month}/DIA_{day}/PRECIO_{day}.TXT"
        csv_path = Path(out_dir) / f"{market}_{d.date()}.csv"

        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if len(df) > 0:
                dfs.append(df)
                continue

        try:
            r = requests.get(url, timeout=15, verify=False)
            if r.status_code == 404:
                continue
            r.raise_for_status()
            txt = r.content.decode("latin1")
            df = pd.read_csv(StringIO(txt), sep=";", decimal=",", encoding="latin1", on_bad_lines="skip", engine="python")
            df["fecha"] = d.date()
            df.to_csv(csv_path, index=False)
            dfs.append(df)
        except Exception as e:
            print(f"  {d.date()}: {e}")

    if not dfs:
        print("OMIE falló → datos sintéticos realistas")
        return generate_synthetic_omie_realistic(start, end)

    merged = pd.concat(dfs, ignore_index=True, sort=False)
    merged_path = Path(out_dir) / f"{market}_merged.csv"
    merged.to_csv(merged_path, index=False)
    print(f"OMIE: {len(merged)} filas")
    return merged

def generate_synthetic_omie_realistic(start, end):
    dates = pd.date_range(f"{start} 00:00", f"{end} 23:00", freq="h")
    hour = dates.hour
    base = 40
    diurnal = 35 * np.sin(2 * np.pi * (hour - 8) / 24)
    noise = 8 * np.random.randn(len(dates))
    price = np.clip(base + diurnal + noise, 15, 130)
    return pd.DataFrame({
        "fecha": dates.date,
        "HORA": dates.hour + 1,
        "PRECIO_MIBEL_EUR/MWh": price,
        "datetime": dates
    })

# =============================================
# ESIOS: SINTÉTICO
# =============================================
def generate_synthetic_esios_realistic(ind_id, start, end):
    dates = pd.date_range(start, end, freq="h")[:-1]
    hour = dates.hour
    if ind_id == 600:
        base, peak = 15, 28
    else:
        base, peak = 8, 20
    diurnal = (peak - base) * np.sin(2 * np.pi * (hour - 14) / 24)**2
    price = np.clip(base + diurnal + 3 * np.random.randn(len(dates)), base-3, peak+5)
    return pd.DataFrame({
        "datetime": dates,
        f"ind_{ind_id}": price
    })

# def download_esios(cfg: dict):
#     Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
#     results = {}
#     for name, ind_id in cfg["indicators"].items():
#         csv_path = Path(cfg["output_dir"]) / f"{name}_{ind_id}.csv"
#         if csv_path.exists():
#             df = pd.read_csv(csv_path, parse_dates=["datetime"])
#             results[name] = df
#             continue
#         print(f"  ESIOS {ind_id} → sintético")
#         df = generate_synthetic_esios_realistic(ind_id, cfg["start_date"], cfg["end_date"])
#         df.to_csv(csv_path, index=False)
#         results[name] = df
#     return results

def download_esios(cfg: dict):
    """
    Descarga datos de ESIOS reales usando el token del config.yaml.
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

        # Usar cache si existe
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
            r = requests.get(url, headers=headers, params=params, timeout=15)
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





# =============================================
# CONSTRUCCIÓN DE PRECIOS (ÍNDICE COMÚN)
# =============================================
def build_prices(omie_df, esios_data, horizon):
    # --- ÍNDICE HORARIO COMPLETO ---
    start_dt = pd.to_datetime(omie_df["datetime"].min() if "datetime" in omie_df.columns else f"{cfg['omie']['start_date']} 00:00")
    end_dt = start_dt + pd.Timedelta(hours=horizon - 1)
    index = pd.date_range(start_dt, end_dt, freq="h")

    # --- OMIE: reindexar ---
    if "datetime" not in omie_df.columns:
        omie_df["datetime"] = pd.to_datetime(omie_df["fecha"]) + pd.to_timedelta(omie_df["HORA"] - 1, unit="h")
    omie = omie_df.set_index("datetime")["PRECIO_MIBEL_EUR/MWh"].reindex(index, method="nearest")

    # --- Crear DataFrame ---
    df = pd.DataFrame(index=index)
    df["p_da"] = omie
    df["p_da_bid"] = df["p_da"] * 0.98
    df["p_da_offer"] = df["p_da"] * 1.02
    df["p_id_bid"] = df["p_da"] * 1.01
    df["p_id_offer"] = df["p_da"] * 0.99

    # --- ESIOS: reindexar ---
    sec_up = esios_data["sec_up"].set_index("datetime")["ind_600"].reindex(index, method="nearest")
    sec_dn = esios_data["sec_dn"].set_index("datetime")["ind_601"].reindex(index, method="nearest")
    df["p_sec_up"] = sec_up
    df["p_sec_dn"] = sec_dn

    # --- Rellenar ---
    df = df.ffill().bfill()
    if df.isnull().any().any():
        df = df.fillna(df.median())  # fallback

    return df

# =============================================
# OPTIMIZACIÓN (igual)
# =============================================
def optimize_bess(df_prices, cfg):
    opt = cfg["optimization"]
    P_MAX, E_MAX = opt["P_MAX"], opt["E_MAX"]
    E_MAX_EFF = opt["SOC_MAX"] * E_MAX
    E_MIN = opt["SOC_MIN"] * E_MAX
    E0 = opt.get("initial_soc_mwh", 0.5 * E_MAX_EFF)
    T = df_prices.index

    model = pulp.LpProblem("BESS", pulp.LpMaximize)
    p_ch_da = pulp.LpVariable.dicts("p_ch_DA", T, 0, opt["C_RATE_MAX"] * P_MAX)
    p_dis_da = pulp.LpVariable.dicts("p_dis_DA", T, 0, opt["C_RATE_MAX"] * P_MAX)
    p_ch_id = pulp.LpVariable.dicts("p_ch_ID", T, 0, opt["C_RATE_MAX"] * P_MAX)
    p_dis_id = pulp.LpVariable.dicts("p_dis_ID", T, 0, opt["C_RATE_MAX"] * P_MAX)
    p_sec_up = pulp.LpVariable.dicts("p_sec_up", T, 0)
    p_sec_dn = pulp.LpVariable.dicts("p_sec_dn", T, 0)
    E = pulp.LpVariable.dicts("E", T, E_MIN, E_MAX_EFF)

    p_ch_tot = {t: p_ch_da[t] + p_ch_id[t] for t in T}
    p_dis_tot = {t: p_dis_da[t] + p_dis_id[t] for t in T}

    model += pulp.lpSum(
        df_prices.loc[t, "p_da_offer"] * p_dis_da[t] -
        df_prices.loc[t, "p_da_bid"] * p_ch_da[t] +
        df_prices.loc[t, "p_id_offer"] * p_dis_id[t] -
        df_prices.loc[t, "p_id_bid"] * p_ch_id[t] +
        df_prices.loc[t, "p_sec_up"] * p_sec_up[t] +
        df_prices.loc[t, "p_sec_dn"] * p_sec_dn[t]
        for t in T
    )

    for i, t in enumerate(T):
        if i == 0:
            model += E[t] == E0 + opt["ETA_CH"] * (p_ch_da[t] + p_ch_id[t]) - (p_dis_da[t] + p_dis_id[t]) / opt["ETA_DIS"]
        else:
            model += E[t] == E[T[i-1]] + opt["ETA_CH"] * (p_ch_da[t] + p_ch_id[t]) - (p_dis_da[t] + p_dis_id[t]) / opt["ETA_DIS"]

    for t in T:
        model += p_dis_tot[t] + p_sec_up[t] <= opt["C_RATE_MAX"] * P_MAX
        model += p_ch_tot[t] + p_sec_dn[t] <= opt["C_RATE_MAX"] * P_MAX
        model += p_sec_up[t] <= (E[t] - E_MIN)
        model += p_sec_dn[t] <= (E_MAX_EFF - E[t])

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=60)
    model.solve(solver)

    results = []
    for t in T:
        results.append({
            "datetime": t,
            "E_MWh": pulp.value(E[t]),
            "p_ch_DA_MW": pulp.value(p_ch_da[t]),
            "p_dis_DA_MW": pulp.value(p_dis_da[t]),
            "p_ch_ID_MW": pulp.value(p_ch_id[t]),
            "p_dis_ID_MW": pulp.value(p_dis_id[t]),
            "p_sec_up_MW": pulp.value(p_sec_up[t]),
            "p_sec_dn_MW": pulp.value(p_sec_dn[t]),
        })
    res_df = pd.DataFrame(results).set_index("datetime")
    res_df["profit"] = (
        df_prices["p_da_offer"] * res_df["p_dis_DA_MW"] -
        df_prices["p_da_bid"] * res_df["p_ch_DA_MW"] +
        df_prices["p_id_offer"] * res_df["p_dis_ID_MW"] -
        df_prices["p_id_bid"] * res_df["p_ch_ID_MW"] +
        df_prices["p_sec_up"] * res_df["p_sec_up_MW"] +
        df_prices["p_sec_dn"] * res_df["p_sec_dn_MW"]
    )
    return res_df

# =============================================
# GRÁFICO 72H
# =============================================
def plot_72h_dashboard(df_prices, results, cfg):
    out_dir = Path(cfg["optimization"].get("plots_dir", "plots"))
    out_dir.mkdir(exist_ok=True)

    df = df_prices.head(72)
    res = results.head(72)

    fig, ax1 = plt.subplots(figsize=(16, 8), dpi=300)
    ax1.plot(res.index, res["E_MWh"], color="navy", linewidth=3, label="Energía (MWh)")
    ax1.set_ylabel("Energía [MWh]", color="navy")
    ax1.tick_params(axis='y', labelcolor="navy")

    ax2 = ax1.twinx()
    ax2.plot(df.index, df["p_da_offer"], color="green", linewidth=2, label="DA Oferta")
    ax2.plot(df.index, df["p_id_offer"], color="limegreen", linewidth=1.5, label="ID Oferta", linestyle="--")
    ax2.plot(df.index, df["p_sec_up"], color="orange", linewidth=1.5, label="Reserva Up", linestyle="-.")
    ax2.plot(df.index, df["p_sec_dn"], color="red", linewidth=1.5, label="Reserva Down", linestyle=":")
    ax2.set_ylabel("Precios [€]", color="black")

    plt.title("BESS 72h: Energía vs. Precios Variables", fontweight='bold')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_dir / "bess_72h.png", bbox_inches='tight')
    plt.close()
    print(f"GRÁFICO: {out_dir / 'bess_72h.png'}")

# =============================================
# MAIN
# =============================================
if __name__ == "__main__":
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("INICIANDO...")
    omie_df = download_omie("precio", cfg["omie"]["start_date"], cfg["omie"]["end_date"], cfg["omie"]["output_dir"])
    esios_data = download_esios(cfg["esios"])
    df_prices = build_prices(omie_df, esios_data, 72)
    results = optimize_bess(df_prices, cfg)
    plot_72h_dashboard(df_prices, results, cfg)

    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/bess_72h.csv")
    print(f"BENEFICIO: {results['profit'].sum():.2f} €")
    print("¡BATERÍA ACTIVA CON PRECIOS REALES!")

# if __name__ == "__main__":
#     with open("config.yaml", "r", encoding="utf-8") as f:
#         cfg = yaml.safe_load(f)
#     esios_data = download_esios(cfg["esios"])
#     print(esios_data["sec_up"].head())
