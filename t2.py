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
# OMIE REAL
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
            try:
                df = pd.read_csv(csv_path)
                if len(df) > 0:
                    dfs.append(df)
                    continue
            except:
                pass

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

    if dfs:
        merged = pd.concat(dfs, ignore_index=True, sort=False)
        merged_path = Path(out_dir) / f"{market}_merged.csv"
        merged.to_csv(merged_path, index=False)
        print(f"OMIE: {len(merged)} filas")
        return merged
    else:
        print("OMIE falló → datos sintéticos")
        return generate_synthetic_omie(start, end)

def generate_synthetic_omie(start, end):
    dates = pd.date_range(f"{start} 00:00", f"{end} 23:00", freq="h")  # ← 'h' no 'H'
    np.random.seed(42)
    return pd.DataFrame({
        "fecha": dates.date,
        "HORA": dates.hour + 1,
        "PRECIO_MIBEL_EUR/MWh": 40 + 40 * np.random.rand(len(dates))
    })

# =============================================
# ESIOS SINTÉTICO (ALINEADO)
# =============================================
def generate_synthetic_esios(ind_id, start, end):
    dates = pd.date_range(start, end, freq="h")[:-1]  # ← 'h'
    base = 12 if ind_id == 600 else 10
    return pd.DataFrame({
        "datetime": dates,
        f"ind_{ind_id}": base + 3 * np.random.rand(len(dates))
    })

def download_esios(cfg: dict):
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    results = {}
    for name, ind_id in cfg["indicators"].items():
        csv_path = Path(cfg["output_dir"]) / f"{name}_{ind_id}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=["datetime"])
            results[name] = df
            continue
        print(f"  ESIOS {ind_id} no disponible → datos sintéticos")
        df = generate_synthetic_esios(ind_id, cfg["start_date"], cfg["end_date"])
        df.to_csv(csv_path, index=False)
        results[name] = df
    return results

# =============================================
# CONSTRUCCIÓN DE PRECIOS (SIN NaN)
# =============================================
def build_prices(omie_df, esios_data, horizon):
    omie = omie_df.copy()
    omie["hour"] = omie["HORA"].astype(int) - 1
    omie["datetime"] = pd.to_datetime(omie["fecha"]) + pd.to_timedelta(omie["hour"], unit="h")
    price_col = [c for c in omie.columns if "PRECIO" in c.upper()][0]
    omie = omie[["datetime", price_col]].rename(columns={price_col: "p_da"})

    # Precios DA/ID
    df = pd.DataFrame(index=omie["datetime"])
    df["p_da_bid"] = omie["p_da"] * 0.98
    df["p_da_offer"] = omie["p_da"] * 1.02
    df["p_id_bid"] = omie["p_da"] * 1.01
    df["p_id_offer"] = omie["p_da"] * 0.99

    # ESIOS: alinear por datetime
    sec_up = esios_data["sec_up"].set_index("datetime")["ind_600"]
    sec_dn = esios_data["sec_dn"].set_index("datetime")["ind_601"]
    df = df.join(sec_up.rename("p_sec_up"), how="left")
    df = df.join(sec_dn.rename("p_sec_dn"), how="left")

    # Rellenar NaN
    df = df.ffill().bfill().fillna(10.0)  # ← SIN NaN

    # Limitar horizonte
    end_time = df.index.min() + pd.Timedelta(hours=horizon - 1)
    return df.loc[:end_time]

# =============================================
# OPTIMIZACIÓN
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

    # OBJETIVO
    model += pulp.lpSum(
        df_prices.loc[t, "p_da_offer"] * p_dis_da[t] -
        df_prices.loc[t, "p_da_bid"] * p_ch_da[t] +
        df_prices.loc[t, "p_id_offer"] * p_dis_id[t] -
        df_prices.loc[t, "p_id_bid"] * p_ch_id[t] +
        df_prices.loc[t, "p_sec_up"] * p_sec_up[t] +
        df_prices.loc[t, "p_sec_dn"] * p_sec_dn[t]
        for t in T
    )

    # BALANCE
    for i, t in enumerate(T):
        if i == 0:
            model += E[t] == E0 + opt["ETA_CH"] * (p_ch_da[t] + p_ch_id[t]) - (p_dis_da[t] + p_dis_id[t]) / opt["ETA_DIS"]
        else:
            model += E[t] == E[T[i-1]] + opt["ETA_CH"] * (p_ch_da[t] + p_ch_id[t]) - (p_dis_da[t] + p_dis_id[t]) / opt["ETA_DIS"]

    # LÍMITES
    for t in T:
        model += p_dis_tot[t] + p_sec_up[t] <= opt["C_RATE_MAX"] * P_MAX
        model += p_ch_tot[t] + p_sec_dn[t] <= opt["C_RATE_MAX"] * P_MAX
        model += p_sec_up[t] <= (E[t] - E_MIN)
        model += p_sec_dn[t] <= (E_MAX_EFF - E[t])

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=300)
    status = model.solve(solver)
    if status != 1:
        raise RuntimeError("Optimización fallida")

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
# GRÁFICOS
# =============================================
def plot_results(results, cfg):
    out = Path(cfg["optimization"].get("plots_dir", "plots"))
    out.mkdir(exist_ok=True)
    E_MAX = cfg["optimization"]["E_MAX"]

    plt.figure(figsize=(12,4))
    plt.plot(results.index, results["E_MWh"], label="SoC (MWh)", color="navy")
    plt.twinx().plot(results.index, results["E_MWh"]/E_MAX*100, color="orange", linestyle="--", label="SoC (%)")
    plt.title("Estado de Carga")
    plt.legend()
    plt.savefig(out / "soc.png", dpi=200); plt.close()

    plt.figure(figsize=(12,4))
    plt.plot(results.index, results["profit"].cumsum(), color="purple")
    plt.title("Beneficio Acumulado (€)")
    plt.savefig(out / "profit.png", dpi=200); plt.close()

    print(f"Gráficos en: {out}")

def plot_72h_dashboard(df_prices, results, cfg):
    out_dir = Path(cfg["optimization"].get("plots_dir", "plots"))
    out_dir.mkdir(exist_ok=True)

    # Asegurar 72 horas
    df = df_prices.head(72).copy()
    res = results.head(72).copy()

    # Crear figura
    fig, ax1 = plt.subplots(figsize=(16, 8), dpi=300)

    # --- Eje Y izquierdo: Energía almacenada ---
    ax1.plot(res.index, res["E_MWh"], color="navy", linewidth=2.5, label="Energía Almacenada (MWh)")
    ax1.set_ylabel("Energía [MWh]", fontsize=12, color="navy")
    ax1.tick_params(axis='y', labelcolor="navy")
    ax1.set_ylim(0, cfg["optimization"]["E_MAX"] * 1.1)
    ax1.grid(True, alpha=0.3)

    # --- Eje Y derecho: Precios ---
    ax2 = ax1.twinx()
    ax2.plot(df.index, df["p_da_offer"], color="green", linewidth=1.8, label="DA Oferta (€/MWh)", linestyle="-")
    ax2.plot(df.index, df["p_id_offer"], color="limegreen", linewidth=1.5, label="ID Oferta (€/MWh)", linestyle="--")
    ax2.plot(df.index, df["p_sec_up"], color="orange", linewidth=1.5, label="Reserva Up (€/MW)", linestyle="-.")
    ax2.plot(df.index, df["p_sec_dn"], color="red", linewidth=1.5, label="Reserva Down (€/MW)", linestyle=":")
    ax2.set_ylabel("Precios [€/MWh o €/MW]", fontsize=12, color="black")
    ax2.tick_params(axis='y', labelcolor="black")

    # --- Eje X: Datetime ---
    ax1.set_xlabel("Fecha y Hora", fontsize=12)
    plt.xticks(rotation=45, ha='right')

    # --- Título ---
    plt.title("BESS Operación Optimizada - 72h\nEnergía Almacenada vs. Precios de Mercado", 
              fontsize=14, fontweight='bold', pad=20)

    # --- Leyenda combinada ---
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10, framealpha=0.9)

    # --- Ajustes finales ---
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)

    # --- Guardar ---
    output_path = out_dir / "bess_72h_dashboard.png"
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"GRÁFICO 72H GENERADO: {output_path}")


# =============================================
# MAIN
# =============================================



if __name__ == "__main__":
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("INICIANDO PIPELINE...")
    omie_df = download_omie("precio", cfg["omie"]["start_date"], cfg["omie"]["end_date"], cfg["omie"]["output_dir"])
    esios_data = download_esios(cfg["esios"])
    df_prices = build_prices(omie_df, esios_data, 72)  # ← 72 horas
    results = optimize_bess(df_prices, cfg)
    
    # Generar gráfico único
    plot_72h_dashboard(df_prices, results, cfg)

    # Guardar resultados
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/bess_results_72h.csv")
    print(f"BENEFICIO TOTAL (72h): {results['profit'].sum():.2f} €")
    print("¡EJECUTADO CON ÉXITO!")