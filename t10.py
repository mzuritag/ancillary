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

def download_esios(cfg: dict):
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    results = {}
    for name, ind_id in cfg["indicators"].items():
        csv_path = Path(cfg["output_dir"]) / f"{name}_{ind_id}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=["datetime"])
            results[name] = df
            continue
        print(f"  ESIOS {ind_id} → sintético")
        df = generate_synthetic_esios_realistic(ind_id, cfg["start_date"], cfg["end_date"])
        df.to_csv(csv_path, index=False)
        results[name] = df
    return results

# =============================================
# CONSTRUCCIÓN DE PRECIOS (ÍNDICE COMÚN)
# =============================================
def build_prices(omie_df, esios_data, horizon):
    # --- ÍNDICE HORARIO COMPLETO ---
    if "datetime" not in omie_df.columns:
        omie_df["datetime"] = pd.to_datetime(omie_df["fecha"]) + pd.to_timedelta(omie_df["HORA"] - 1, unit="h")
    start_dt = omie_df["datetime"].min()
    end_dt = start_dt + pd.Timedelta(hours=horizon - 1)
    index = pd.date_range(start_dt, end_dt, freq="h")

    # --- OMIE ---
    omie = omie_df.set_index("datetime")["PRECIO_MIBEL_EUR/MWh"].reindex(index, method="nearest")

    df = pd.DataFrame(index=index)
    df["p_da"] = omie
    df["p_da_bid"] = df["p_da"] * 0.98
    df["p_da_offer"] = df["p_da"] * 1.02
    df["p_id_bid"] = df["p_da"] * 1.01
    df["p_id_offer"] = df["p_da"] * 0.99

    # --- ESIOS ---
    sec_up = esios_data["sec_up"].set_index("datetime")["ind_600"].reindex(index, method="nearest")
    sec_dn = esios_data["sec_dn"].set_index("datetime")["ind_601"].reindex(index, method="nearest")
    df["p_sec_up"] = sec_up
    
    df["p_sec_dn"] = sec_dn

    # --- Rellenar ---
    df = df.ffill().bfill()
    if df.isnull().any().any():
        df = df.fillna(df.median())

    return df

# =============================================
# OPTIMIZACIÓN
# =============================================
def optimize_bess(df_prices,cfg):


    opt = cfg["optimization"]
    P_max = opt["P_MAX"]
    E_max = opt["E_MAX"]
    E_MAX_EFF = opt["SOC_MAX"] * E_MAX
    #E_MIN = opt["SOC_MIN"] * E_MAX
    eta_c = opt["ETA_CH"]
    eta_d = opt["ETA_DIS"]
    #C_RATE_MAX = opt["C_RATE_MAX"]
    E0 = opt.get("initial_soc_mwh", 0.5 * E_MAX_EFF)
    T = df_prices.index

    model = pulp.LpProblem("Bateria_Arbitraje_Regulacion", pulp.LpMaximize)

    # Variables
    P_c = pulp.LpVariable.dicts("P_c", range(1, T+1), lowBound=0, cat='Continuous')
    P_d = pulp.LpVariable.dicts("P_d", range(1, T+1), lowBound=0, cat='Continuous')
    E = pulp.LpVariable.dicts("E", range(1, T+1), lowBound=0, upBound=E_max, cat='Continuous')
    C_up = pulp.LpVariable.dicts("C_up", range(1, T+1), lowBound=0, cat='Continuous')
    C_down = pulp.LpVariable.dicts("C_down", range(1, T+1), lowBound=0, cat='Continuous')
    A_up = pulp.LpVariable.dicts("A_up", range(1, T+1), lowBound=0, cat='Continuous')
    A_down = pulp.LpVariable.dicts("A_down", range(1, T+1), lowBound=0, cat='Continuous')
    u_c = pulp.LpVariable.dicts("u_c", range(1, T+1), cat='Binary')
    u_d = pulp.LpVariable.dicts("u_d", range(1, T+1), cat='Binary')

    # Función objetivo
    model += pulp.lpSum([
        df.loc[t, 'lambda'] * (P_d[t] - P_c[t]) +
        df.loc[t, 'pi_up'] * C_up[t] +
        df.loc[t, 'pi_down'] * C_down[t] +
        df.loc[t, 'mu_up'] * A_up[t] +
        df.loc[t, 'mu_down'] * A_down[t]
        for t in range(1, T+1)
    ])

    # Restricciones
    for t in range(1, T+1):
        # 1. Límites con binarias
        model += P_c[t] <= P_max * u_c[t]
        model += P_d[t] <= P_max * u_d[t]
        
        # 2. No simultaneidad
        model += u_c[t] + u_d[t] <= 1
        
        # 3. Límite de inversor
        model += P_c[t] + P_d[t] + C_up[t] + C_down[t] <= P_max
        
        # 5. Límites SOC
        model += E[t] <= E_max
        
        # 6. Límites activación
        model += A_up[t] <= C_up[t] * dt
        model += A_down[t] <= C_down[t] * dt

    # 4. Dinámica SOC
    model += E[1] == E0 + dt * (eta_c * P_c[1] - P_d[1]/eta_d - A_up[1] + A_down[1])
    for t in range(2, T+1):
        model += E[t] == E[t-1] + dt * (eta_c * P_c[t] - P_d[t]/eta_d - A_up[t] + A_down[t])

    # 7-8. Reserva energética robusta
    for t in range(1, T+1):
        # Suma futura C_up
        sum_C_up = pulp.lpSum(C_up[k] for k in range(t, min(t + H_up, T+1)))
        model += E[t] >= (dt / eta_d) * sum_C_up
        
        # Suma futura C_down
        sum_C_down = pulp.lpSum(C_down[k] for k in range(t, min(t + H_down, T+1)))
        model += E_max - E[t] >= dt * eta_c * sum_C_down

    # 9. SOC final
    model += E[T] == E0

    # ======================
    # Resolución
    # ======================
    model.solve(pulp.PULP_CBC_CMD(msg=True, timeLimit=60))

    # ======================
    # Resultados
    # ======================
    print(f"Estado: {pulp.LpStatus[model.status]}")
    print(f"Beneficio total: {pulp.value(model.objective):.2f} €")

    # results = pd.DataFrame({
    #     'P_c': [pulp.value(P_c[t]) for t in range(1,T+1)],
    #     'P_d': [pulp.value(P_d[t]) for t in range(1,T+1)],
    #     'E': [pulp.value(E[t]) for t in range(1,T+1)],
    #     'C_up': [pulp.value(C_up[t]) for t in range(1,T+1)],
    #     'C_down': [pulp.value(C_down[t]) for t in range(1,T+1)],
    #     'A_up': [pulp.value(A_up[t]) for t in range(1,T+1)],
    #     'A_down': [pulp.value(A_down[t]) for t in range(1,T+1)],
    # }, index=range(1,T+1))
    # print("\nResultados por hora:")
    # print(results.round(3))

results = []
for t in range(1, T + 1):
    results.append({
        "datetime": t,
        "E_MWh": pulp.value(E[t]),
        "p_ch_DA_MW": pulp.value(P_c[t]),          # Arbitraje (DA equivalente)
        "p_dis_DA_MW": pulp.value(P_d[t]),         # Arbitraje (DA equivalente)
        "p_ch_ID_MW": 0.0,                          # No modelado en esta versión
        "p_dis_ID_MW": 0.0,                        # No modelado en esta versión
        "p_sec_up_MW": pulp.value(C_up[t]),        # Capacidad reservada up (secundaria/terciaria)
        "p_sec_dn_MW": pulp.value(C_down[t]),      # Capacidad reservada down
        "bin_charge": pulp.value(u_c[t]),
        "bin_discharge": pulp.value(u_d[t]),
    })

res_df = pd.DataFrame(results).set_index("datetime")

# Potencias totales de carga/descarga (solo DA en este modelo)
res_df["p_ch_tot_MW"] = res_df["p_ch_DA_MW"] + res_df["p_ch_ID_MW"]
res_df["p_dis_tot_MW"] = res_df["p_dis_DA_MW"] + res_df["p_dis_ID_MW"]

# Beneficio (adaptado a su estructura de precios)
res_df["profit"] = (
    df.loc[t, 'lambda'] * res_df["p_dis_DA_MW"] -                  # Ingreso por descarga en DA
    df.loc[t, 'lambda'] * res_df["p_ch_DA_MW"] +                   # Coste por carga en DA (mismo precio bid/offer simplificado)
    df.loc[t, 'lambda'] * res_df["p_dis_ID_MW"] -                  # ID (0 en este modelo)
    df.loc[t, 'lambda'] * res_df["p_ch_ID_MW"] +
    df.loc[t, 'pi_up'] * res_df["p_sec_up_MW"] +                   # Ingreso por capacidad up
    df.loc[t, 'pi_down'] * res_df["p_sec_dn_MW"] +                 # Ingreso por capacidad down
    df.loc[t, 'mu_up'] * pulp.value(A_up[t]) -                     # Liquidación energía activada up
    df.loc[t, 'mu_down'] * pulp.value(A_down[t])                   # Liquidación energía activada down (puede ser negativo si absorbe)
)

# Añadir activaciones al DataFrame para completitud
res_df["A_up_MWh"] = [pulp.value(A_up[t]) for t in range(1, T + 1)]
res_df["A_down_MWh"] = [pulp.value(A_down[t]) for t in range(1, T + 1)]

print("\nResultados por hora (formato adaptado):")
print(res_df.round(3))

# Beneficio total
print(f"\nBeneficio total: {res_df['profit'].sum():.2f} €")




# =============================================
# GRÁFICO INTEGRADO: 3 PANELES VERTICALES
# =============================================
def plot_integrated_dashboard(df_prices, results, cfg):
    out_dir = Path(cfg["optimization"].get("plots_dir", "plots"))
    out_dir.mkdir(exist_ok=True)

    df = df_prices.head(72)
    res = results.head(72)

    # Figura con 3 subplots verticales
    fig = plt.figure(figsize=(18, 12), dpi=300)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1], hspace=0.3)

    # --- PANEL 1: Energía + Precios ---
    ax1 = fig.add_subplot(gs[0])
    ax1_twin = ax1.twinx()
    ax1.plot(res.index, res["E_MWh"], color="navy", linewidth=3, label="Energía (MWh)")
    ax1.set_ylabel("Energía [MWh]", color="navy", fontsize=12)
    ax1.tick_params(axis='y', labelcolor="navy")
    ax1.set_ylim(0, cfg["optimization"]["E_MAX"] * 1.1)
    ax1.set_title("BESS Operación Optimizada - 72h", fontsize=14, fontweight='bold', pad=20)

    ax1_twin.plot(df.index, df["p_da_offer"], color="green", linewidth=2, label="DA Oferta")
    ax1_twin.plot(df.index, df["p_id_offer"], color="limegreen", linewidth=1.5, label="ID Oferta", linestyle="--")
    ax1_twin.plot(df.index, df["p_sec_up"], color="orange", linewidth=1.5, label="Reserva Up", linestyle="-.")
    ax1_twin.plot(df.index, df["p_sec_dn"], color="red", linewidth=1.5, label="Reserva Down", linestyle=":")
    ax1_twin.set_ylabel("Precios [€]", fontsize=12)
    ax1_twin.set_ylim(0, df[["p_da_offer", "p_id_offer", "p_sec_up", "p_sec_dn"]].max().max() * 1.2)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=10)

    # --- PANEL 2: Carga/Descarga ---
    ax2 = fig.add_subplot(gs[1])
    ax2.fill_between(res.index, 0, res["p_dis_tot_MW"], color="green", alpha=0.8, label="Descarga (MW)")
    ax2.fill_between(res.index, 0, -res["p_ch_tot_MW"], color="red", alpha=0.8, label="Carga (MW)")
    ax2.axhline(0, color="black", linewidth=1)
    ax2.set_ylabel("Potencia [MW]", fontsize=12)
    ax2.set_title("Carga y Descarga de la Batería")
    ax2.legend(loc="upper left", fontsize=10)

    # --- PANEL 3: Reserva Up/Down ---
    ax3 = fig.add_subplot(gs[2])
    ax3.fill_between(res.index, 0, res["p_sec_up_MW"], color="orange", alpha=0.8, label="Reserva Up (MW)")
    ax3.fill_between(res.index, 0, -res["p_sec_dn_MW"], color="purple", alpha=0.8, label="Reserva Down (MW)")
    ax3.axhline(0, color="black", linewidth=1)
    ax3.set_ylabel("Capacidad [MW]", fontsize=12)
    ax3.set_title("Participación en Mercados de Reserva")
    ax3.legend(loc="upper left", fontsize=10)
    ax3.set_xlabel("Fecha y Hora")

    # Ajustes globales
    for ax in [ax1, ax2, ax3]:
        ax.grid(True, alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    output_path = out_dir / "bess_integrated_dashboard_72h.png"
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"GRÁFICO INTEGRADO GENERADO: {output_path}")


# =============================================
# MAIN
# =============================================
if __name__ == "__main__":
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("INICIANDO PIPELINE...")
    omie_df = download_omie("precio", cfg["omie"]["start_date"], cfg["omie"]["end_date"], cfg["omie"]["output_dir"])
    esios_data = download_esios(cfg["esios"])
    df_prices = build_prices(omie_df, esios_data, 72)
    print(df_prices)
    results = optimize_bess(df_prices, cfg)

    # Generar gráficos
    # plot_72h_dashboard(df_prices, results, cfg)
    # plot_charge_discharge(results, cfg)
    # plot_reserve_participation(results, cfg)
    plot_integrated_dashboard(df_prices, results, cfg)

    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/bess_72h.csv")
    print(f"BENEFICIO TOTAL (72h): {results['profit'].sum():.2f} €")
    print("¡PIPELINE COMPLETADO CON 3 GRÁFICOS!")