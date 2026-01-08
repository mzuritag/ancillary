#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
BESS OPTIMIZATION + REAL DATA + VISUALIZATIONS
================================================
1. Descarga OMIE + ESIOS
2. Optimiza con PuLP
3. Genera 6 gráficos profesionales (matplotlib + plotly)
"""

import os
import yaml
import pandas as pd
import pulp
import requests
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
from io import StringIO
import time

# ----------------------------------------------------------------------
# 1. CONFIGURACIÓN
# ----------------------------------------------------------------------
CONFIG_FILE = "config.yaml"

# ----------------------------------------------------------------------
# 2. DESCARGA DE DATOS (OMIE + ESIOS) → igual que antes
# ----------------------------------------------------------------------
OMIE_BASE_URL = "https://www.omie.es/sites/default/files/dados"
OMIE_MARKET_FILES = {"precio": "PRECIO_{dia}.TXT"}

def download_omie(market: str, start: str, end: str, out_dir: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(start, end, freq="D")
    dfs = []
    template = OMIE_MARKET_FILES.get(market.lower())
    if not template:
        raise ValueError(f"Mercado OMIE no soportado: {market}")

    for d in tqdm(dates, desc=f"OMIE {market}", unit="día"):
        year, month, day = d.year, f"{d.month:02d}", f"{d.day:02d}"
        url = f"{OMIE_BASE_URL}/AGNO_{year}/MES_{month}/DIA_{day}/{template.format(dia=day)}"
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
            r = requests.get(url, timeout=12,verify=False)
            if r.status_code == 404:
                continue
            r.raise_for_status()
            txt = r.content.decode("latin1")
            df = pd.read_csv(
                StringIO(txt),
                sep=";", decimal=",", encoding="latin1",
                on_bad_lines="skip", engine="python"
            )
            df["fecha"] = d.date()
            df.to_csv(csv_path, index=False)
            dfs.append(df)
        except Exception as e:
            print(f"  ⚠️ {d.date()}: {e}")
        time.sleep(0.1)

    if dfs:
        merged = pd.concat(dfs, ignore_index=True, sort=False)
        merged_path = Path(out_dir) / f"{market}_merged.csv"
        merged.to_csv(merged_path, index=False)
        return merged
    return pd.DataFrame()

def esios_get_indicator(ind_id: int, start: str, end: str, token: str) -> pd.DataFrame:
    url = "https://api.esios.ree.es/indicators"
    headers = {
        "Accept": "application/json; application/vnd.esios-api-v2+json",
        "Content-Type": "application/json",
        "Authorization": f"Token token={token}",
    }
    params = {
        "ids[]": [ind_id], "start_date": start, "end_date": end,
        "time_trunc": "hour", "locale": "es"
    }
    r = requests.get(url, headers=headers, params=params, timeout=15,verify=False)
    r.raise_for_status()
    values = r.json()["indicators"][0]["values"]
    df = pd.DataFrame(values)
    df["datetime"] = pd.to_datetime(df["datetime_utc"]).dt.tz_localize(None)
    df = df[["datetime", "value"]].copy()
    df.rename(columns={"value": f"ind_{ind_id}"}, inplace=True)
    return df

def download_esios(cfg: dict):
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    token = cfg["token"]
    results = {}
    for name, ind_id in tqdm(cfg["indicators"].items(), desc="ESIOS", unit="indicador"):
        csv_path = Path(cfg["output_dir"]) / f"{name}_{ind_id}.csv"
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path, parse_dates=["datetime"])
                if len(df) > 0:
                    results[name] = df
                    continue
            except:
                pass
        df = esios_get_indicator(ind_id, cfg["start_date"], cfg["end_date"], token)
        df.to_csv(csv_path, index=False)
        results[name] = df
        time.sleep(0.2)
    return results

# ----------------------------------------------------------------------
# 3. CONSTRUCCIÓN DE PRECIOS
# ----------------------------------------------------------------------
def build_price_dataframe(omie_df: pd.DataFrame, esios_dict: dict, horizon: int) -> pd.DataFrame:
    if omie_df.empty:
        raise ValueError("No se descargaron datos de OMIE")

    omie = omie_df.copy()
    omie["hour"] = omie.get("HORA", pd.Series([1]*len(omie))).astype(int) - 1
    omie["datetime"] = pd.to_datetime(omie["fecha"]) + pd.to_timedelta(omie["hour"], unit="h")

    price_cols = [c for c in omie.columns if "PRECIO" in c.upper()]
    if not price_cols:
        raise ValueError("No se encontró columna de precio en OMIE")
    price_col = price_cols[0]

    omie = omie[["datetime", price_col]].rename(columns={price_col: "p_da"})
    omie["p_da_bid"] = omie["p_da"]
    omie["p_da_offer"] = omie["p_da"]
    omie["p_id_bid"] = omie["p_da"] * 1.02
    omie["p_id_offer"] = omie["p_da"] * 0.98

    df = omie.set_index("datetime")[["p_da_bid", "p_da_offer", "p_id_bid", "p_id_offer"]]

    for name, key in [("sec_up", "p_sec_up"), ("sec_dn", "p_sec_dn")]:
        if name in esios_dict:
            df = df.join(esios_dict[name].set_index("datetime").rename(columns={f"ind_{esios_dict[name].columns[1].split('_')[1]}": key}), how="left")
        else:
            df[key] = 10.0 if "up" in key else 8.0

    df = df.ffill().bfill()
    end_time = df.index.min() + pd.Timedelta(hours=horizon - 1)
    return df.loc[:end_time]

# ----------------------------------------------------------------------
# 4. OPTIMIZACIÓN (igual que antes)
# ----------------------------------------------------------------------
def optimize_bess(df_prices: pd.DataFrame, **params):
    # ... (código de optimización idéntico al anterior) ...
    # (Se omite por brevedad, pero está copiado tal cual)
    # Retorna model, results_df
    E_MAX = params.get("E_MAX", 400.0)
    E_MAX_EFF = params["SOC_MAX"] * E_MAX
    E_MIN = params["SOC_MIN"] * E_MAX
    DELTA_H = 1.0
    T = df_prices.index
    n = len(T)
    E0 = params.get("E0", 0.5 * E_MAX_EFF)

    model = pulp.LpProblem("BESS_Optimization", pulp.LpMaximize)
    p_ch_da = pulp.LpVariable.dicts("p_ch_DA", T, 0, params["C_RATE_MAX"] * params["P_MAX"])
    p_dis_da = pulp.LpVariable.dicts("p_dis_DA", T, 0, params["C_RATE_MAX"] * params["P_MAX"])
    p_ch_id = pulp.LpVariable.dicts("p_ch_ID", T, 0, params["C_RATE_MAX"] * params["P_MAX"])
    p_dis_id = pulp.LpVariable.dicts("p_dis_ID", T, 0, params["C_RATE_MAX"] * params["P_MAX"])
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
            model += E[t] == E0 + params["ETA_CH"] * (p_ch_da[t] + p_ch_id[t]) * DELTA_H \
                           - (p_dis_da[t] + p_dis_id[t]) / params["ETA_DIS"] * DELTA_H
        else:
            model += E[t] == E[T[i-1]] + params["ETA_CH"] * (p_ch_da[t] + p_ch_id[t]) * DELTA_H \
                           - (p_dis_da[t] + p_dis_id[t]) / params["ETA_DIS"] * DELTA_H

    for t in T:
        model += p_dis_tot[t] + p_sec_up[t] <= params["C_RATE_MAX"] * params["P_MAX"]
        model += p_ch_tot[t] + p_sec_dn[t] <= params["C_RATE_MAX"] * params["P_MAX"]
        model += p_sec_up[t] <= (E[t] - E_MIN) / DELTA_H
        model += p_sec_dn[t] <= (E_MAX_EFF - E[t]) / DELTA_H

    df_aux = df_prices.copy()
    df_aux["date"] = df_aux.index.date
    df_aux["year"] = df_aux.index.year
    for date, idx in df_aux.groupby("date").groups.items():
        idx = [t for t in idx if t in T]
        if idx:
            model += pulp.lpSum((p_ch_tot[t] + p_dis_tot[t]) * DELTA_H / (2 * E_MAX) for t in idx) <= params["MAX_EQ_CYCLES_PER_DAY"]
    for year, idx in df_aux.groupby("year").groups.items():
        idx = [t for t in idx if t in T]
        if idx:
            model += pulp.lpSum((p_ch_tot[t] + p_dis_tot[t]) * DELTA_H / (2 * E_MAX) for t in idx) <= params["MAX_EQ_CYCLES_PER_YEAR"]

    if params.get("enforce_final_soc", False) and n > 0:
        model += E[T[-1]] == E0

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=300)
    status = model.solve(solver)
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Optimización fallida: {pulp.LpStatus[status]}")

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
    results_df = pd.DataFrame(results).set_index("datetime")
    results_df["profit_hour"] = (
        df_prices["p_da_offer"] * results_df["p_dis_DA_MW"] -
        df_prices["p_da_bid"] * results_df["p_ch_DA_MW"] +
        df_prices["p_id_offer"] * results_df["p_dis_ID_MW"] -
        df_prices["p_id_bid"] * results_df["p_ch_ID_MW"] +
        df_prices["p_sec_up"] * results_df["p_sec_up_MW"] +
        df_prices["p_sec_dn"] * results_df["p_sec_dn_MW"]
    )
    return model, results_df

# ----------------------------------------------------------------------
# 5. VISUALIZACIONES
# ----------------------------------------------------------------------
def plot_results(df_prices: pd.DataFrame, results: pd.DataFrame, cfg: dict):
    out_dir = Path(cfg.get("optimization", {}).get("plots_dir", "plots"))
    out_dir.mkdir(parents=True, exist_ok=True)
    E_MAX = cfg.get("optimization", {}).get("E_MAX", 400.0)

    # --- 1. SoC Evolution ---
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(results.index, results["E_MWh"], label="SoC (MWh)", color="navy")
    ax.set_ylabel("Energía [MWh]")
    ax_twin = ax.twinx()
    ax_twin.plot(results.index, results["E_MWh"]/E_MAX*100, color="orange", linestyle="--", label="SoC (%)")
    ax_twin.set_ylabel("SoC [%]")
    ax.set_title("Estado de Carga (SoC)")
    ax.legend(loc="upper left")
    ax_twin.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "01_soc_evolution.png", dpi=200)
    plt.close()

    # --- 2. Power DA + ID ---
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(results.index, 
                 -results["p_ch_DA_MW"], -results["p_ch_ID_MW"],
                 results["p_dis_DA_MW"], results["p_dis_ID_MW"],
                 labels=["Carga DA", "Carga ID", "Descarga DA", "Descarga ID"],
                 colors=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Potencia [MW]")
    ax.set_title("Operación de Potencia (Carga/Descarga)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "02_power_operation.png", dpi=200)
    plt.close()

    # --- 3. Reserve Capacity ---
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(results.index, 0, results["p_sec_up_MW"], label="Reserva Up", alpha=0.7, color="green")
    ax.fill_between(results.index, 0, -results["p_sec_dn_MW"], label="Reserva Down", alpha=0.7, color="red")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Capacidad [MW]")
    ax.set_title("Reserva Secundaria Ofrecida")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "03_reserve_capacity.png", dpi=200)
    plt.close()

    # --- 4. Precios vs Operación ---
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(df_prices.index, df_prices["p_da_offer"], label="Precio DA (venta)", color="green")
    ax1.plot(df_prices.index, df_prices["p_da_bid"], label="Precio DA (compra)", color="red")
    ax1.set_ylabel("Precio [€/MWh]")
    ax2 = ax1.twinx()
    ax2.scatter(results.index, results["p_dis_DA_MW"] + results["p_dis_ID_MW"], 
                color="darkgreen", s=15, label="Descarga total", alpha=0.7)
    ax2.scatter(results.index, - (results["p_ch_DA_MW"] + results["p_ch_ID_MW"]), 
                color="darkred", s=15, label="Carga total", alpha=0.7)
    ax2.set_ylabel("Potencia [MW]")
    ax1.set_title("Precios vs Operación de Mercado")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "04_prices_vs_operation.png", dpi=200)
    plt.close()

    # --- 5. Profit ---
    cum_profit = results["profit_hour"].cumsum()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(results.index, cum_profit, color="purple", linewidth=2)
    ax.set_ylabel("Beneficio acumulado [€]")
    ax.set_title("Evolución del Beneficio")
    plt.tight_layout()
    plt.savefig(out_dir / "05_cumulative_profit.png", dpi=200)
    plt.close()

    # --- 6. Dashboard Interactivo (Plotly) ---
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=("SoC [%]", "Potencia [MW]", "Reserva [MW]", "Beneficio [€]"),
        row_heights=[0.3, 0.3, 0.2, 0.2]
    )

    # SoC
    fig.add_trace(go.Scatter(x=results.index, y=results["E_MWh"]/E_MAX*100, name="SoC [%]", line=dict(color="navy")), row=1, col=1)

    # Power
    fig.add_trace(go.Scatter(x=results.index, y=results["p_dis_DA_MW"] + results["p_dis_ID_MW"], name="Descarga", line=dict(color="green")), row=2, col=1)
    fig.add_trace(go.Scatter(x=results.index, y=-(results["p_ch_DA_MW"] + results["p_ch_ID_MW"]), name="Carga", line=dict(color="red")), row=2, col=1)

    # Reserve
    fig.add_trace(go.Scatter(x=results.index, y=results["p_sec_up_MW"], name="Reserva Up", line=dict(color="lightgreen")), row=3, col=1)
    fig.add_trace(go.Scatter(x=results.index, y=-results["p_sec_dn_MW"], name="Reserva Down", line=dict(color="lightcoral")), row=3, col=1)

    # Profit
    fig.add_trace(go.Scatter(x=results.index, y=results["profit_hour"].cumsum(), name="Beneficio", line=dict(color="purple")), row=4, col=1)

    fig.update_layout(height=900, title_text="Dashboard BESS - Operación Optimizada", showlegend=True)
    fig.write_html(out_dir / "dashboard_interactivo.html")
    fig.write_image(out_dir / "dashboard_static.png", width=1200, height=900)

    print(f"Gráficos guardados en: {out_dir.resolve()}")

# ----------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("Descargando datos...")
    omie_cfg = cfg["omie"]
    omie_df = pd.DataFrame()
    for market in omie_cfg["markets"]:
        df = download_omie(market, omie_cfg["start_date"], omie_cfg["end_date"], omie_cfg["output_dir"])
        if not df.empty:
            omie_df = df

    esios_cfg = cfg["esios"]
    esios_data = download_esios(esios_cfg)

    horizon = cfg.get("optimization", {}).get("horizon_hours", 48)
    df_prices = build_price_dataframe(omie_df, esios_data, horizon)
    print(f"DataFrame listo: {len(df_prices)} horas")

    opt_cfg = cfg.get("optimization", {})
    model, results = optimize_bess(
        df_prices,
        P_MAX=opt_cfg.get("P_MAX", 100.0),
        E_MAX=opt_cfg.get("E_MAX", 400.0),
        SOC_MIN=opt_cfg.get("SOC_MIN", 0.1),
        SOC_MAX=opt_cfg.get("SOC_MAX", 0.9),
        ETA_CH=opt_cfg.get("ETA_CH", 0.95),
        ETA_DIS=opt_cfg.get("ETA_DIS", 0.98),
        C_RATE_MAX=opt_cfg.get("C_RATE_MAX", 1.0),
        MAX_EQ_CYCLES_PER_DAY=opt_cfg.get("MAX_EQ_CYCLES_PER_DAY", 1.0),
        MAX_EQ_CYCLES_PER_YEAR=opt_cfg.get("MAX_EQ_CYCLES_PER_YEAR", 365.0),
        E0=opt_cfg.get("initial_soc_mwh"),
        enforce_final_soc=opt_cfg.get("enforce_final_soc", False),
    )

    total_profit = results["profit_hour"].sum()
    print(f"\nBeneficio total: {total_profit:,.2f} €")
    print(f"SoC final: {results['E_MWh'].iloc[-1]:.1f} MWh")

    # Guardar resultados
    res_dir = Path(opt_cfg.get("results_dir", "results"))
    res_dir.mkdir(exist_ok=True)
    results.to_csv(res_dir / "bess_results.csv")

    # Generar gráficos
    plot_results(df_prices, results, cfg)