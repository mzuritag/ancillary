# ==============================
# rolling3.py - 3 DÍAS + CICLO SOC 0-100 + 48h HORIZONTE
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pulp
import os
from datetime import datetime, timedelta

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

# ==============================
# 1. CONFIGURACIÓN
# ==============================
cfg = {
    "optimization": {
        "P_MAX": 50.0,
        "E_MAX": 100.0,
        "ETA_CH": 0.95,
        "ETA_DIS": 0.95,
        "H_up": 1,
        "H_down": 1,
        "target_final_soc": None  # ← CICLO: final = inicial
    }
}

# ==============================
# 2. PARÁMETROS
# ==============================
USE_REAL_DATA = True
START_DAY = "2025-07-01"  

# ==============================
# 3. DATOS SINTÉTICOS (FALLBACK)
# ==============================
def generate_sample_prices(hours=72):
    dates = pd.date_range(START_DAY, periods=hours, freq='h')
    np.random.seed(42)
    hour = np.arange(hours) % 24
    valle = (hour >= 0) & (hour < 8)
    pico = (hour >= 12) & (hour < 20)
    p_da = np.where(valle, 30 + np.random.normal(0, 10, hours),
            np.where(pico, 200 + np.random.normal(0, 30, hours),
                     80 + np.random.normal(0, 20, hours)))
    data = {
        'p_da': p_da,
        'p_id': p_da * 1.02 + np.random.normal(0, 5, hours),
        'p_sec_up': 25 + 20 * (hour > 18) + np.random.normal(0, 3, hours),
        'p_sec_dn': 18 + 12 * (hour < 6) + np.random.normal(0, 2, hours),
        'p_bal_up': 50 + 40 * np.random.rand(hours),
        'p_bal_dn': 35 + 25 * np.random.rand(hours),
    }
    return pd.DataFrame(data, index=dates)

# ==============================
# 4. LECTURA AURORA
# ==============================
def load_aurora_xlsb(
    file_name="Aurora_Jun25_IBE_Flexible_Energy_Market_Granular_Data.xlsb",
    sheet_name="Hourly prices - Central",
    data_ranges={
        "H:H": 'p_da',
        "J:J": 'p_id',
        "L:L": 'p_sec_up',
        "N:N": 'p_sec_dn',
        "P:P": 'p_bal_up',
        "R:R": 'p_bal_dn'
    },
    max_rows_to_search=50,
    years_to_load=[2025, 2026],
    nrows_limit=20000,
    fillna_balancing=True,
    verbose=True
):
    file_path = os.path.join(os.getcwd(), file_name)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
    
    print(f"Leyendo {file_name}...")
    
    df_header = pd.read_excel(file_path, sheet_name=sheet_name, header=None, nrows=max_rows_to_search, usecols="A:R", engine='pyxlsb')
    header_row_idx = None
    for idx, row in df_header.iterrows():
        if row.astype(str).str.contains("Timestamp", case=False, na=False).any():
            header_row_idx = idx
            break
    if header_row_idx is None:
        raise ValueError("No se encontró 'Timestamp'.")
    
    data_start_row = header_row_idx + 2
    
    df_raw = pd.read_excel(
        file_path, sheet_name=sheet_name, header=None, skiprows=data_start_row,
        nrows=nrows_limit, usecols="A:R", engine='pyxlsb'
    )
    
    datetime_col_idx = None
    raw_timestamps = None
    for col_idx in range(min(5, len(df_raw.columns))):
        col_data = df_raw.iloc[:, col_idx]
        if pd.api.types.is_numeric_dtype(col_data):
            parsed = pd.to_datetime(col_data, unit='D', origin='1899-12-30', errors='coerce')
            if parsed.notna().sum() > 1000:
                datetime_col_idx = col_idx
                raw_timestamps = parsed
                break
    
    if datetime_col_idx is None:
        raise ValueError("No se encontró columna datetime.")
    
    valid_timestamps = raw_timestamps.dt.round('h')
    
    df_final = pd.DataFrame({'Timestamp': valid_timestamps})
    for range_str, var_name in data_ranges.items():
        col_letter = range_str.split(':')[0]
        col_idx = ord(col_letter.upper()) - ord('A')
        if col_idx < len(df_raw.columns):
            df_final[var_name] = pd.to_numeric(df_raw.iloc[:, col_idx], errors='coerce')
    
    df_final = df_final.dropna(subset=['Timestamp'])
    df_final['year'] = df_final['Timestamp'].dt.year
    df_filtered = df_final[df_final['year'].isin(years_to_load)].copy()
    
    if df_filtered.empty:
        raise ValueError(f"No hay datos para {years_to_load}.")
    
    df_prices = df_filtered.set_index('Timestamp')[list(data_ranges.values())]
    
    if fillna_balancing:
        df_prices['p_bal_up'] = df_prices['p_bal_up'].fillna(0.0) / 10.0
        df_prices['p_bal_dn'] = df_prices['p_bal_dn'].fillna(0.0) / 10.0
    
    df_prices = df_prices.sort_index()
    
    return df_prices

# ==============================
# 5. CARGA DE DATOS
# ==============================
if USE_REAL_DATA:
    try:
        df_prices_full = load_aurora_xlsb(years_to_load=[2025, 2026], verbose=True)
        start_timestamp = pd.Timestamp(START_DAY)
        df_prices_full = df_prices_full[df_prices_full.index >= start_timestamp]
        print(f"Datos desde {START_DAY}: {len(df_prices_full)} horas")
    except Exception as e:
        print(f"Error real: {e}. Usando sintéticos.")
        df_prices_full = generate_sample_prices(hours=72)
else:
    print("USANDO DATOS SINTÉTICOS")
    df_prices_full = generate_sample_prices(hours=72)

# ==============================
# 6. OPTIMIZACIÓN (48h + CICLO SOC)
# ==============================
def optimize_bess_rolling_fast(df_window, cfg, current_soc_mwh, afrr_commitments_fixed):
    try:
        opt = cfg["optimization"]
        P_max = opt["P_MAX"]
        E_max = opt["E_MAX"]
        eta_c = opt["ETA_CH"]
        eta_d = opt["ETA_DIS"]
        dt = 1.0
        H_up = opt.get("H_up", 1)
        H_down = opt.get("H_down", 1)
        T = len(df_window)
        if T < 2: return None
        hours = list(range(1, T + 1))
        
        model = pulp.LpProblem("BESS_Rolling", pulp.LpMaximize)
        P_c = pulp.LpVariable.dicts("P_c", hours, lowBound=0, cat='Continuous')
        P_d = pulp.LpVariable.dicts("P_d", hours, lowBound=0, cat='Continuous')
        C_mfrr_up = pulp.LpVariable.dicts("C_mfrr_up", hours, lowBound=0, cat='Continuous')
        C_mfrr_dn = pulp.LpVariable.dicts("C_mfrr_dn", hours, lowBound=0, cat='Continuous')
        E = pulp.LpVariable.dicts("E", hours, lowBound=0, upBound=E_max, cat='Continuous')
        u_c = pulp.LpVariable.dicts("u_c", hours, cat='Binary')
        u_d = pulp.LpVariable.dicts("u_d", hours, cat='Binary')
        
        model += pulp.lpSum([
            df_window.iloc[t-1]['p_da'] * (P_d[t] - P_c[t]) +
            df_window.iloc[t-1]['p_sec_up'] * afrr_commitments_fixed.get(t, {}).get('up', 0) +
            df_window.iloc[t-1]['p_sec_dn'] * afrr_commitments_fixed.get(t, {}).get('dn', 0) +
            df_window.iloc[t-1]['p_bal_up'] * C_mfrr_up[t] +
            df_window.iloc[t-1]['p_bal_dn'] * C_mfrr_dn[t]
            for t in hours
        ])
        
        for t in hours:
            C_afrr_up = afrr_commitments_fixed.get(t, {}).get('up', 0)
            C_afrr_dn = afrr_commitments_fixed.get(t, {}).get('dn', 0)
            model += P_c[t] <= P_max * u_c[t]
            model += P_d[t] <= P_max * u_d[t]
            model += u_c[t] + u_d[t] <= 1
            model += P_c[t] + P_d[t] + C_afrr_up + C_afrr_dn + C_mfrr_up[t] + C_mfrr_dn[t] <= P_max
            sum_up = pulp.lpSum(C_mfrr_up[k] for k in range(t, min(t + H_up, T+1)))
            model += E[t] >= (dt / eta_d) * sum_up
            sum_dn = pulp.lpSum(C_mfrr_dn[k] for k in range(t, min(t + H_down, T+1)))
            model += E_max - E[t] >= dt * eta_c * sum_dn
        
        model += E[1] == current_soc_mwh + dt * (eta_c * P_c[1] - P_d[1]/eta_d)
        for t in range(2, T+1):
            model += E[t] == E[t-1] + dt * (eta_c * P_c[t] - P_d[t]/eta_d)
        model += E[T] == current_soc_mwh  # ← CICLO
        
        model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=10))
        if pulp.LpStatus[model.status] != "Optimal":
            return None
        
        results = []
        for t in hours:
            idx = df_window.index[t-1]
            results.append({
                'datetime': idx,
                'P_c_MW': pulp.value(P_c[t]),
                'P_d_MW': pulp.value(P_d[t]),
                'C_mfrr_up_MW': pulp.value(C_mfrr_up[t]),
                'C_mfrr_dn_MW': pulp.value(C_mfrr_dn[t]),
                'E_MWh': pulp.value(E[t]),
                'p_da': df_window.loc[idx, 'p_da'],
                'p_bal_up': df_window.loc[idx, 'p_bal_up'],
            })
        
        df_res = pd.DataFrame(results).set_index('datetime')
        profit = pulp.value(model.objective)
        final_soc = pulp.value(E[T])
        return df_res, profit, final_soc
    except Exception as e:
        print(f"Error optimización: {e}")
        return None

# ==============================
# 7. ESTUDIO PARAMÉTRICO (3 DÍAS, 48h HORIZONTE)
# ==============================
reserve_levels = [0, 20, 50]
all_results = []

start_date = pd.Timestamp(START_DAY).normalize()
end_date = start_date + pd.Timedelta(days=3)
hours_in_period = min(72, len(df_prices_full))
max_start_hour = hours_in_period - 48  # 48h ventana

blocks_4h = pd.date_range(start_date, end_date, freq='4h')[:-1]

for reserve_mw in reserve_levels:
    print(f"\nSimulando reserva aFRR = {reserve_mw} MW...")
    
    afrr_commitments = {}
    for block in blocks_4h:
        idx = df_prices_full.index.get_indexer([block], method='nearest')[0]
        t_idx = idx + 1
        afrr_commitments[t_idx] = {'up': reserve_mw, 'dn': reserve_mw * 0.8}
    
    current_soc = 50.0
    total_profit = 0.0
    hourly_dfs = []
    
    for hour_offset in range(max(0, max_start_hour + 1)):
        start = start_date + pd.Timedelta(hours=hour_offset)
        end = start + pd.Timedelta(hours=48)
        df_window = df_prices_full.loc[start:end]
        if len(df_window) < 48: 
            continue
        
        window_commitments = {}
        for t, dt in enumerate(df_window.index, 1):
            abs_idx = df_prices_full.index.get_loc(dt)
            abs_t = abs_idx + 1
            if abs_t in afrr_commitments:
                window_commitments[t] = afrr_commitments[abs_t]
        
        res = optimize_bess_rolling_fast(df_window, cfg, current_soc, window_commitments)
        if res is None: 
            continue
        df_hour, profit, final_soc = res
        df_hour = df_hour.iloc[:24]  # Solo primeras 24h
        hourly_dfs.append(df_hour)
        total_profit += profit
        current_soc = final_soc
    
    if not hourly_dfs:
        print(f"No operación para {reserve_mw} MW.")
        continue
    
    df_period = pd.concat(hourly_dfs).sort_index()
    df_period = df_period[~df_period.index.duplicated(keep='first')]
    
    all_results.append({
        'Reserva_aFRR_MW': reserve_mw,
        'Beneficio_Total_€': total_profit,
        'df_operacion': df_period
    })



# ==============================
# 8. RESUMEN GLOBAL
# ==============================
results_df = pd.DataFrame([
    {'Reserva_aFRR_MW': r['Reserva_aFRR_MW'], 'Beneficio_Total_€': r['Beneficio_Total_€']}
    for r in all_results
])

fig_global, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))

ax1.plot(results_df['Reserva_aFRR_MW'], results_df['Beneficio_Total_€'], 'o-', color='green')
ax1.set_title(f'Beneficio Total vs Reserva aFRR (3 días desde {START_DAY})')
ax1.set_xlabel('Reserva aFRR (MW)')
ax1.set_ylabel('Beneficio (€)')
opt_mw = results_df.loc[results_df['Beneficio_Total_€'].idxmax(), 'Reserva_aFRR_MW']
ax1.axvline(opt_mw, color='red', linestyle='--', label=f'Óptimo: {opt_mw} MW')
ax1.legend()

capacity_revenue = np.array(results_df['Reserva_aFRR_MW']) * np.mean(df_prices_full['p_sec_up'][:24]) * 72
arbitrage_revenue = results_df['Beneficio_Total_€'] - capacity_revenue
ax2.stackplot(results_df['Reserva_aFRR_MW'], capacity_revenue, arbitrage_revenue, labels=['Capacidad', 'Arbitraje'], colors=['#1f77b4', '#ff7f0e'])
ax2.set_title('Desglose de Ingresos (3 días)')
ax2.set_xlabel('Reserva aFRR (MW)')
ax2.set_ylabel('Ingresos (€)')
ax2.legend()

ax3.plot(results_df['Reserva_aFRR_MW'], results_df['Beneficio_Total_€']/72, 's-', color='purple')
ax3.set_title('Beneficio Promedio por Hora')
ax3.set_xlabel('Reserva aFRR (MW)')
ax3.set_ylabel('€/hora')

ax4.plot(results_df['Reserva_aFRR_MW'], [50]*len(results_df), 'd-', color='darkorange')
ax4.axhline(50, color='gray', linestyle='--', label='Objetivo')
ax4.set_title('SOC Final')
ax4.set_xlabel('Reserva aFRR (MW)')
ax4.set_ylabel('SOC (MWh)')
ax4.legend()

plt.tight_layout()
fig_global.show()

# ==============================
# 9. GRÁFICOS HORARIOS
# ==============================
figures = []

for res in all_results:
    reserve = res['Reserva_aFRR_MW']
    df = res['df_operacion']
    profit = res['Beneficio_Total_€']
    
    if df.empty:
        print(f"No hay datos horarios para {reserve} MW")
        continue
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
    fig.suptitle(f'Reserva aFRR: {reserve} MW | Beneficio 3 días: {profit:,.0f} €', fontsize=16)
    
    ax1.plot(df.index, df['P_c_MW'], label='Carga DA (MW)', color='blue', linewidth=2)
    ax1.plot(df.index, -df['P_d_MW'], label='Descarga DA (MW)', color='green', linewidth=2)
    ax1.fill_between(df.index, 0, df['C_mfrr_up_MW'], label='mFRR Up (MW)', color='orange', alpha=0.5)
    ax1.fill_between(df.index, 0, -df['C_mfrr_dn_MW'], label='mFRR Dn (MW)', color='red', alpha=0.5)
    ax1.axhline(reserve, color='purple', linestyle='--', label=f'aFRR Fija: {reserve} MW')
    ax1.set_ylabel('Potencia (MW)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax1b = ax1.twinx()
    ax1b.plot(df.index, df['p_da'], label='Precio DA (€/MWh)', color='black', linestyle='-', linewidth=1.5)
    ax1b.plot(df.index, df['p_bal_up'], label='Precio mFRR Up (€/MW/h)', color='gray', linestyle=':', linewidth=1)
    ax1b.set_ylabel('Precio')
    ax1b.legend(loc='upper right')
    
    ax2.plot(df.index, df['E_MWh'], label='SOC (MWh)', color='purple', linewidth=2)
    ax2.axhline(50, color='gray', linestyle='--', label='Objetivo')
    ax2.set_ylabel('SOC (MWh)')
    ax2.set_xlabel('Fecha y Hora')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    figures.append(fig)

# === MOSTRAR TODAS LAS VENTANAS ===
for fig in figures:
    fig.show()

print("\n" + "="*60)
print(f"RESULTADOS (3 DÍAS DESDE {START_DAY})")
print("="*60)
print(results_df.round(2).to_string(index=False))
if not results_df.empty:
    opt_row = results_df.loc[results_df['Beneficio_Total_€'].idxmax()]
    print(f"\nÓPTIMO: {opt_row['Reserva_aFRR_MW']} MW → {opt_row['Beneficio_Total_€']:.0f} € (3 días)")

input("\nPresiona Enter para cerrar todas las ventanas...")











# # ==============================
# # 8. RESUMEN + GRÁFICOS
# # ==============================
# # (igual que antes, pero con SOC 0-100)

# # === GRÁFICOS HORARIOS ===
# figures = []
# for res in all_results:
#     reserve = res['Reserva_aFRR_MW']
#     df = res['df_operacion']
#     profit = res['Beneficio_Total_€']
    
#     fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
#     fig.suptitle(f'Reserva aFRR: {reserve} MW | Beneficio: {profit:,.0f} €', fontsize=16)
    
#     ax1.plot(df.index, df['P_c_MW'], label='Carga DA (MW)', color='blue', linewidth=2)
#     ax1.plot(df.index, -df['P_d_MW'], label='Descarga DA (MW)', color='green', linewidth=2)
#     ax1.fill_between(df.index, 0, df['C_mfrr_up_MW'], label='mFRR Up', color='orange', alpha=0.5)
#     ax1.fill_between(df.index, 0, -df['C_mfrr_dn_MW'], label='mFRR Dn', color='red', alpha=0.5)
#     ax1.axhline(reserve, color='purple', linestyle='--', label=f'aFRR: {reserve} MW')
#     ax1.set_ylabel('Potencia (MW)')
#     ax1.set_ylim(-60, 60)
#     ax1.legend()
#     ax1.grid(True, alpha=0.3)
    
#     ax1b = ax1.twinx()
#     ax1b.plot(df.index, df['p_da'], label='Precio DA', color='black', linestyle='-', linewidth=1.5)
#     ax1b.set_ylabel('Precio (€/MWh)')
#     ax1b.legend(loc='upper right')
    
#     ax2.plot(df.index, df['E_MWh'], label='SOC (MWh)', color='purple', linewidth=2)
#     ax2.axhline(50, color='gray', linestyle='--', label='Inicial/Final')
#     ax2.set_ylabel('SOC (MWh)')
#     ax2.set_ylim(0, 100)
#     ax2.set_xlabel('Hora')
#     ax2.legend()
#     ax2.grid(True, alpha=0.3)
    
#     plt.tight_layout()
#     figures.append(fig)

# for fig in figures:
#     fig.show()

# input("Presiona Enter para cerrar...")