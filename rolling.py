# ==============================
# rolling.py - ESTUDIO PARAMÉTRICO BESS ROLLING
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pulp
import os
from datetime import datetime, timedelta

# Configuración
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# ==============================
# 1. CONFIGURACIÓN
# ==============================
cfg = {
    "optimization": {
        "P_MAX": 50.0,
        "E_MAX": 100.0,
        "SOC_MAX": 0.95,
        "ETA_CH": 0.95,
        "ETA_DIS": 0.95,
        "H_up": 1,
        "H_down": 1,
        "target_final_soc": 50.0
    }
}

# ==============================
# 2. DATOS SINTÉTICOS (PARA DEBUG RÁPIDO - CON SPREAD REALISTA)
# ==============================
def generate_sample_prices(start_date="2025-07-01 00:00", hours=17544):  # 2 años
    dates = pd.date_range(start_date, periods=hours, freq='h')
    np.random.seed(42)
    
    # Spread realista: valle nocturno (bajo), pico diurno (alto)
    hour = np.arange(hours) % 24
    valle = (hour >= 0) & (hour < 8)
    pico = (hour >= 12) & (hour < 20)
    
    p_da = np.where(valle, 30 + np.random.normal(0, 10, hours),  # Valle: 20-40 €/MWh
            np.where(pico, 200 + np.random.normal(0, 30, hours),  # Pico: 170-230 €/MWh
                     80 + np.random.normal(0, 20, hours)))  # Transición: 60-100 €/MWh
    
    data = {
        'p_da': p_da,
        'p_id': p_da * 1.02 + np.random.normal(0, 5, hours),  # ID ligeramente más caro
        'p_sec_up': 25 + 20 * (hour > 18) + np.random.normal(0, 3, hours),
        'p_sec_dn': 18 + 12 * (hour < 6) + np.random.normal(0, 2, hours),
        'p_bal_up': 50 + 40 * np.random.rand(hours),
        'p_bal_dn': 35 + 25 * np.random.rand(hours),
    }
    return pd.DataFrame(data, index=dates)

# ==============================
# 3. FUNCIÓN DE LECTURA AURORA (OPTIMIZADA: LIMITA FILAS)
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
    fillna_balancing=True,
    verbose=True
):
    file_path = os.path.join(os.getcwd(), file_name)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Archivo no encontrado: {file_path}")
    
    print(f"Leyendo {file_name} (solo {years_to_load})...")
    
    # === 1. Encabezado ===
    df_header = pd.read_excel(file_path, sheet_name=sheet_name, header=None, nrows=max_rows_to_search, usecols="A:R", engine='pyxlsb')
    header_row_idx = None
    for idx, row in df_header.iterrows():
        if row.astype(str).str.contains("Timestamp", case=False, na=False).any():
            header_row_idx = idx
            print(f"Encabezado 'Timestamp' detectado en fila: {idx + 1} (índice {idx})")
            break
    if header_row_idx is None:
        raise ValueError("No se encontró fila con 'Timestamp'.")
    
    data_start_row = header_row_idx + 2
    print(f"Datos reales empiezan en fila: {data_start_row + 1} (índice {data_start_row})")
    
    # === 2. Leer datos reales (LIMITAR FILAS PARA VELOCIDAD: ~2 años ~17520 filas) ===
    df_raw = pd.read_excel(
        file_path, sheet_name=sheet_name, header=None, skiprows=data_start_row,
        nrows=20000,  # ← OPTIMIZACIÓN: limita a ~2 años
        usecols="A:R", engine='pyxlsb'
    )
    
    if df_raw.empty:
        raise ValueError("No hay datos después de la fila de encabezado + 2.")
    
    # === 3. DETECTAR COLUMNA DATETIME ===
    datetime_col_idx = None
    raw_timestamps = None
    best_valid_count = 0
    
    for col_idx in range(min(5, len(df_raw.columns))):
        col_data = df_raw.iloc[:, col_idx]
        if pd.api.types.is_numeric_dtype(col_data):
            parsed = pd.to_datetime(col_data, unit='D', origin='1899-12-30', errors='coerce')
            valid_count = parsed.notna().sum()
            if valid_count > best_valid_count and valid_count > 1000:
                best_valid_count = valid_count
                datetime_col_idx = col_idx
                raw_timestamps = parsed
                print(f"Columna datetime (NÚMERO EXCEL): {chr(ord('A') + col_idx)} → {valid_count} válidas")
                break
    
    if datetime_col_idx is None:
        raise ValueError("No se encontró columna de datetime válida.")
    
    # === 4. REDONDEAR A HORA MÁS CERCANA ===
    valid_timestamps = raw_timestamps.dt.round('h')  # 'h' para evitar warning
    print("Timestamps redondeados a hora más cercana (0-23).")
    
    # === 5. Extraer datos ===
    data_cols = {}
    for range_str, var_name in data_ranges.items():
        col_letter = range_str[0]
        col_idx = ord(col_letter.upper()) - ord('A')
        if col_idx < len(df_raw.columns):
            data_cols[col_idx] = var_name
    
    # === 6. Construir DataFrame ===
    df_final = pd.DataFrame()
    df_final['Timestamp'] = valid_timestamps
    for col_idx, var_name in data_cols.items():
        df_final[var_name] = pd.to_numeric(df_raw.iloc[:, col_idx], errors='coerce')
    
    # === 7. Filtrar años ===
    df_final = df_final.dropna(subset=['Timestamp'])
    df_final['year'] = df_final['Timestamp'].dt.year
    available_years = sorted(df_final['year'].unique())
    print(f"Años disponibles: {available_years}")
    
    df_filtered = df_final[df_final['year'].isin(years_to_load)].copy()
    
    if df_filtered.empty:
        raise ValueError(f"No hay datos para {years_to_load}. Disponibles: {available_years}")
    
    # === 8. Índice y columnas finales ===
    df_prices = df_filtered.set_index('Timestamp')[list(data_ranges.values())]
    
    # === 9. Rellenar Balancing con 0 ===
    if fillna_balancing:
        df_prices['p_bal_up'] = df_prices['p_bal_up'].fillna(0.0)
        df_prices['p_bal_dn'] = df_prices['p_bal_dn'].fillna(0.0)
    
    # === 10. Ordenar ===
    df_prices = df_prices.sort_index()
    
    # === 11. SUPERVISIÓN ===
    if verbose:
        print("\n" + "="*80)
        print("CARGA 100% EXITOSA - AURORA XLSB")
        print("="*80)
        print(f"Encabezado 'Timestamp': fila {header_row_idx + 1}")
        print(f"Datos empiezan: fila {data_start_row + 1}")
        print(f"Columna datetime: {chr(ord('A') + datetime_col_idx)}")
        print(f"Redondeo: hora más cercana (0-23)")
        print(f"Años filtrados: {sorted(df_filtered['year'].unique())}")
        print(f"Filas: {len(df_prices)}")
        print(f"Período: {df_prices.index.min()} → {df_prices.index.max()}")
        
        print("\nPrimeras 5 filas (CON HORA):")
        head_df = df_prices.head().copy()
        head_df.index = head_df.index.strftime('%Y-%m-%d %H:00')
        print(head_df.to_string(float_format='%.2f'))
        
        print("\nÚltimas 5 filas (CON HORA):")
        tail_df = df_prices.tail().copy()
        tail_df.index = tail_df.index.strftime('%Y-%m-%d %H:00')
        print(tail_df.to_string(float_format='%.2f'))
        
        print("\nEstadísticas:")
        print(df_prices.describe().round(2))
        print("="*80 + "\n")
    
    return df_prices

# ==============================
# 4. CARGA DE DATOS
# ==============================
USE_REAL_DATA = False  # ← CAMBIA A True PARA DATOS REALES

if USE_REAL_DATA:
    try:
        df_prices_full = load_aurora_xlsb(years_to_load=[2025, 2026], verbose=True)
    except Exception as e:
        print(f"Error en carga real: {e}. Usando sintéticos.")
        df_prices_full = generate_sample_prices(start_date="2025-07-01 00:00", hours=17544)
else:
    print("USANDO DATOS SINTÉTICOS PARA DEBUG")
    df_prices_full = generate_sample_prices(start_date="2025-07-01 00:00", hours=17544)

# ==============================
# 5. OPTIMIZACIÓN
# ==============================
def optimize_bess_rolling_fast(df_window, cfg, current_soc_mwh, afrr_commitments_fixed):
    opt = cfg["optimization"]
    P_max = opt["P_MAX"]
    E_max = opt["E_MAX"]
    eta_c = opt["ETA_CH"]
    eta_d = opt["ETA_DIS"]
    dt = 1.0
    H_up = opt.get("H_up", 1)
    H_down = opt.get("H_down", 1)
    target_final = opt.get("target_final_soc", 50.0)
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
    model += E[T] == target_final
    
    model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=10))
    if pulp.LpStatus[model.status] != "Optimal":
        return None
    profit = pulp.value(model.objective)
    final_soc = pulp.value(E[T])
    return profit, final_soc

# ==============================
# 6. ESTUDIO PARAMÉTRICO
# ==============================
reserve_levels = [0, 10, 20, 30, 40, 50]
results = []

start_date = df_prices_full.index.min().normalize()
blocks_4h = [start_date + pd.Timedelta(hours=h) for h in range(0, 24, 4)]

for reserve_mw in reserve_levels:
    print(f"\nSimulando reserva aFRR = {reserve_mw} MW...")
    
    afrr_commitments = {}
    for block in blocks_4h:
        idx = df_prices_full.index.get_indexer([block], method='nearest')[0]
        t_idx = idx + 1
        afrr_commitments[t_idx] = {'up': reserve_mw, 'dn': reserve_mw * 0.8}
    
    current_soc = 50.0
    total_profit = 0.0
    
    for hour in range(24):
        start = start_date + pd.Timedelta(hours=hour)
        end = start + pd.Timedelta(hours=24)
        df_window = df_prices_full.loc[start:end]
        
        window_commitments = {}
        for t, dt in enumerate(df_window.index, 1):
            abs_idx = df_prices_full.index.get_loc(dt)
            abs_t = abs_idx + 1
            if abs_t in afrr_commitments:
                window_commitments[t] = afrr_commitments[abs_t]
        
        res = optimize_bess_rolling_fast(df_window, cfg, current_soc, window_commitments)
        if res is None:
            continue
        profit, final_soc = res
        total_profit += profit
        current_soc = final_soc
    
    results.append({
        'Reserva_aFRR_MW': reserve_mw,
        'Beneficio_Total_€': total_profit,
        'Beneficio_Promedio_Hora_€': total_profit / 24,
        'SOC_Final_MWh': current_soc
    })

results_df = pd.DataFrame(results)

# ==============================
# 7. GRÁFICOS Y RESULTADOS
# ==============================
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))

ax1.plot(results_df['Reserva_aFRR_MW'], results_df['Beneficio_Total_€'], 'o-', color='green')
ax1.set_title('Beneficio Total vs Reserva aFRR')
ax1.set_xlabel('Reserva aFRR (MW)')
ax1.set_ylabel('Beneficio (€/día)')
opt_mw = results_df.loc[results_df['Beneficio_Total_€'].idxmax(), 'Reserva_aFRR_MW']
ax1.axvline(opt_mw, color='red', linestyle='--', label=f'Óptimo: {opt_mw} MW')
ax1.legend()

# CORREGIDO: np.array()
capacity_revenue = np.array(reserve_levels) * np.mean(df_prices_full['p_sec_up'][:24]) * 24
arbitrage_revenue = results_df['Beneficio_Total_€'] - capacity_revenue
ax2.stackplot(reserve_levels, capacity_revenue, arbitrage_revenue, labels=['Capacidad', 'Arbitraje'], colors=['#1f77b4', '#ff7f0e'])
ax2.set_title('Desglose de Ingresos')
ax2.set_xlabel('Reserva aFRR (MW)')
ax2.set_ylabel('Ingresos (€/día)')
ax2.legend()

ax3.plot(results_df['Reserva_aFRR_MW'], results_df['Beneficio_Promedio_Hora_€'], 's-', color='purple')
ax3.set_title('Beneficio Promedio por Hora')
ax3.set_xlabel('Reserva aFRR (MW)')
ax3.set_ylabel('€/hora')

ax4.plot(results_df['Reserva_aFRR_MW'], results_df['SOC_Final_MWh'], 'd-', color='darkorange')
ax4.axhline(50, color='gray', linestyle='--', label='Objetivo')
ax4.set_title('SOC Final')
ax4.set_xlabel('Reserva aFRR (MW)')
ax4.set_ylabel('SOC (MWh)')
ax4.legend()

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("RESULTADOS")
print("="*60)
print(results_df.round(2).to_string(index=False))
opt_row = results_df.loc[results_df['Beneficio_Total_€'].idxmax()]
print(f"\nÓPTIMO: {opt_row['Reserva_aFRR_MW']} MW → {opt_row['Beneficio_Total_€']:.0f} €/día")