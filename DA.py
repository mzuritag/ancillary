# battery_optimization_aurora_complete.py
# Versión FINAL 100 % funcional con datos Aurora + modelo completo

import os
import pandas as pd
import numpy as np
from pyomo.environ import *
import matplotlib.pyplot as plt

# ==============================
# CONFIGURACIÓN
# ==============================
USE_REAL_DATA = True
START_DAY = "2025-07-01"          # Día desde el que empezamos la optimización
HORIZON_HOURS = 24                # Normalmente 24 para day-ahead

# ==============================
# FUNCIÓN FALLBACK SINTÉTICA
# ==============================
def generate_sample_prices(hours=8760*2):
    dates = pd.date_range(start="2025-01-01", periods=hours, freq='H')
    np.random.seed(42)
    base = 45
    df = pd.DataFrame(index=dates)
    df['p_da']      = base + 30 * np.sin(np.pi * np.arange(len(df)) / 12) + np.random.normal(0, 8, len(df))
    df['p_sec_up']  = 20 + np.random.normal(0, 12, len(df))
    df['p_sec_dn']  = 15 + np.random.normal(0, 10, len(df))
    return df

# ==============================
# CARGA DE AURORA (tu código mejorado)
# ==============================
def load_aurora_xlsb(
    file_name="Aurora_Jun25_IBE_Flexible_Energy_Market_Granular_Data.xlsb",
    sheet_name="Hourly prices - Central",
    years_to_load=[2025, 2026],
    verbose=True
):
    file_path = os.path.join(os.getcwd(), file_name)
    if not os.path.exists(file_path):
        if verbose:
            print(f"Archivo Aurora no encontrado → usando datos sintéticos")
        return None

    if verbose:
        print(f"Cargando {file_name}...")

    # [Tu código original de detección de header y lectura, ligeramente limpiado]
    # (lo mantengo idéntico pero con try/except más robusto)
    try:
        df_header = pd.read_excel(file_path, sheet_name=sheet_name, header=None,
                                  nrows=60, usecols="A:R", engine='pyxlsb')
        header_row = df_header[df_header.apply(lambda row: row.astype(str).str.contains('Timestamp', case=False).any(), axis=1)]
        if header_row.empty:
            raise ValueError("No se encontró fila con 'Timestamp'")
        header_row_idx = header_row.index[0]
        data_start_row = header_row_idx + 2

        df_raw = pd.read_excel(file_path, sheet_name=sheet_name, header=None,
                               skiprows=data_start_row, nrows=30000, usecols="A:R", engine='pyxlsb')

        # Detectar columna de fecha (Excel serial)
        datetime_col = None
        for i in range(6):
            col = df_raw.iloc[:, i]
            if pd.api.types.is_numeric_dtype(col):
                dates = pd.to_datetime(col, unit='D', origin='1899-12-30', errors='coerce')
                if dates.notna().sum() > 1000:
                    datetime_col = dates.dt.round('H')
                    break

        df = pd.DataFrame({'Timestamp': datetime_col})
        mapping = {"H": "p_da", "L": "p_sec_up", "N": "p_sec_dn"}  # Solo los que necesitamos
        for letter, name in mapping.items():
            col_idx = ord(letter.upper()) - ord('A')
            if col_idx < len(df_raw.columns):
                df[name] = pd.to_numeric(df_raw.iloc[:, col_idx], errors='coerce')

        df = df.dropna(subset=['Timestamp'])
        df = df[df['Timestamp'].dt.year.isin(years_to_load)]
        df = df.set_index('Timestamp').sort_index()
        df = df[['p_da', 'p_sec_up', 'p_sec_dn']]
        if verbose:
            print(f"Aurora cargado → {len(df)} horas ({df.index[0].date()} a {df.index[-1].date()})")
        return df

    except Exception as e:
        if verbose:
            print(f"Error leyendo Aurora: {e} → usando datos sintéticos")
        return None

# ==============================
# MODELO COMPLETO (TODAS LAS RESTRICCIONES DENTRO)
# ==============================
def create_bess_milp_model_aurora(
    df_prices,                     # DataFrame con al menos 24 filas y columnas p_da, p_sec_up, p_sec_dn
    P_max=100.0, E_max=400.0,
    eta_c=0.95, eta_d=0.95,
    SoC_0=0.50, SoC_min=0.10, SoC_max=0.90,
    POI=100.0,
    T=24,
    w=None, PrUp=None, PrDn=None
):
    if len(df_prices) < T:
        raise ValueError(f"DataFrame debe tener al menos {T} filas")

    # Extraer ventana
    window = df_prices.iloc[:T]
    p_da_list   = window['p_da'].tolist()
    p_up_list   = window['p_sec_up'].tolist()
    p_down_list = window['p_sec_dn'].tolist()

    model = ConcreteModel("BESS_Aurora")

    # Conjuntos
    model.T = RangeSet(0, T-1)

    # Parámetros fijos
    model.P_max = Param(initialize=P_max)
    model.E_max = Param(initialize=E_max)
    model.eta_c = Param(initialize=eta_c)
    model.eta_d = Param(initialize=eta_d)
    model.t_step = Param(initialize=1.0)
    model.POI    = Param(initialize=POI)
    model.E_min  = Param(initialize=SoC_min * E_max)
    model.E_maxv = Param(initialize=SoC_max * E_max)   # E_max_val

    # Precios como Param indexado
    model.p_da   = Param(model.T, initialize=dict(enumerate(p_da_list)))
    model.p_up   = Param(model.T, initialize=dict(enumerate(p_up_list)))
    model.p_down = Param(model.T, initialize=dict(enumerate(p_down_list)))

    # Pesos y probabilidades (default conservador)
    w_default = [1.0] * T if w is None else w
    PrUp_default = [1.0] * T if PrUp is None else PrUp
    PrDn_default = [1.0] * T if PrDn is None else PrDn
    model.w    = Param(model.T, initialize=dict(enumerate(w_default)))
    model.PrUp = Param(model.T, initialize=dict(enumerate(PrUp_default)))
    model.PrDn = Param(model.T, initialize=dict(enumerate(PrDn_default)))

    # Variables
    model.s_da  = Var(model.T, within=NonNegativeReals, bounds=(0, P_max))
    model.b_da  = Var(model.T, within=NonNegativeReals, bounds=(0, P_max))
    model.c_up  = Var(model.T, within=NonNegativeReals, bounds=(0, P_max))
    model.c_down= Var(model.T, within=NonNegativeReals, bounds=(0, P_max))
    model.charge_i    = Var(model.T, within=Binary)
    model.discharge_i = Var(model.T, within=Binary)
    model.E = Var(model.T, bounds=(SoC_min*E_max, SoC_max*E_max))

    # Objetivo
    def obj_rule(m):
        return (
            sum(m.p_da[t]   * (m.s_da[t] - m.b_da[t]) for t in m.T) +
            sum(m.p_up[t]   * m.c_up[t]   for t in m.T) +
            sum(m.p_down[t] * m.c_down[t] for t in m.T)
        )
    model.obj = Objective(rule=obj_rule, sense=maximize)

    # 1. Energía inicial
    model.init_E = Constraint(rule=lambda m: m.E[0] == SoC_0 * E_max)

    # 2. Condición cíclica
    model.cyclic = Constraint(rule=lambda m: m.E[T-1] == SoC_0 * E_max)

    # 3. Balance de energía
    def balance(m, t):
        if t == 0: return Constraint.Skip
        return m.E[t] == (
            m.E[t-1]
            + m.b_da[t]   * eta_c
            - m.s_da[t]   / eta_d
            - m.PrUp[t]   * m.c_up[t]   / eta_d
            + m.PrDn[t]   * m.c_down[t] * eta_c
        )
    model.balance = Constraint(model.T, rule=balance)

    # 4. Reserva de capacidad futura (upper & lower)
    def future_upper(m, t):
        if t >= T-2: return Constraint.Skip
        s = sum((
            m.b_da[t+i]   * eta_c
            - m.s_da[t+i] / eta_d
            - m.PrUp[t+i] * m.c_up[t+i]   / eta_d * m.w[i]
            + m.PrDn[t+i] * m.c_down[t+i] * eta_c   * m.w[i]
        ) for i in range(1, T-t-1+1) if t+i < T)
        return m.E[t] + s <= E_max
    model.future_upper = Constraint(model.T, rule=future_upper)

    def future_lower(m, t):
        if t >= T-2: return Constraint.Skip
        s = sum((
            m.b_da[t+i]   * eta_c
            - m.s_da[t+i] / eta_d
            - m.PrUp[t+i] * m.c_up[t+i]   / eta_d * m.w[i]
            + m.PrDn[t+i] * m.c_down[t+i] * eta_c   * m.w[i]
        ) for i in range(1, T-t-1+1) if t+i < T)
        return m.E[t] + s >= SoC_min * E_max
    model.future_lower = Constraint(model.T, rule=future_lower)

    # 5–10. Resto de restricciones (igual que versión anterior)
    model.no_simul = Constraint(model.T, rule=lambda m, t: m.charge_i[t] + m.discharge_i[t] <= 1)
    model.charge_mode = Constraint(model.T, rule=lambda m, t: m.b_da[t] <= P_max * m.charge_i[t])
    model.discharge_mode = Constraint(model.T, rule=lambda m, t: m.s_da[t] <= P_max * m.discharge_i[t])

    model.poi_import = Constraint(model.T, rule=lambda m, t: m.b_da[t] + m.c_down[t] - m.c_up[t] <= POI)
    model.poi_export = Constraint(model.T, rule=lambda m, t: m.s_da[t] + m.c_up[t]   - m.c_down[t] <= POI)

    def robust_up(m, t):
        if t == 0: return Constraint.Skip
        return m.E[t-1] + m.b_da[t]*eta_c - m.s_da[t]/eta_d - m.c_up[t]/eta_d >= SoC_min*E_max
    model.robust_up = Constraint(model.T, rule=robust_up)

    def robust_down(m, t):
        if t == 0: return Constraint.Skip
        return m.E[t-1] + m.b_da[t]*eta_c - m.s_da[t]/eta_d + m.c_down[t]*eta_c <= SoC_max*E_max
    model.robust_down = Constraint(model.T, rule=robust_down)

    return model

# ==============================
# MAIN – Todo junto y funcionando
# ==============================
if __name__ == "__main__":
    # 1. Cargar precios
    df_all = load_aurora_xlsb() if USE_REAL_DATA else generate_sample_prices()

    if df_all is None:
        df_all = generate_sample_prices()

    # Filtrar desde START_DAY
    start_ts = pd.Timestamp(START_DAY)
    df_all = df_all[df_all.index >= start_ts]

    # 2. Tomar ventana de 24h
    df_window = df_all.iloc[:HORIZON_HOURS]

    print(f"Optimizando día: {df_window.index[0].date()}")

    # 3. Parámetros de incertidumbre (ajusta a tu criterio)
    w    = [0.99**i for i in range(HORIZON_HOURS)]   # decreciente
    PrUp = [0.35] * HORIZON_HOURS
    PrDn = [0.30] * HORIZON_HOURS

    # 4. Crear y resolver
    model = create_bess_milp_model_aurora(
        df_prices=df_window,
        P_max=100, E_max=400,
        eta_c=0.951, eta_d=0.951,
        w=w, PrUp=PrUp, PrDn=PrDn
    )

    solver = SolverFactory('cbc')   # 'gurobi' o 'cbc'
    results = solver.solve(model, tee=True)
# ------------------------------------------------------------------
# RESULTADOS + GRÁFICO FINAL (100 % corregido y bonito)
# ------------------------------------------------------------------
    if results.solver.status == 'ok' and results.solver.termination_condition == 'optimal':
        ingresos = value(model.obj)
        print(f"\nIngresos óptimos día {df_window.index[0].date()}: {ingresos:,.2f} €\n")

        # Parámetros físicos (los mismos que usaste en el modelo)
        E_max    = 400.0
        SoC_0    = 0.50
        SoC_min  = 0.10
        SoC_max  = 0.90

        # Extracción de resultados
        E_profile = [value(model.E[t]) for t in model.T]

        # Gráfico profesional
        plt.figure(figsize=(14, 7))
        hours = df_window.index.strftime("%H:%M")

        plt.plot(hours, E_profile, 'o-', linewidth=2.5, color='#1f77b4', label='SoC óptimo (MWh)')
        plt.axhline(SoC_min * E_max, color='red',   linestyle='--', linewidth=2, label=f'SoC mínimo ({SoC_min*100:.0f} %) → {SoC_min*E_max:.0f} MWh')
        plt.axhline(SoC_max * E_max, color='red',   linestyle='--', linewidth=2, label=f'SoC máximo ({SoC_max*100:.0f} %) → {SoC_max*E_max:.0f} MWh')
        plt.axhline(SoC_0   * E_max, color='green', linestyle='-',  linewidth=2.5, alpha=0.7, label=f'SoC inicial/final ({SoC_0*100:.0f} %) → {SoC_0*E_max:.0f} MWh')

        plt.title(f"Batería 100 MW / 400 MWh — Estrategia óptima día {df_window.index[0].date()}\n"
                f"Ingresos día: {ingresos:,.0f} €  (Aurora 2025 forecast)", fontsize=16, pad=20)
        plt.xlabel("Hora del día", fontsize=12)
        plt.ylabel("Energía almacenada (MWh)", fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    else:
        print("El solver no encontró solución óptima:", results.solver.termination_condition)