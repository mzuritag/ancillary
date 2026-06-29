# =============================================================================
# ROLLING HORIZON 18 MESES + GRÁFICO PLOTLY INTERACTIVO
# BESS 100 MW / 400 MWh — Aurora 2025-2026
# CON OPTIMIZACIÓN DAY-AHEAD + INTRADIARIO (PERFIL ACTUALIZADO)
# =============================================================================
import os
import pandas as pd
import numpy as np
from pyomo.environ import *
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# 1. CARGA DE DATOS AURORA
# =============================================================================
def load_aurora_xlsb():
    file_name = "Aurora_Jun25_IBE_Flexible_Energy_Market_Granular_Data.xlsb"
    file_path = os.path.join(os.getcwd(), file_name)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No se encuentra {file_name} en {os.getcwd()}")
    
    print(f"Cargando {file_name}...")
    df_header = pd.read_excel(file_path, sheet_name="Hourly prices - Central", 
                              header=None, nrows=60, usecols="A:R", engine='pyxlsb')
    
    header_row_idx = df_header[df_header.apply(lambda row: row.astype(str).str.contains('Timestamp', case=False).any(), axis=1)].index[0]
    data_start_row = header_row_idx + 2
    df_raw = pd.read_excel(file_path, sheet_name="Hourly prices - Central", header=None,
                           skiprows=data_start_row, nrows=30000, usecols="A:R", engine='pyxlsb')
    
    datetime_col = None
    for i in range(6):
        col = df_raw.iloc[:, i]
        if pd.api.types.is_numeric_dtype(col):
            dates = pd.to_datetime(col, unit='D', origin='1899-12-30', errors='coerce')
            if dates.notna().sum() > 1000:
                datetime_col = dates.dt.round('h')
                break
    
    df = pd.DataFrame({'Timestamp': datetime_col})
    
    # Mapeo de columnas: H=DA, J=ID, L=SecUp, N=SecDn
    mapping = {
        "H": "p_da",      # Day-Ahead (columna H)
        "J": "p_id",      # Intradiario (columna J)
        "L": "p_sec_up",  # Regulación secundaria al alza
        "N": "p_sec_dn"   # Regulación secundaria a la baja
    }
    
    for letter, name in mapping.items():
        col_idx = ord(letter.upper()) - ord('A')
        if col_idx < len(df_raw.columns):
            df[name] = pd.to_numeric(df_raw.iloc[:, col_idx], errors='coerce')
    
    df = df.dropna(subset=['Timestamp']).set_index('Timestamp')
    df = df[(df.index.year >= 2025) & (df.index.year <= 2026)]
    
    # Asegurar que tenemos todas las columnas necesarias
    required_cols = ['p_da', 'p_id', 'p_sec_up', 'p_sec_dn']
    df = df[required_cols].sort_index()
    
    print(f"Aurora cargado → {len(df)} horas ({df.index[0].date()} → {df.index[-1].date()})")
    print(f"Columnas cargadas: {list(df.columns)}")
    
    # Verificar que no hay valores NaN en precios críticos
    for col in required_cols:
        nan_count = df[col].isna().sum()
        if nan_count > 0:
            print(f"⚠️  Advertencia: {nan_count} valores NaN en columna '{col}'")
    
    return df

# =============================================================================
# 2. PARÁMETROS GLOBALES
# =============================================================================
START_DAY = "2025-07-01"
HORIZON = 24
E_max = 400.0
P_max = 100.0
eta_c = eta_d = 0.951
POI = 100.0
SoC_min = 0.10
SoC_max = 0.90

# Factores base de liquidez (inicialmente constantes)
liq_base = [1.0] * HORIZON  # liq(j) = 1 para j=0..23

# Probabilidades de activación de reservas
PrUp = [0.0] * HORIZON
PrDn = [0.0] * HORIZON

# =============================================================================
# 3. FUNCIÓN DE OPTIMIZACIÓN DAY-AHEAD
# =============================================================================
def solve_day_ahead(df_day, SoC_start, liq_base):
    """
    Optimización Day-Ahead para un día (24 horas)
    
    Args:
        df_day: DataFrame con precios del día (p_da, p_sec_up, p_sec_dn)
        SoC_start: Estado de carga inicial (fracción 0-1)
        liq_base: Lista de factores base de liquidez [24 elementos]
    
    Returns:
        dict con resultados de la optimización
    """
    model = ConcreteModel()
    model.T = RangeSet(1, HORIZON)
    model.T_state = RangeSet(0, HORIZON)
    
    # Calcular pesos w(i) = PRODUCTORIO(liq_base(j)) para j=0..i
    w_values = [1.0] * HORIZON
    w_values[0] = liq_base[0]
    for i in range(1, HORIZON):
        w_values[i] = w_values[i-1] * liq_base[i]
    model.w = Param(RangeSet(0, HORIZON-1), initialize=dict(enumerate(w_values)))
    
    # Parámetros de precios
    p_da_list = df_day['p_da'].values
    p_up_list = df_day['p_sec_up'].values
    p_dn_list = df_day['p_sec_dn'].values
    
    model.p_da = Param(model.T, initialize=dict(enumerate(p_da_list, 1)))
    model.p_up = Param(model.T, initialize=dict(enumerate(p_up_list, 1)))
    model.p_dn = Param(model.T, initialize=dict(enumerate(p_dn_list, 1)))
    
    # Probabilidades de activación
    model.PrUp = Param(model.T, initialize=dict(enumerate(PrUp, 1)))
    model.PrDn = Param(model.T, initialize=dict(enumerate(PrDn, 1)))
    
    # Variables de decisión
    model.s_da = Var(model.T, domain=NonNegativeReals, bounds=(0, P_max))
    model.b_da = Var(model.T, domain=NonNegativeReals, bounds=(0, P_max))
    model.c_up = Var(model.T, domain=NonNegativeReals, bounds=(0, P_max))
    model.c_down = Var(model.T, domain=NonNegativeReals, bounds=(0, P_max))
    model.E = Var(model.T_state, bounds=(SoC_min*E_max, SoC_max*E_max))
    model.i_charge = Var(model.T, domain=Binary)
    model.i_discharge = Var(model.T, domain=Binary)
    
    # Función objetivo
    model.obj = Objective(
        expr=sum(
            model.p_da[t] * (model.s_da[t] - model.b_da[t]) +
            model.p_up[t] * model.c_up[t] +
            model.p_dn[t] * model.c_down[t]
            for t in model.T
        ),
        sense=maximize
    )
    
    # Restricciones
    model.init_energy = Constraint(expr=model.E[0] == SoC_start * E_max)
    model.final_energy = Constraint(expr=model.E[HORIZON] == model.E[0])
    
    def balance_rule(m, t):
        return m.E[t] == m.E[t-1] \
            + eta_c * m.b_da[t] \
            - m.s_da[t] / eta_d \
            - m.PrUp[t] * m.c_up[t] / eta_d \
            + eta_c * m.PrDn[t] * m.c_down[t]
    model.balance = Constraint(model.T, rule=balance_rule)
    
    model.no_simul = Constraint(model.T, rule=lambda m, t: m.i_charge[t] + m.i_discharge[t] <= 1)
    model.charge_mode = Constraint(model.T, rule=lambda m, t: m.b_da[t] <= P_max * m.i_charge[t])
    model.discharge_mode = Constraint(model.T, rule=lambda m, t: m.s_da[t] <= P_max * m.i_discharge[t])
    
    model.poi_import = Constraint(model.T, rule=lambda m, t: m.b_da[t] + m.c_down[t] - m.c_up[t] <= POI)
    model.poi_export = Constraint(model.T, rule=lambda m, t: m.s_da[t] + m.c_up[t] - m.c_down[t] <= POI)
    
    # Restricciones de capacidad futura con ponderación
    def future_capacity_lower(m, t):
        if t == HORIZON:
            return Constraint.Skip
        future_sum = sum(
            (eta_c * m.b_da[t+i+1] - m.s_da[t+i+1] / eta_d
             - m.w[i] * m.PrUp[t+i+1] * m.c_up[t+i+1] / eta_d
             + m.w[i] * eta_c * m.PrDn[t+i+1] * m.c_down[t+i+1])
            for i in range(HORIZON - t)
        )
        return m.E[t] + future_sum >= SoC_min * E_max
    
    def future_capacity_upper(m, t):
        if t == HORIZON:
            return Constraint.Skip
        future_sum = sum(
            (eta_c * m.b_da[t+i+1] - m.s_da[t+i+1] / eta_d
             - m.w[i] * m.PrUp[t+i+1] * m.c_up[t+i+1] / eta_d
             + m.w[i] * eta_c * m.PrDn[t+i+1] * m.c_down[t+i+1])
            for i in range(HORIZON - t)
        )
        return m.E[t] + future_sum <= SoC_max * E_max
    
    model.future_lower = Constraint(RangeSet(1, HORIZON-1), rule=future_capacity_lower)
    model.future_upper = Constraint(RangeSet(1, HORIZON-1), rule=future_capacity_upper)
    
    # Restricciones de robustez
    def robust_up_rule(m, t):
        return m.E[t-1] + eta_c * m.b_da[t] - m.s_da[t] / eta_d - m.c_up[t] / eta_d >= SoC_min * E_max
    model.robust_up = Constraint(model.T, rule=robust_up_rule)
    
    def robust_down_rule(m, t):
        return m.E[t-1] + eta_c * m.b_da[t] - m.s_da[t] / eta_d + eta_c * m.c_down[t] <= SoC_max * E_max
    model.robust_down = Constraint(model.T, rule=robust_down_rule)
    
    # Resolver
    solver = SolverFactory('cbc')
    results = solver.solve(model, tee=False)
    
    if results.solver.termination_condition != TerminationCondition.optimal:
        print(f"⚠️  DA no óptimo: {results.solver.status}")
        return None
    
    return {
        'ingresos_da': value(model.obj),
        's_da': [value(model.s_da[t]) for t in model.T],
        'b_da': [value(model.b_da[t]) for t in model.T],
        'c_up': [value(model.c_up[t]) for t in model.T],
        'c_down': [value(model.c_down[t]) for t in model.T],
        'E_profile': [value(model.E[t]) for t in model.T_state],
        'SoC_final': value(model.E[HORIZON]) / E_max
    }

# =============================================================================
# 4. FUNCIÓN DE OPTIMIZACIÓN INTRADIARIA
# =============================================================================


def solve_intraday(t0, res_da, E_profile_actual, s_id_ejecutado, b_id_ejecutado, df_day, ActUp, ActDn, liq_base, PrUp_list, PrDn_list):
    """
    Optimización Intradiaria desde hora t0 hasta fin del día
    """
    model = ConcreteModel()
    model.T_id = RangeSet(t0, HORIZON)
    model.T_state = RangeSet(t0, HORIZON)
    
    # Calcular pesos w(i)
    w_values = [1.0] * HORIZON
    w_values[0] = liq_base[0]
    for i in range(1, HORIZON):
        w_values[i] = w_values[i-1] * liq_base[i]
    model.w = Param(RangeSet(0, HORIZON-1), initialize=dict(enumerate(w_values)))
    
    # Precios intradiarios
    p_id_list = df_day['p_id'].values
    model.p_id = Param(model.T_id, initialize={t: p_id_list[t-1] for t in model.T_id})
    
    # Parámetros fijos del DA
    model.s_da = Param(model.T_id, initialize={t: res_da['s_da'][t-1] for t in model.T_id})
    model.b_da = Param(model.T_id, initialize={t: res_da['b_da'][t-1] for t in model.T_id})
    model.c_up = Param(model.T_id, initialize={t: res_da['c_up'][t-1] for t in model.T_id})
    model.c_down = Param(model.T_id, initialize={t: res_da['c_down'][t-1] for t in model.T_id})
    
    # Activaciones reales
    model.ActUp = Param(model.T_id, initialize={t: ActUp[t-1] for t in model.T_id})
    model.ActDn = Param(model.T_id, initialize={t: ActDn[t-1] for t in model.T_id})
    
    # Probabilidades (para restricción futura)
    model.PrUp = Param(model.T_id, initialize={t: PrUp_list[t-1] for t in model.T_id})
    model.PrDn = Param(model.T_id, initialize={t: PrDn_list[t-1] for t in model.T_id})
    
    # Estado inicial: usar el perfil actualizado
    E_t0 = E_profile_actual[t0]
    
    # Variables de decisión ID (solo para t >= t0)
    model.s_id = Var(model.T_id, domain=NonNegativeReals, bounds=(0, P_max))
    model.b_id = Var(model.T_id, domain=NonNegativeReals, bounds=(0, P_max))
    model.E = Var(model.T_state, bounds=(SoC_min*E_max, SoC_max*E_max))
    model.i_charge_id = Var(model.T_id, domain=Binary)
    model.i_discharge_id = Var(model.T_id, domain=Binary)
    
    # Función objetivo: solo optimiza desde t0 en adelante
    model.obj = Objective(
        expr=sum(model.p_id[t] * (model.s_id[t] - model.b_id[t]) for t in model.T_id),
        sense=maximize
    )
    
    # Restricciones
    model.init_energy = Constraint(expr=model.E[t0] == E_t0)
    model.final_energy = Constraint(expr=model.E[HORIZON] == res_da['E_profile'][HORIZON])
    
    # ✅ BALANCE DE ENERGÍA CORREGIDO
    def balance_rule(m, t):
        if t == t0:
            return Constraint.Skip
        
        # Para la hora t, necesitamos considerar:
        # - Si t < t0: Ya fue ejecutada (no deberíamos estar aquí, pero por seguridad)
        # - Si t == t0: Es la hora actual (usamos las decisiones que optimizamos)
        # - Si t > t0: Son horas futuras (usamos las decisiones que optimizamos)
        
        # Decisiones ID para la hora t:
        # - Si t < t0: usar s_id_ejecutado[t-1], b_id_ejecutado[t-1] (ya ejecutadas)
        # - Si t >= t0: usar m.s_id[t], m.b_id[t] (que estamos optimizando)
        
        # Como T_id empieza en t0, todas las horas aquí son >= t0
        # Por tanto, usamos las nuevas variables de decisión
        
        # PERO: para el estado E[t-1], si t-1 < t0, necesitamos las decisiones ya ejecutadas
        
        if t-1 < t0:
            # La hora anterior ya fue ejecutada
            # El balance debe usar las decisiones ID ejecutadas de t-1
            s_id_prev = s_id_ejecutado[t-2] if t > 1 else 0.0  # t-2 porque lista es 0-indexed
            b_id_prev = b_id_ejecutado[t-2] if t > 1 else 0.0
            
            # Pero esto es incorrecto porque E[t-1] ya está fijo por E_t0
            # Este caso no debería ocurrir si t0 es correcto
            return Constraint.Skip
        else:
            # Ambas horas (t-1 y t) están siendo optimizadas
            return m.E[t] == m.E[t-1] \
                + eta_c * (m.b_da[t] + m.b_id[t]) \
                - (m.s_da[t] + m.s_id[t]) / eta_d \
                - m.ActUp[t] * m.c_up[t] / eta_d \
                + eta_c * m.ActDn[t] * m.c_down[t]
    
    model.balance = Constraint(RangeSet(t0+1, HORIZON), rule=balance_rule)
    
    # ✅ RESTRICCIONES DE CAPACIDAD FUTURA CORREGIDAS
    def future_capacity_lower(m, t):
        if t >= HORIZON:
            return Constraint.Skip
        
        future_sum = 0.0
        for i in range(HORIZON - t):
            future_t = t + i + 1
            
            # Para cada hora futura, usar decisiones correctas:
            # - Si future_t < t0: usar ejecutadas (pero esto no debería ocurrir)
            # - Si future_t >= t0: usar las que estamos optimizando
            
            if future_t >= t0:
                future_sum += (
                    eta_c * (m.b_da[future_t] + m.b_id[future_t])
                    - (m.s_da[future_t] + m.s_id[future_t]) / eta_d
                    - m.w[i] * m.PrUp[future_t] * m.c_up[future_t] / eta_d
                    + m.w[i] * eta_c * m.PrDn[future_t] * m.c_down[future_t]
                )
            else:
                # Hora ya ejecutada (no debería ocurrir si t >= t0)
                s_id_exec = s_id_ejecutado[future_t-1]
                b_id_exec = b_id_ejecutado[future_t-1]
                future_sum += (
                    eta_c * (m.b_da[future_t] + b_id_exec)
                    - (m.s_da[future_t] + s_id_exec) / eta_d
                    - m.w[i] * m.PrUp[future_t] * m.c_up[future_t] / eta_d
                    + m.w[i] * eta_c * m.PrDn[future_t] * m.c_down[future_t]
                )
        
        return m.E[t] + future_sum >= SoC_min * E_max
    
    def future_capacity_upper(m, t):
        if t >= HORIZON:
            return Constraint.Skip
        
        future_sum = 0.0
        for i in range(HORIZON - t):
            future_t = t + i + 1
            
            if future_t >= t0:
                future_sum += (
                    eta_c * (m.b_da[future_t] + m.b_id[future_t])
                    - (m.s_da[future_t] + m.s_id[future_t]) / eta_d
                    - m.w[i] * m.PrUp[future_t] * m.c_up[future_t] / eta_d
                    + m.w[i] * eta_c * m.PrDn[future_t] * m.c_down[future_t]
                )
            else:
                s_id_exec = s_id_ejecutado[future_t-1]
                b_id_exec = b_id_ejecutado[future_t-1]
                future_sum += (
                    eta_c * (m.b_da[future_t] + b_id_exec)
                    - (m.s_da[future_t] + s_id_exec) / eta_d
                    - m.w[i] * m.PrUp[future_t] * m.c_up[future_t] / eta_d
                    + m.w[i] * eta_c * m.PrDn[future_t] * m.c_down[future_t]
                )
        
        return m.E[t] + future_sum <= SoC_max * E_max
    
    model.future_lower = Constraint(RangeSet(t0, HORIZON-1), rule=future_capacity_lower)
    model.future_upper = Constraint(RangeSet(t0, HORIZON-1), rule=future_capacity_upper)
    
    # ✅ RESTRICCIONES POI CORREGIDAS
    # Para horas >= t0, solo usar las nuevas decisiones ID
    model.poi_import = Constraint(model.T_id, 
        rule=lambda m, t: m.b_da[t] + m.b_id[t] + m.c_down[t] - m.c_up[t] <= POI)
    model.poi_export = Constraint(model.T_id,
        rule=lambda m, t: m.s_da[t] + m.s_id[t] + m.c_up[t] - m.c_down[t] <= POI)
    
    # No simultaneidad ID
    model.no_simul_id = Constraint(model.T_id,
        rule=lambda m, t: m.i_charge_id[t] + m.i_discharge_id[t] <= 1)
    model.charge_mode_id = Constraint(model.T_id,
        rule=lambda m, t: m.b_id[t] <= P_max * m.i_charge_id[t])
    model.discharge_mode_id = Constraint(model.T_id,
        rule=lambda m, t: m.s_id[t] <= P_max * m.i_discharge_id[t])
    
    # Resolver
    solver = SolverFactory('cbc')
    results = solver.solve(model, tee=False)
    
    if results.solver.termination_condition != TerminationCondition.optimal:
        print(f"⚠️  ID t0={t0} no óptimo: {results.solver.status}")
        return None
    
    # Extraer perfil de energía actualizado
    E_profile_new = [0.0] * (HORIZON + 1)
    for t in range(t0, HORIZON + 1):
        E_profile_new[t] = value(model.E[t])
    
    return {
        't0': t0,
        'ingresos_id': value(model.obj),
        's_id': [value(model.s_id[t]) if t >= t0 else 0 for t in range(1, HORIZON+1)],
        'b_id': [value(model.b_id[t]) if t >= t0 else 0 for t in range(1, HORIZON+1)],
        'E_profile_new': E_profile_new
    }

def rolling_horizon_da_id(df_prices, SoC_initial, liq_base):
    """
    Ejecuta rolling horizon: optimización DA seguida de optimizaciones ID hora a hora
    con actualización progresiva del perfil de energía - VERSIÓN CORREGIDA CON LOGGING
    """
    results_da = []
    results_id = []
    
    SoC_current = SoC_initial
    num_days = len(df_prices) // HORIZON
    
    # Archivo de log
    log_file = open('debug_energy_balance.txt', 'w')
    
    print(f"\n{'='*80}")
    print(f"INICIANDO ROLLING HORIZON: {num_days} días")
    print(f"{'='*80}\n")
    
    for day in range(num_days):
        day_start = day * HORIZON
        day_end = (day + 1) * HORIZON
        df_day = df_prices.iloc[day_start:day_end].copy()
        date_str = df_day.index[0].strftime('%Y-%m-%d')
        
        # ============ OPTIMIZACIÓN DAY-AHEAD ============
        res_da = solve_day_ahead(df_day, SoC_current, liq_base)
        
        if res_da is None:
            print(f"❌ Día {day+1}/{num_days} ({date_str}): DA FALLÓ")
            log_file.write(f"\n{'='*80}\n")
            log_file.write(f"DÍA {day}: {date_str} - DA FALLÓ\n")
            log_file.write(f"{'='*80}\n")
            SoC_current = 0.5
            continue
        
        res_da['day'] = day
        res_da['date'] = date_str
        results_da.append(res_da)

        
        log_file.write(f"\n{'='*80}\n")
        log_file.write(f"DÍA {day}: {date_str}\n")
        log_file.write(f"\n-----------------------------------------------------------\n")
        
        log_file.write(f"SoC inicial: {SoC_current:.4f}\n")
        log_file.write(f"E inicial: {SoC_current * E_max:.2f} MWh\n")
        log_file.write(f"\nPerfil DA:\n")
        for t in range(25):
            log_file.write(f"  E[{t}] = {res_da['E_profile'][t]:.2f} MWh\n")
        
        print(f"✓ Día {day+1}/{num_days} ({date_str}): DA={res_da['ingresos_da']:,.0f}€", end="")
        
        # ============ OPTIMIZACIONES INTRADIARIAS ============
        
        # NO actualizar el perfil - usar solo el inicial del DA
        # El perfil actualizado solo se usa para verificación, no para optimización
        E_profile_actual = res_da['E_profile'].copy()
        
        # Decisiones ID ejecutadas (una por hora)
        s_id_ejecutado = [0.0] * HORIZON
        b_id_ejecutado = [0.0] * HORIZON
        
        # Activaciones reales
        ActUp = [0.0] * HORIZON
        ActDn = [0.0] * HORIZON
        
        ingresos_id_total = 0
        
        log_file.write(f"\n-----------------------------------------------------------\n")

        log_file.write(f"OPTIMIZACIONES INTRADIARIAS\n")
        log_file.write(f"\n-----------------------------------------------------------\n")
        
        
        for t0 in range(1, HORIZON + 1):
            log_file.write(f"\n>>> t0 = {t0} <<<\n")
            
            # CRÍTICO: Recalcular E(t0-1) con decisiones ID ejecutadas
            if t0 == 1:
                E_t0_minus_1_real = res_da['E_profile'][0]  # E(0) inicial
                log_file.write(f"E({t0-1}) = E(0) inicial = {E_t0_minus_1_real:.2f} MWh\n")
            else:
                # Reconstruir E(t0-1) con todas las decisiones ID ejecutadas hasta ahora
                E_t0_minus_1_real = res_da['E_profile'][0]  # Partir de E(0)
                log_file.write(f"Reconstruyendo E({t0-1}) desde E(0) = {E_t0_minus_1_real:.2f} MWh:\n")
                
                for h in range(1, t0):
                    E_before = E_t0_minus_1_real
                    # Aplicar balance para hora h con decisiones reales
                    delta_E = (
                        eta_c * (res_da['b_da'][h-1] + b_id_ejecutado[h-1])
                        - (res_da['s_da'][h-1] + s_id_ejecutado[h-1]) / eta_d
                        - ActUp[h-1] * res_da['c_up'][h-1] / eta_d
                        + eta_c * ActDn[h-1] * res_da['c_down'][h-1]
                    )
                    E_t0_minus_1_real = E_t0_minus_1_real + delta_E
                    
                    log_file.write(f"  h={h}: E={E_before:.2f} + deltaE={delta_E:.2f} arrow E={E_t0_minus_1_real:.2f} MWh\n")
                    log_file.write(f"    (b_da={res_da['b_da'][h-1]:.2f}, b_id={b_id_ejecutado[h-1]:.2f}, ")
                    log_file.write(f"s_da={res_da['s_da'][h-1]:.2f}, s_id={s_id_ejecutado[h-1]:.2f}, ")
                    log_file.write(f"ActUp={ActUp[h-1]:.2f}, ActDn={ActDn[h-1]:.2f})\n")
            
            # Actualizar el perfil con el estado real calculado
            E_profile_actual[t0-1] = E_t0_minus_1_real
            E_profile_actual[t0] = E_t0_minus_1_real  # Este es el valor que se pasará
            
            log_file.write(f"E_profile_actual[{t0-1}] antes optimización = {E_profile_actual[t0-1]:.2f} MWh\n")
            log_file.write(f"E_profile_actual[{t0}] antes optimización = {E_profile_actual[t0]:.2f} MWh\n")
            
            res_id = solve_intraday(
                t0=t0,
                res_da=res_da,
                E_profile_actual=E_profile_actual,
                s_id_ejecutado=s_id_ejecutado,
                b_id_ejecutado=b_id_ejecutado,
                df_day=df_day,
                ActUp=ActUp,
                ActDn=ActDn,
                liq_base=liq_base,
                PrUp_list=PrUp,
                PrDn_list=PrDn
            )
            
            if res_id is not None:
                res_id['day'] = day
                res_id['date'] = date_str
                results_id.append(res_id)
                ingresos_id_total += res_id['ingresos_id']
                
                # Logging de decisiones
                log_file.write(f"\nDecisiones optimizadas:\n")
                log_file.write(f"  s_da[{t0}] = {res_da['s_da'][t0-1]:.2f} MW\n")
                log_file.write(f"  b_da[{t0}] = {res_da['b_da'][t0-1]:.2f} MW\n")
                log_file.write(f"  s_id[{t0}] = {res_id['s_id'][t0-1]:.2f} MW\n")
                log_file.write(f"  b_id[{t0}] = {res_id['b_id'][t0-1]:.2f} MW\n")
                log_file.write(f"  c_up[{t0}] = {res_da['c_up'][t0-1]:.2f} MW\n")
                log_file.write(f"  c_down[{t0}] = {res_da['c_down'][t0-1]:.2f} MW\n")
                log_file.write(f"  ActUp[{t0}] = {ActUp[t0-1]:.2f}\n")
                log_file.write(f"  ActDn[{t0}] = {ActDn[t0-1]:.2f}\n")
                log_file.write(f"  Ingresos ID = {res_id['ingresos_id']:.2f} €\n")
                
                # Calcular balance manualmente para verificación
                delta_E_verificacion = (
                    eta_c * (res_da['b_da'][t0-1] + res_id['b_id'][t0-1])
                    - (res_da['s_da'][t0-1] + res_id['s_id'][t0-1]) / eta_d
                    - ActUp[t0-1] * res_da['c_up'][t0-1] / eta_d
                    + eta_c * ActDn[t0-1] * res_da['c_down'][t0-1]
                )
                
                log_file.write(f"\nBalance de energía hora {t0}:\n")
                log_file.write(f"  deltaE calculado = {delta_E_verificacion:.2f} MWh\n")
                
                if t0 < HORIZON:
                    E_new_calculado = E_profile_actual[t0-1] + delta_E_verificacion
                    log_file.write(f"  E[{t0}] nuevo (calculado) = {E_new_calculado:.2f} MWh\n")
                    log_file.write(f"  E[{t0}] nuevo (optimizado) = {res_id['E_profile_new'][t0]:.2f} MWh\n")
                    log_file.write(f"  Diferencia = {abs(E_new_calculado - res_id['E_profile_new'][t0]):.4f} MWh\n")
                else:
                    log_file.write(f"  E[{HORIZON}] nuevo (optimizado) = {res_id['E_profile_new'][HORIZON]:.2f} MWh\n")
                
                # Guardar solo la decisión ejecutada en hora t0
                s_id_ejecutado[t0-1] = res_id['s_id'][t0-1]
                b_id_ejecutado[t0-1] = res_id['b_id'][t0-1]
                
                # Actualizar E_profile_actual con estados futuros de esta optimización
                for t in range(t0, HORIZON + 1):
                    E_profile_actual[t] = res_id['E_profile_new'][t]
                
                log_file.write(f"E_profile_actual[{t0}] después optimización = {E_profile_actual[t0]:.2f} MWh\n")
                
                # Verificar límites
                if E_profile_actual[t0] < SoC_min * E_max or E_profile_actual[t0] > SoC_max * E_max:
                    log_file.write(f"    VIOLACIÓN DE LÍMITES!\n")
                    log_file.write(f"  Límites: [{SoC_min*E_max:.2f}, {SoC_max*E_max:.2f}]\n")
                
                if E_profile_actual[t0] < 0:
                    log_file.write(f"   ENERGÍA NEGATIVA!\n")
                
            else:
                log_file.write(f"   Optimización FALLÓ\n")
                print(f"\n⚠️  ID fallida en t0={t0}")
        
        print(f" + ID={ingresos_id_total:,.0f}€ → Total={res_da['ingresos_da']+ingresos_id_total:,.0f}€")
        
        # Actualizar SoC para siguiente día con el perfil final
        SoC_current = E_profile_actual[HORIZON] / E_max
        log_file.write(f"\nSoC final día: {SoC_current:.4f}\n")
        log_file.write(f"E final: {E_profile_actual[HORIZON]:.2f} MWh\n")
        
        if (day + 1) % 30 == 0:
            print(f"\n--- Progreso: {day+1}/{num_days} días completados ---\n")
    
    log_file.close()
    
    print(f"\n{'='*80}")
    print(f"ROLLING HORIZON COMPLETADO")
    print(f"  Días DA exitosos: {len(results_da)}/{num_days}")
    print(f"  Optimizaciones ID: {len(results_id)}")
    print(f"Log guardado en: /mnt/user-data/outputs/debug_energy_balance.txt")
    print(f"{'='*80}\n")
    
    return results_da, results_id

# =============================================================================
# 6. EJECUCIÓN PRINCIPAL
# =============================================================================
if __name__ == "__main__":
    # Cargar datos de precios
    print("\n" + "="*80)
    print("CARGANDO DATOS DE AURORA")
    print("="*80)
    df_prices = load_aurora_xlsb()
    df_prices = df_prices[df_prices.index >= START_DAY].copy()
    df_prices = df_prices.iloc[:1 * HORIZON].copy() #limite 5 d'ias para test
    
    
    print(f"\nPeriodo a optimizar: {df_prices.index[0].date()} → {df_prices.index[-1].date()} ({len(df_prices)//24} días)")
    print(f"\nEstadísticas de precios:")
    print(f"  DA:    media={df_prices['p_da'].mean():.2f} €/MWh, min={df_prices['p_da'].min():.2f}, max={df_prices['p_da'].max():.2f}")
    print(f"  ID:    media={df_prices['p_id'].mean():.2f} €/MWh, min={df_prices['p_id'].min():.2f}, max={df_prices['p_id'].max():.2f}")
    print(f"  SecUp: media={df_prices['p_sec_up'].mean():.2f} €/MW, min={df_prices['p_sec_up'].min():.2f}, max={df_prices['p_sec_up'].max():.2f}")
    print(f"  SecDn: media={df_prices['p_sec_dn'].mean():.2f} €/MW, min={df_prices['p_sec_dn'].min():.2f}, max={df_prices['p_sec_dn'].max():.2f}")
    
    # Ejecutar rolling horizon con DA + ID
    results_da, results_id = rolling_horizon_da_id(df_prices, SoC_initial=0.5, liq_base=liq_base)
    
    # Calcular ingresos totales
    ingresos_da_total = sum(r['ingresos_da'] for r in results_da)
    ingresos_id_total = sum(r['ingresos_id'] for r in results_id)
    ingresos_totales = ingresos_da_total + ingresos_id_total
    
    print(f"\n{'='*80}")
    print(f"RESUMEN FINANCIERO")
    print(f"{'='*80}")
    print(f"Ingresos Day-Ahead:   {ingresos_da_total:>15,.0f} €")
    print(f"Ingresos Intradiario: {ingresos_id_total:>15,.0f} €")
    print(f"{'─'*80}")
    print(f"INGRESOS TOTALES:     {ingresos_totales:>15,.0f} €")
    print(f"{'='*80}\n")
    
    # Crear DataFrame de resultados para análisis
    df_results_da = pd.DataFrame(results_da)
    
    # Agrupar resultados ID por día
    if len(results_id) > 0:
        df_results_id_daily = pd.DataFrame(results_id).groupby('day').agg({
            'ingresos_id': 'sum'
        }).reset_index()
        
        print("Primeros 5 días - Resultados DA:")
        print(df_results_da[['date', 'ingresos_da', 'SoC_final']].head())
        
        print("\nPrimeros 5 días - Ingresos ID totales:")
        print(df_results_id_daily.head())
    else:
        print("⚠️  No se completaron optimizaciones ID")