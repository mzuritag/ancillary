# load_aurora.py
import pandas as pd
import os
import numpy as np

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
    
    print(f"Leyendo: {file_path}")
    print(f"Hoja: '{sheet_name}'")
    
    # === 1. Leer encabezado ===
    df_header = pd.read_excel(
        file_path,
        sheet_name=sheet_name,
        header=None,
        nrows=max_rows_to_search,
        usecols="A:R",
        engine='pyxlsb'
    )
    
    header_row_idx = None
    for idx, row in df_header.iterrows():
        if row.astype(str).str.contains("Timestamp", case=False, na=False).any():
            header_row_idx = idx
            print(f"Encabezado 'Timestamp' detectado en fila: {idx + 1} (índice {idx})")
            break
    
    if header_row_idx is None:
        raise ValueError("No se encontró fila con 'Timestamp'.")
    
    # === 2. DATOS EMPIEZAN 2 FILAS DESPUÉS ===
    data_start_row = header_row_idx + 2
    print(f"Datos reales empiezan en fila: {data_start_row + 1} (índice {data_start_row})")
    
    # === 3. Leer datos reales ===
    df_raw = pd.read_excel(
        file_path,
        sheet_name=sheet_name,
        header=None,
        skiprows=data_start_row,
        usecols="A:R",
        engine='pyxlsb'
    )
    
    if df_raw.empty:
        raise ValueError("No hay datos después de la fila de encabezado + 2.")
    
    # === 4. DETECTAR COLUMNA DATETIME (número Excel) ===
    datetime_col_idx = None
    raw_timestamps = None
    best_valid_count = 0
    
    for col_idx in range(min(5, len(df_raw.columns))):
        col_data = df_raw.iloc[:, col_idx]
        if pd.api.types.is_numeric_dtype(col_data):
            # Convertir con origen correcto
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
    
    # === 5. REDONDEAR A HORA MÁS CERCANA ===
    valid_timestamps = raw_timestamps.dt.round('H')  # ← HORA MÁS CERCANA
    print(f"Timestamps redondeados a hora más cercana (0-23).")
    
    # === 6. Extraer datos ===
    data_cols = {}
    for range_str, var_name in data_ranges.items():
        col_letter = range_str[0]
        col_idx = ord(col_letter.upper()) - ord('A')
        if col_idx < len(df_raw.columns):
            data_cols[col_idx] = var_name
    
    # === 7. Construir DataFrame ===
    df_final = pd.DataFrame()
    df_final['Timestamp'] = valid_timestamps
    for col_idx, var_name in data_cols.items():
        df_final[var_name] = pd.to_numeric(df_raw.iloc[:, col_idx], errors='coerce')
    
    # === 8. Filtrar años ===
    df_final = df_final.dropna(subset=['Timestamp'])
    df_final['year'] = df_final['Timestamp'].dt.year
    available_years = sorted(df_final['year'].unique())
    print(f"Años disponibles: {available_years}")
    
    df_filtered = df_final[df_final['year'].isin(years_to_load)].copy()
    
    if df_filtered.empty:
        raise ValueError(f"No hay datos para {years_to_load}. Disponibles: {available_years}")
    
    # === 9. Índice y columnas finales ===
    df_prices = df_filtered.set_index('Timestamp')[list(data_ranges.values())]
    
    # === 10. Rellenar Balancing con 0 ===
    if fillna_balancing:
        df_prices['p_bal_up'] = df_prices['p_bal_up'].fillna(0.0)
        df_prices['p_bal_dn'] = df_prices['p_bal_dn'].fillna(0.0)
    
    # === 11. Ordenar ===
    df_prices = df_prices.sort_index()
    
    # === 12. SUPERVISIÓN (CON HORA) ===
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
# =============================================
# MAIN
# =============================================
if __name__ == "__main__":
    df_prices_full = load_aurora_xlsb(
    file_name="Aurora_Jun25_IBE_Flexible_Energy_Market_Granular_Data.xlsb",
    years_to_load=[2025, 2026],
    verbose=True
    )

    print(f"\nDatos en memoria: {len(df_prices_full)} horas")
    print(f"Desde: {df_prices_full.index.min()} → Hasta: {df_prices_full.index.max()}")


