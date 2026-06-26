import numpy as np
import pandas as pd
import requests
import json
from datetime import datetime

def obtener_parametros_directo(usuario, password):
    # 1. Definir rango de fechas (últimos 5 años)
    fecha_fin = datetime.now().strftime("%Y-%m-%d")
    fecha_inicio = f"{datetime.now().year - 5}-01-01"
    
    # Código oficial de la serie para el Dólar Observado diario
    serie_dolar = "F073.TCO.PRE.Z.D"
    
    print(f"Conectando directamente a la API del Banco Central desde {fecha_inicio} hasta {fecha_fin}...")
    
    # 2. Petición directa al endpoint REST del Banco Central
    url = "https://si3.bcentral.cl/SieteRestWS/SieteRestWS.ashx"
    params = {
        "user": usuario,
        "pass": password,
        "firstdate": fecha_inicio,
        "lastdate": fecha_fin,
        "timeseries": serie_dolar,
        "function": "GetSeries"
    }
    
    response = requests.get(url, params=params)
    
    if response.status_code != 200:
        raise Exception(f"Error de red con la API: {response.status_code}")
        
    data = response.json()
    
    # Validar que la API responda con éxito
    if 'Series' not in data or 'Obs' not in data['Series']:
        raise Exception(f"Error en la API o credenciales incorrectas: {data.get('Description', 'Sin descripción')}")
        
    # 3. Procesar las observaciones del JSON crudo
    observaciones = data['Series']['Obs']
    precios = []
    
    for obs in observaciones:
        # Saltamos feriados o días sin registro
        if obs['value'] is not None and obs['value'] != "":
            try:
                precios.append(float(obs['value']))
            except ValueError:
                continue
                
    # La API entrega del más nuevo al más antiguo, invertimos el orden cronológico
    precios.reverse()
    
    if len(precios) < 2:
        raise Exception("No se encontraron suficientes datos históricos.")
        
    # 4. Pasar a un DataFrame para calcular la matemática financiera
    df = pd.DataFrame(precios, columns=['dolar'])
    df['Retorno_Log'] = np.log(df['dolar'] / df['dolar'].shift(1))
    df = df.dropna()
    
    # Anualizar parámetros (252 días hábiles bursátiles en Chile)
    DIAS_BURSATILES = 252
    mu_anual = df['Retorno_Log'].mean() * DIAS_BURSATILES
    sigma_anual = df['Retorno_Log'].std() * np.sqrt(DIAS_BURSATILES)
    ultimo_precio = float(df['dolar'].iloc[-1])
    
    # 5. Guardar el archivo JSON liviano que usará tu motor paralelo
    parametros = {
        "nombre_activo": "Dólar Observado (API Directa sin bcchapi)",
        "horizonte_temporal_dias": 365,
        "mu_deriva_anual": float(mu_anual),
        "sigma_volatilidad_anual": float(sigma_anual),
        "precio_inicial_S0": ultimo_precio
    }
    
    with open('parametros_base.json', 'w') as f:
        json.dump(parametros, f, indent=4)
        
    return parametros

# =====================================================================
# CONFIGURACIÓN DE TUS CREDENCIALES
# =====================================================================
USER_BC = "cperezfl@utem.cl"
PASS_BC = "Snarf123."

try:
    p = obtener_parametros_directo(USER_BC, PASS_BC)
    print("\n=== ¡AL FIN! AVANCE 1 GENERADO EXITOSAMENTE ===")
    print(f"Precio de Cierre (S0): ${p['precio_inicial_S0']:.2f} CLP")
    print(f"Deriva Anualizada (mu): {p['mu_deriva_anual']:.6f}")
    print(f"Volatilidad Anualizada (sigma): {p['sigma_volatilidad_anual']*100:.2f}%")
    print("El archivo 'parametros_base.json' se ha creado correctamente.")
except Exception as e:
    print(f"\n[ERROR]: {e}")