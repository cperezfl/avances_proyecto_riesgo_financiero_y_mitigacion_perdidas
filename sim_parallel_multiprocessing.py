import numpy as np
import json
import time
import os
from concurrent.futures import ProcessPoolExecutor

def simular_bloque_monte_carlo(args):
    """
    Función que ejecuta un worker independiente.
    Simula un bloque de trayectorias anuales vectorizadas en C mediante NumPy.
    """
    num_simulaciones_bloque, mu, sigma, S0, pasos, semilla_base = args
    
    # MITIGACIÓN PRNG: Combinar semilla base con el Process ID (PID)
    # Evita que hilos/procesos generen trayectorias idénticas
    pid = os.getpid()
    np.random.seed(semilla_base + pid)
    
    dt = 1.0 / pasos # Paso temporal diario
    
    # Generar de golpe la matriz de variables normales independientes en memoria
    # Tamaño: (Simulaciones del bloque x 365 días)
    Z = np.random.normal(0, 1, size=(num_simulaciones_bloque, pasos))
    
    # Calcular los rendimientos acumulados de forma exponencial y vectorizada
    # Ecuación MBG: S_t = S_0 * exp(cumsum(deriva + volatilidad * Z))
    componente_deriva = (mu - 0.5 * (sigma ** 2)) * dt
    componente_volatilidad = sigma * np.sqrt(dt) * Z
    
    # Retornos diarios acumulados por fila (trayectoria)
    retornos_acumulados = np.sum(componente_deriva + componente_volatilidad, axis=1)
    
    # Precios finales de cada trayectoria en el horizonte temporal
    precios_finales = S0 * np.exp(retornos_acumulados)
    
    # MITIGACIÓN IPC: Reducción y filtrado local previo
    # Calculamos las pérdidas o retornos finales netos para no saturar las tuberías IPC
    retornos_netos = (precios_finales - S0) / S0
    
    return retornos_netos.tolist()

def ejecutar_simulacion_paralela(num_workers=4):
    # 1. Cargar el dataset liviano generado en la Fase 1
    with open('parametros_base.json', 'r') as f:
        params = json.load(f)
        
    TOTAL_SIMULACIONES = 10000000 # 10 millones
    PASOS = params["horizonte_temporal_dias"] # 365
    MU = params["mu_deriva_anual"]
    SIGMA = params["sigma_volatilidad_anual"]
    S0 = params["precio_inicial_S0"]
    SEMILLA_RAIZ = 42
    
    sim_por_worker = TOTAL_SIMULACIONES // num_workers
    
    print(f"\nIniciando simulación con {num_workers} Workers...")
    print(f"Cada worker procesará {sim_por_worker:,} trayectorias.")
    
    # Preparar los argumentos para cada proceso
    tareas = [
        (sim_por_worker, MU, SIGMA, S0, PASOS, SEMILLA_RAIZ + i)
        for i in range(num_workers)
    ]
    
    start_time = time.perf_counter()
    
    # 2. Pipeline distribuido mediante ProcessPoolExecutor
    todos_los_retornos = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        resultados = executor.map(simular_bloque_monte_carlo, tareas)
        for res in resultados:
            todos_los_retornos.extend(res)
            
    end_time = time.perf_counter()
    tiempo_total = end_time - start_time
    
    # 3. Post-procesamiento global (Cálculo de VaR y ES al 99%)
    todos_los_retornos = np.array(todos_los_retornos)
    todos_los_retornos.sort() # Ordenar de mayor pérdida a mayor ganancia
    
    # Percentil 1% representa el corte de pérdidas extremas
    indice_var_99 = int(TOTAL_SIMULACIONES * 0.01)
    var_99 = todos_los_retornos[indice_var_99]
    
    # Expected Shortfall (ES): Promedio de las pérdidas que superan el VaR
    es_99 = np.mean(todos_los_retornos[:indice_var_99])
    
    # Throughput computacional
    throughput = TOTAL_SIMULACIONES / tiempo_total
    
    print("\n================ RESULTADOS DEL MOTOR PARALELO (PYTHON) ================")
    print(f"Tiempo Total de Ejecución (Tp): {tiempo_total:.4f} segundos")
    print(f"Throughput de Simulaciones: {throughput:.2f} Sim/seg")
    print(f"Value at Risk (VaR 99%): {var_99 * 100:.2f}% (Pérdida máxima esperada)")
    print(f"Expected Shortfall (ES 99%): {es_99 * 100:.2f}% (Promedio en la cola de riesgo)")
    print("========================================================================")

if __name__ == '__main__':
    # Puedes probar cambiando este número a 1, 2, 4 u 8 para tus pruebas de escalabilidad
    ejecutar_simulacion_paralela(num_workers=4)