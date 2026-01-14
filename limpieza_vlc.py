import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import glob
import os

# --- 1. CARGA DE DATOS ---
archivos = glob.glob('./data/pico_captura*.csv')
resultados = []

cols = 3
rows = math.ceil(len(archivos) / cols)
fig_hist, axes_hist = plt.subplots(rows, cols, figsize=(15, 5*rows))
axes_hist = axes_hist.flatten()

for i, ruta in enumerate(archivos):
    nombre_archivo = os.path.basename(ruta)
    nombre_sin_ext = nombre_archivo.replace('.csv', '')
    valor_porcentaje = int(nombre_sin_ext.split('_')[-1])
    ancho_pulso = valor_porcentaje / 100.0

    # --- 2. LIMPIEZA DE DATOS ---
    try: 
        df = pd.read_csv(ruta)
        df['volt_clean'] = savgol_filter(df['volt'], window_length=19, polyorder=4)

        # --- 3. ALGORITMO DE ANCHO DE PULSO ---
        v_min = df['volt_clean'].min()
        v_max = df['volt_clean'].max()
        umbral = v_min + ancho_pulso  * (v_max - v_min)

        senal_digital = (df['volt_clean'] > umbral).astype(int)
        res = np.diff(senal_digital)
        idx_up = np.where(res == 1)[0]
        idx_down = np.where(res == -1)[0]

        if len(idx_down) > 0 and len(idx_up) > 0 and idx_down[0] < idx_up[0]:
            idx_down = idx_down[1:]
        m = min(len(idx_up), len(idx_down))
        anchos_muestras = idx_down[:m] - idx_up[:m]

        filtro = anchos_muestras > 10
        anchos_filtrados = anchos_muestras[filtro] 

        dt = df['t_s'][1] - df['t_s'][0]
        anchos_segundos = anchos_filtrados * dt
        
        # --- GRAFICADO INDIVIDUAL (Se mantiene igual) ---
        residuo = df['volt'] - df['volt_clean'] # Calculamos el ruido eliminado
        
        plt.figure(figsize=(10, 9)) # Hacemos la imagen más alta para que quepan 3
        
        # Panel 1: Original
        plt.subplot(3, 1, 1)
        plt.plot(df['t_s'], df['volt'], color='orange', label='Sucia (Original)', alpha=0.7)
        plt.title(f'Archivo: {nombre_archivo} ({valor_porcentaje}%)')
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.5)
        
        # Panel 2: Limpia
        plt.subplot(3, 1, 2)
        plt.plot(df['t_s'], df['volt_clean'], color='red', linewidth=1.5, label='Limpia (Savitzky)')
        plt.title('Señal Filtrada')
        plt.legend(loc='upper right')
        plt.grid(True)
        
        # Panel 3: Residuo (Ruido Eliminado) - ¡ESTO ES LO NUEVO!
        plt.subplot(3, 1, 3)
        plt.plot(df['t_s'], residuo, color='gray', linewidth=0.5, label='Residuo (Original - Limpia)')
        plt.title('Análisis de Residuales (¿Qué quitamos?)')
        plt.xlabel('Tiempo (s)')
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(f'reporte_limpieza_{valor_porcentaje}.png')
        plt.close()
        
        # --- RECOPILACIÓN DE DATOS ---
        ax = axes_hist[i]
        if len(anchos_segundos) > 0:
            jitter = np.std(anchos_segundos)
            promedio = np.mean(anchos_segundos)
            
            # GUARDAMOS EN LA LISTA
            resultados.append({
                'Archivo': nombre_archivo,
                'Umbral_%': valor_porcentaje,
                'Pulsos_Detectados': len(anchos_segundos),
                'Promedio_Seg': promedio,
                'Jitter_Seg': jitter,
            })
            
            ax.hist(anchos_segundos, bins=20, color='skyblue', edgecolor='black')
            ax.set_title(f"{valor_porcentaje}% - Avg: {promedio*1e6:.0f} µs")
        else:
            ax.text(0.5, 0.5, "Sin Pulsos", ha='center', color='red')
            ax.set_title(f"{valor_porcentaje}% (Vacío)")

    except Exception as e:
        print(f"Error fatal en {nombre_archivo}: {e}")

for j in range(i+1, len(axes_hist)):
    fig_hist.delaxes(axes_hist[j])

fig_hist.tight_layout()
fig_hist.savefig('analisis_histogramas_completo.png', dpi=300)

if resultados:
    df_final = pd.DataFrame(resultados).sort_values('Umbral_%')
    nombre_excel = 'REPORTE_FINAL_VLC.csv'
    df_final.to_csv(nombre_excel, index=False)

    print("\n--- RESUMEN RÁPIDO (en Segundos) ---")
    print(df_final[['Umbral_%', 'Pulsos_Detectados', 'Promedio_Seg', 'Jitter_Seg']].to_string(index=False))
else:
    print("No se generaron resultados.")

plt.show()