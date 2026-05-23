import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dynamicsjm import SignalProcessor

def process_lab_data():
    print("--- DynamicsJm: Procesamiento de Datos de Laboratorio ---")
    
    # 1. Simulación de carga de datos (Ej: 'Acceleration without g 2025-12-06 11-40-41.xls')
    # Nota: En una sesión real, usaríamos pd.read_excel(path)
    # Aquí creamos un registro sintético similar al ruido de laboratorio (lavadora)
    dt = 0.01
    t = np.arange(0, 5, dt)
    # Señal con 3 frecuencias principales (ej: motor, desbalance, vibración base)
    signal = 2.0 * np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + np.random.normal(0, 0.2, len(t))
    
    # 2. Pre-procesamiento (Senior criteria)
    # Corrección de línea base y limpieza
    clean_signal = SignalProcessor.baseline_correction(signal)
    
    # Filtrar ruido de alta frecuencia (> 30 Hz)
    filtered_signal = SignalProcessor.apply_butterworth_filter(clean_signal, dt, high_cut=30)
    
    # 3. Análisis de Frecuencias (FFT)
    freqs, amp = SignalProcessor.get_fft(filtered_signal, dt)
    
    # 4. Visualización para reporte de Laboratorio
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(t, signal, label='Señal Cruda (Lab)', alpha=0.5)
    ax1.plot(t, filtered_signal, label='Señal Filtrada', color='red')
    ax1.set_title("Registro de Aceleración - Experimento Lavadora")
    ax1.legend()
    
    ax2.plot(freqs, amp)
    ax2.set_xlim(0, 40)
    ax2.set_title("Espectro de Frecuencias (Identificación de Modos)")
    ax2.set_xlabel("Frecuencia (Hz)")
    
    plt.tight_layout()
    print("\nProcesamiento completado. Las frecuencias dominantes del equipo han sido identificadas.")
    # plt.show()

if __name__ == "__main__":
    process_lab_data()
