import sys
import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.fft import fft, fftfreq
from scipy.interpolate import interp1d
from digital_twin_core import ExtruderDigitalTwin
from api_service import ApiService

warnings.filterwarnings('ignore')

# Global counter for the heartbeat
EVAL_COUNTER = 0

def get_target_fft_spectrum(asset_id='103481'):
    """
    Extracción Espectral Cruda: Obtiene la última huella de frecuencias de vibración 
    de la API en su estado de operación óptimo para calibrar las resonancias ODE.
    """
    print("-> Descargando Espectro FFT Real desde ABB Cloud...")
    api = ApiService()
    api.authenticate()
    try:
        fft_data = api.get_last_fft(asset_id)
        
        acc_sensor = next((s for s in fft_data.get('sensors', []) if s.get('sensorType') == 'acc'), None)
        if not acc_sensor: return None, None
            
        radial_axis = next((ax for ax in acc_sensor.get('dataValues', []) if ax.get('sensorAxisName') == 'Radial'), None)
        if not radial_axis: return None, None
            
        pts = radial_axis.get('sensorAxisDataValues', [])
        freqs = np.array([p['frequency'] for p in pts])
        mags = np.array([p['magnitude'] for p in pts])
        
        # Filtrado: empezamos desde 1Hz para no perder armónicas de baja freq
        mask = (freqs >= 1.0) & (freqs <= 839.0)
        return freqs[mask], mags[mask]
        
    except Exception as e:
        print(f"Error extrayendo FFT viva: {e}")
        return None, None

TARGET_FREQS, TARGET_MAGS = get_target_fft_spectrum()

# ==========================================
# 1. SAFETY CHECK FOR 0 RPM (MACHINE OFF)
# ==========================================
if TARGET_MAGS is not None and np.max(TARGET_MAGS) < 0.1:
    print("❌ WARNING: The asset appears to be OFF (0 RPM). Maximum vibration is near zero.")
    print("Please pull historical data from a known running state instead.")
    sys.exit()

def get_simulated_fft(df_sim, sampling_hz=5000):
    """
    Transforma la aceleración simulada a espectro de VELOCIDAD (mm/s) en dominio de frecuencia.
    """
    acc = df_sim['acc_x_ms2'].values
    N = len(acc)
    
    yf = fft(acc)
    xf = fftfreq(N, 1.0/sampling_hz)[:N//2]
    
    acc_mags = (2.0/N) * np.abs(yf[:N//2])
    
    f_min = 1.0
    mask = xf >= f_min
    xf_filtered = xf[mask]
    acc_mags_filtered = acc_mags[mask]
    
    omega_filtered = 2.0 * np.pi * xf_filtered
    vel_mags_m_s = acc_mags_filtered / omega_filtered
    
    vel_mags_mm_s = vel_mags_m_s * 1000.0
    
    return xf_filtered, vel_mags_mm_s

# ==========================================
# 2. KINEMATIC TARGETING (Motor & Gearbox)
# ==========================================
NOMINAL_RPM_BAND = (1450.0, 1650.0) 
GEAR_RATIO = 5.33

if TARGET_FREQS is not None:
    # A. Buscar el pico del Motor con la tolerancia del "Slip" (Deslizamiento)
    band_mask = (TARGET_FREQS >= NOMINAL_RPM_BAND[0]/60.0) & (TARGET_FREQS <= NOMINAL_RPM_BAND[1]/60.0)
    if np.any(band_mask):
        local_freqs = TARGET_FREQS[band_mask]
        local_mags = TARGET_MAGS[band_mask]
        MOTOR_PEAK_F = local_freqs[np.argmax(local_mags)]
    else:
        MOTOR_PEAK_F = 1582.0 / 60.0
        
    # B. Deducir la Frecuencia del Gearbox usando la relación física constante
    GEARBOX_PEAK_F = MOTOR_PEAK_F / GEAR_RATIO
        
    print(f"🎯 Frecuencia Motor 1X Anclada: {MOTOR_PEAK_F:.2f} Hz")
    print(f"🎯 Frecuencia Gearbox 1X Calculada: {GEARBOX_PEAK_F:.2f} Hz")

def objective_function(x):
    """
    FUNCION DE COSTO ESPECTRAL (DUAL-PEAK LOSS):
    Fuerza al optimizador a priorizar las frecuencias mecánicas sobre el ruido.
    """
    global EVAL_COUNTER
    EVAL_COUNTER += 1
    
    if EVAL_COUNTER % 50 == 0:
        print(f"   -> [Optimizer] Running simulation #{EVAL_COUNTER}...")

    m_rotor, k_shaft, c_sys, spectral_gain = x
    
    try:
        # Implementando la potencia industrial acordada (450 kW)
        sim = ExtruderDigitalTwin(m_rotor=m_rotor, k_shaft=k_shaft, c_sys=c_sys, power_kw=450.0, custom_rpm=MOTOR_PEAK_F*60)
        
        # Simular 1.5s (el Digital Twin interno ahora corta automáticamente los primeros 0.1s)
        df_sim = sim.simulate_vibration(duration_sec=1.5, sampling_hz=5000)
        
        sim_f, sim_m_mm_s = get_simulated_fft(df_sim, sampling_hz=5000)
        
        interpolator = interp1d(sim_f, sim_m_mm_s, kind='linear', bounds_error=False, fill_value=0.0)
        sim_mags_aligned = interpolator(TARGET_FREQS) * spectral_gain
        
        # ==========================================
        # 3. DUAL-PEAK WEIGHTED LOSS FUNCTION
        # ==========================================
        # Se priorizan fuertemente las bandas del Motor (+-1Hz) y el Gearbox (+-0.5Hz)
        motor_mask = np.abs(TARGET_FREQS - MOTOR_PEAK_F) <= 1.0
        gb_mask = np.abs(TARGET_FREQS - GEARBOX_PEAK_F) <= 0.5
        
        weights = np.ones_like(TARGET_FREQS) * 0.1  # Penalización leve para el ruido de fondo
        weights[motor_mask] = 2.0                   # Prioridad alta al Motor
        weights[gb_mask] = 5.0                      # Prioridad máxima al Gearbox (Zona de Carga)
        
        error_array = (sim_mags_aligned - TARGET_MAGS)**2
        weighted_mse = np.average(error_array, weights=weights)
        
        return weighted_mse
        
    except Exception as e:
        return 1e9

def main():
    if TARGET_FREQS is None:
        print("❌ Falla crítica: No se pudo anclar al espectro FFT real.")
        return
        
    # ==========================================
    # 4. INDUSTRIAL SCALING (450kW - 710kW Range)
    # ==========================================
    bounds = [
        (1800.0, 3500.0),    # m_rotor: Escala industrial pesada
        (5.0e7, 5.0e8),      # k_shaft: Rigidez estructural mayor
        (10000.0, 40000.0),  # c_sys: Amortiguamiento crítico industrial
        (0.01, 1.0)          # spectral_gain
    ]
    
    print("⏳ Ejecutando Calibración Final de Alta Fidelidad (Dual-Peak Kinematics)...")
    
    result = differential_evolution(
        objective_function, 
        bounds, 
        strategy='best1bin',
        maxiter=20,      
        popsize=15,      
        tol=0.005,
        mutation=(0.5, 1.2), 
        recombination=0.8,
        disp=True
    )
    
    print("\n✅ CALIBRACIÓN ESPECTRAL COMPLETA")
    m_opt, k_opt, c_opt, g_opt = result.x
    rpm_opt = MOTOR_PEAK_F * 60
    print(f"- Masa: {m_opt:.1f} kg | Rigidez: {k_opt:.1e} N/m | Damping: {c_opt:.1f} Ns/m")
    print(f"- Ganancia: {g_opt:.4f} | RPM: {rpm_opt:.1f}")
    
    calibrated_params = {
        "m_rotor": m_opt, 
        "k_shaft": k_opt, 
        "c_sys": c_opt, 
        "spectral_gain": g_opt,
        "rpm": rpm_opt,
        "power_kw": 450.0
    }
    with open("digital_twin_calibration.json", "w") as f:
        json.dump(calibrated_params, f, indent=4)
        
    print("\nLeyes de Newton cerradas espectralmente -> 'digital_twin_calibration.json'")

if __name__ == "__main__":
    main()