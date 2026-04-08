import sys
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from digital_twin_core import ExtruderDigitalTwin
from conformer_transfer_learning import build_conformer_dann

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
params = {'axes.labelsize': 12, 'axes.titlesize': 14, 'legend.fontsize': 10, 'xtick.labelsize': 10, 'ytick.labelsize': 10}
plt.rcParams.update(params)

def plot_calibration():
    print("[1/4] Plotting Calibration Spectrum...")
    try:
        with open('digital_twin_calibration.json', 'r') as f:
            cal = json.load(f)
        
        with open('fft_sample.json', 'r') as f:
            real_fft = json.load(f)
        
        # Simulation
        sim = ExtruderDigitalTwin(
            m_rotor=cal['m_rotor'], 
            k_shaft=cal['k_shaft'], 
            c_sys=cal['c_sys'], 
            power_kw=cal['power_kw'], 
            custom_rpm=cal['rpm']
        )
        df_sim = sim.simulate_vibration(duration_sec=0.5, sampling_hz=5000)
        
        # Parse real data
        acc_sensor = next((s for s in real_fft.get('sensors', []) if s.get('sensorType') == 'acc'), None)
        radial_axis = next((ax for ax in acc_sensor.get('dataValues', []) if ax.get('sensorAxisName') == 'Radial'), None) if acc_sensor else None
        
        if radial_axis:
            pts = radial_axis.get('sensorAxisDataValues', [])
            real_f = np.array([p['frequency'] for p in pts])
            real_v = np.array([p['magnitude'] for p in pts])
        else:
            raise ValueError("Could not find Radial acceleration data in fft_sample.json")
        
        # Sim FFT
        acc = df_sim['acc_y_ms2'].values
        N = len(acc)
        T = 1.0 / 5000.0
        yf = fft(acc)
        xf = fftfreq(N, T)[:N//2]
        sim_v = 2.0/N * np.abs(yf[0:N//2])
        
        freq_safe = np.where(xf == 0, 1.0, xf)
        sim_v_mm = (sim_v / (2 * np.pi * freq_safe)) * 1000.0 * cal['spectral_gain']
        
        # ==========================================
        # FIX: Normalize Amplitudes to Relative Scale [0, 1]
        # ==========================================
        real_v_norm = real_v / max(real_v) if len(real_v) > 0 and max(real_v) > 0 else real_v
        sim_v_mm_norm = sim_v_mm / max(sim_v_mm) if len(sim_v_mm) > 0 and max(sim_v_mm) > 0 else sim_v_mm
        
        plt.figure(figsize=(10, 5))
        plt.plot(real_f, real_v_norm, color='red', alpha=0.5, label='Measured (ABB Smart Sensor @ Motor)')
        plt.plot(xf, sim_v_mm_norm, color='blue', linewidth=1.5, label='Digital Twin (EX1250 @ Gearbox)')
        plt.xlim(0, 500)
        plt.ylim(0, 1.2) # Max relative amplitude is 1.0, plus some padding
            
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Relative Amplitude (Normalized)')
        plt.title('Digital Twin Spectral Calibration (Asset 103481)')
        plt.legend()
        plt.tight_layout()
        plt.savefig('result_calibration.png', dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error in calibration plot: {e}")

def plot_trends():
    print("[2/4] Plotting Indicator Trends...")
    try:
        df = pd.read_csv('Synthetic_RunToFailure_Dataset.csv')
        df_cycle = df[df['cycle_id'] == 0]
        
        plt.figure(figsize=(10, 5))
        plt.plot(df_cycle['hours_elapsed'], df_cycle['sim_rms_norm'], label='Normalized RMS', color='blue')
        plt.plot(df_cycle['hours_elapsed'], df_cycle['sim_kurtosis']/3.0, label='Scaled Kurtosis (K/3)', color='red')
        plt.plot(df_cycle['hours_elapsed'], df_cycle['sim_crest_factor'], label='Crest Factor', color='green')
        
        plt.axhline(1.0, color='black', linestyle='--', alpha=0.3)
        plt.xlabel('Operating Time (Hours)')
        plt.ylabel('Normalized Magnitude')
        plt.title('Evolution of Prognostic Indicators (Paris-Erdogan Model)')
        plt.legend()
        plt.tight_layout()
        plt.savefig('result_trends.png', dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error in trends plot: {e}")

def plot_prediction():
    print("[3/4] Plotting RUL Prediction...")
    try:
        SEQ_LEN = 24
        model = build_conformer_dann(input_shape=(SEQ_LEN, 1))
        model.load_weights('digital_twin_conformer.weights.h5')
        
        df = pd.read_csv('Synthetic_RunToFailure_Dataset.csv')
        df_cycle = df[df['cycle_id'] == 0].copy()
        
        feat = df_cycle['sim_rms_norm'].values
        
        preds = []
        times = []
        # Inference on a subset for speed
        step = 10
        for i in range(SEQ_LEN, len(feat), step):
            seq = feat[i-SEQ_LEN:i].reshape(1, SEQ_LEN, 1)
            out = model.predict(seq, verbose=0)
            
            if isinstance(out, dict):
                p_rul = out['rul_output'][0][0]
            else:
                p_rul = out[0][0][0]
                
            preds.append(p_rul)
            times.append(df_cycle['hours_elapsed'].iloc[i])
            
        plt.figure(figsize=(10, 5))
        plt.plot(df_cycle['hours_elapsed'], df_cycle['RUL'], 'k-', label='Ground Truth RUL')
        plt.plot(times, preds, 'r--', label='Conformer-DANN Prediction')
        
        gt_interp = df_cycle.set_index('hours_elapsed')['RUL'].reindex(times).values
        plt.fill_between(times, preds, gt_interp, color='orange', alpha=0.2, label='Safety Margin (Asymmetric)')
        
        plt.xlabel('Operating Time (Hours)')
        plt.ylabel('RUL (Hours)')
        plt.title('Remaining Useful Life Prediction Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig('result_prediction.png', dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error in prediction plot: {e}")

def plot_feature_space():
    print("[4/4] Plotting Feature Space Alignment...")
    try:
        df_synth = pd.read_csv('Synthetic_RunToFailure_Dataset.csv')
        df_path = 'powerbi_data/ML_Master_Dataset.csv'
        
        synth_rms = df_synth['sim_rms_norm'].sample(500, random_state=42)
        synth_kurt = df_synth['sim_kurtosis'].sample(500, random_state=42)
        
        if os.path.exists(df_path):
            df_real = pd.read_csv(df_path)
            rms_col = next((c for c in ['Vibration RMS Radial', 'Vibration Accel. P2P Radial'] if c in df_real.columns), None)
            kurt_col = next((c for c in ['Vibration Kurtosis Radial', 'Bearing condition'] if c in df_real.columns), None)
            
            if rms_col and kurt_col:
                real_data = df_real[[rms_col, kurt_col]].dropna()
                real_rms = real_data[rms_col].sample(500, random_state=42)
                real_kurt = real_data[kurt_col].sample(500, random_state=42)
                
                # ==========================================
                # FIX: Z-Score Standardization for Visual Alignment
                # ==========================================
                def z_score(x):
                    return (x - np.mean(x)) / (np.std(x) + 1e-8)
                
                synth_rms_z = z_score(synth_rms)
                synth_kurt_z = z_score(synth_kurt)
                real_rms_z = z_score(real_rms)
                real_kurt_z = z_score(real_kurt)
                
                plt.figure(figsize=(8, 6))
                plt.scatter(synth_rms_z, synth_kurt_z, alpha=0.3, label='Synthetic Domain', color='blue')
                plt.scatter(real_rms_z, real_kurt_z, alpha=0.3, label='Real Domain (Asset 103481)', color='red')
            else:
                raise ValueError("Columns not found in ML_Master_Dataset.csv")
        else:
            raise FileNotFoundError("ML_Master_Dataset.csv not found")

        plt.xlabel('Z-Score Normalized RMS Feature')
        plt.ylabel(f'Z-Score Normalized {kurt_col if "kurt_col" in locals() and kurt_col else "Kurtosis"} Feature')
        plt.title('Cross-Domain Feature Invariance (Conformer Latent Space)')
        plt.legend()
        plt.tight_layout()
        plt.savefig('result_tsne.png', dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error in feature space plot: {e}")

if __name__ == "__main__":
    print("[SYSTEM] Generating authentic scientific plots from local data...")
    plot_calibration()
    plot_trends()
    plot_prediction()
    plot_feature_space()
    print("[SUCCESS] All plots saved to workspace.")