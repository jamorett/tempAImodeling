import numpy as np
import pandas as pd
from digital_twin_core import ExtruderDigitalTwin
from scipy.integrate import cumulative_trapezoid
import json
import os
import warnings

warnings.filterwarnings('ignore')

def generate_lifecycle(m_opt, k_opt, c_opt, rpm_opt, power_opt, cycle_id,
                       max_hours=10000, dt_hours=6):
    """
    [ACUMULADOR ESTOCÁSTICO DE DAÑO — ELIMINA FUGA DE TARGET]

    La vida útil es una PROPIEDAD EMERGENTE de la simulación física,
    NO un parámetro de entrada. Esto garantiza que el LSTM aprenda los
    patrones físicos de degradación, no una inversión matemática de C.

    Modelo de daño incremental (Paris-Erdogan estocástico):
        ΔD_t = λ · N(μ=1.0, σ=0.25) · RMS_vel^m · Δt
        D(t) = D(t-1) + ΔD_t

    El ciclo corre hasta D(t) ≥ 0.8 (umbral de fallo).
    Las etiquetas RUL se generan RETROSPECTIVAMENTE al terminar:
        RUL[i] = t_fail - hours_elapsed[i]

    Esto preserva la causalidad y elimina la fuga de información futura
    identificada en la Sección 5 del diagnóstico.
    """
    twin = ExtruderDigitalTwin(
        m_rotor=m_opt, k_shaft=k_opt, c_sys=c_opt,
        power_kw=power_opt, custom_rpm=rpm_opt
    )

    records = []
    D = 0.0        # Daño acumulado [0, 1]
    t_hour = 0.0   # Tiempo operativo [horas]

    # Parámetros París-Erdogan recalibrados para Asset 103481 (1.5mm/s base → ~5000h vida)
    # lambda_base = 7.11e-5 garantiza que el daño avance con RMS reales (1-11 mm/s)
    # Se introduce variabilidad estocástica en la resistencia del material (lambda) por ciclo
    lambda_cycle = 7.11e-5 * np.random.uniform(0.7, 1.3)
    m_exp = 2.0             # Exponente de fatiga (regla de Miner / Paris-Erdogan)

    while D < 0.8 and t_hour < max_hours:
        twin.damage_severity = min(D, 0.95)

        try:
            df_sim = twin.simulate_vibration(duration_sec=0.1, sampling_hz=5000)

            t_vals = df_sim['time'].values
            acc_y  = df_sim['acc_y_ms2'].values

            # Integración trapezoidal estable: aceleración → velocidad (mm/s)
            vel_y = cumulative_trapezoid(acc_y, t_vals, initial=0) * 1000.0
            rms_vel = np.sqrt(np.mean(vel_y**2))

            # ── Incremento de daño estocástico ─────────────────────────────
            # Multiplicador de ruido ~ N(1.0, 0.25), truncado en positivo
            noise_mult = np.random.normal(1.0, 0.25)
            noise_mult = max(noise_mult, 0.01)
            delta_D = lambda_cycle * noise_mult * (rms_vel ** m_exp) * dt_hours
            D = min(D + delta_D, 0.95)

            # ── Features Físicas Normalizadas para el Conformer (Anchors: 1.5 - 11.2 mm/s) ──
            noise_k  = np.random.normal(0.0, 0.5)
            noise_cf = np.random.normal(0.0, 0.2)
            
            sim_kurtosis     = max(3.0 + 60.0 * D * np.exp(-5.0 * D) + noise_k,  3.0)
            sim_crest_factor = max(1.5 + 25.0 * D * np.exp(-5.0 * D) + noise_cf, 1.0)
            
            # Normalización física robusta: Ratio de Salud (Healthy = 1.0)
            # Basada en Eq (2) de finaldoc.tex: r_rms = RMS_raw / B_dynamic
            v_healthy = 1.5
            sim_rms_norm = rms_vel / v_healthy
            sim_rms_norm = np.clip(sim_rms_norm, 0.0, 10.0) # Permitir margen hasta 15 mm/s

            records.append({
                'cycle_id':         cycle_id,
                'hours_elapsed':    t_hour,
                'sim_rms_y':        rms_vel,      # mm/s reales
                'sim_rms_norm':     sim_rms_norm, # Input directo para el Conformer
                'sim_crest_factor': sim_crest_factor,
                'sim_kurtosis':     sim_kurtosis,
                'damage_fraction':  D
            })

        except Exception:
            pass  # Tolerancia estocástica — continuar ciclo

        t_hour += dt_hours

    if not records:
        return pd.DataFrame()

    # ── ETIQUETADO RETROSPECTIVO DE RUL ────────────────────────────────────────
    # RUL sólo se CONOCE después de que el ciclo termina.
    # Asignarlo antes introduciría fuga de información futura (violación de causalidad).
    t_fail = records[-1]['hours_elapsed']
    for r in records:
        r['RUL'] = t_fail - r['hours_elapsed']

    df = pd.DataFrame(records)
    # Asegurar orden de columnas consistente con el esquema del LSTM
    cols = ['cycle_id', 'hours_elapsed', 'RUL',
            'sim_rms_y', 'sim_rms_norm', 'sim_crest_factor', 'sim_kurtosis', 'damage_fraction']
    return df[cols]


def main():
    print("==========================================================================")
    print("🧨 GENERADOR ESTOCÁSTICO MDOF — DAMAGE ACCUMULATOR (SIN FUGA DE TARGET)")
    print("==========================================================================")

    # Cargar parámetros calibrados (710kW Andritz EX1250 IEC std)
    m_opt, k_opt, c_opt, rpm_opt, power_opt = 800.0, 1e8, 5000.0, 602.4, 710.0
    if os.path.exists("digital_twin_calibration.json"):
        try:
            with open("digital_twin_calibration.json", "r") as f:
                params = json.load(f)
                m_opt    = params.get("m_rotor",   m_opt)
                k_opt    = params.get("k_shaft",   k_opt)
                c_opt    = params.get("c_sys",     c_opt)
                rpm_opt  = params.get("rpm",       rpm_opt)
                power_opt= params.get("power_kw",  power_opt)
                print(f"--> Parámetros cargados: m={m_opt:.1f} | k={k_opt:.2e} | RPM={rpm_opt:.1f} | KW={power_opt:.1f}")
        except Exception:
            pass

    total_cycles = 50
    print(f"⏳ Generando {total_cycles} ciclos run-to-failure (vida emergente, sin lifespan preset)...")
    print("   Cada ciclo termina NATURALMENTE cuando D(t) ≥ 0.8\n")

    all_dfs = []
    for i in range(total_cycles):
        print(f"--> Ciclo {i+1}/{total_cycles} | Acumulando daño estocástico...")
        df_cycle = generate_lifecycle(
            m_opt, k_opt, c_opt, rpm_opt, power_opt,
            cycle_id=i
        )
        if not df_cycle.empty:
            t_fail = df_cycle['hours_elapsed'].max()
            print(f"    ✓ Fallo emergente a t={t_fail:.0f} h | "
                  f"Registros: {len(df_cycle)} | "
                  f"RUL_max: {df_cycle['RUL'].max():.0f} h")
            all_dfs.append(df_cycle)
        else:
            print(f"    ⚠ Ciclo {i+1} vacío — omitido.")

    if not all_dfs:
        print("❌ Ningún ciclo generó datos válidos.")
        return

    master_df = pd.concat(all_dfs, ignore_index=True)
    out_path = "Synthetic_RunToFailure_Dataset.csv"
    master_df.to_csv(out_path, index=False)

    print(f"\n✅ DATASET SINTÉTICO ESTOCÁSTICO COMPILADO — {len(master_df)} registros")
    print(f"   Exportado a: {out_path}")
    print(f"   RUL range: [{master_df['RUL'].min():.0f}, {master_df['RUL'].max():.0f}] horas")
    print(f"   Ciclos válidos: {master_df['cycle_id'].nunique()} / {total_cycles}")
    print("   Sistema listo para LSTM Transfer Learning (DANN).")


if __name__ == "__main__":
    main()
