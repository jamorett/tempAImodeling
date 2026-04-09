import numpy as np
import pandas as pd
from twin_core_v2 import ExtruderDigitalTwin
import json
import os
import warnings

warnings.filterwarnings("ignore")


# -------------------------------------------------------
# HEALTHY REFERENCES
# IMPORTANT:
# Prefer deriving these from the real dataset healthy baseline / low quantiles.
# These values below can be used as initial placeholders based on your example.
# -------------------------------------------------------
RMS_REF_RADIAL_MM_S = 0.726      # from real "Vibración (radial)"
ACC_REF_RADIAL_G = 0.4675        # from real "Acceleration RMS (Radial)"
P2P_REF_RADIAL_G = 2.8574        # from real "Peak to Peak (Radial)"
RPM_REF = 1530.0                 # from real "Velocidad"
POWER_REF_KW = 253.63            # from real "Potencia de salida"

# -------------------------------------------------------
# DAMAGE LAW PARAMETERS
# Re-tune after regenerating data and checking failure horizons.
# -------------------------------------------------------
M_EXP = 3.0
LAMBDA_BASE = 6e-5
DT_HOURS = 6.0

# Optional severity exponents for operating condition
A_POWER = 1.0
B_RPM = 0.25


def build_twin(params, rpm, power_kw):
    """
    Create a twin at a specific operating point.
    This allows synthetic data to span realistic operating conditions.
    """
    twin = ExtruderDigitalTwin(
        m_rotor=params["m_rotor"],
        Id_rotor=params["Id_rotor"],
        Jp_rotor=params["Jp_rotor"],
        bearing_span=1.2,
        power_kw=power_kw,
        custom_rpm=rpm,
        include_gravity=params.get("include_gravity", True),
        use_rolling_elements=params.get("use_rolling_elements", False),
        sensor_noise_std=0.0,
    )

    for k in twin.bearings:
        twin.bearings[k]["Kh"] *= params["Kh_scale"]
        twin.bearings[k]["Cx"] *= params.get("c_scale", 1.0)
        twin.bearings[k]["Cy"] *= params.get("c_scale", 1.0)

    twin.ecc = params["ecc"]
    return twin


def extract_de_radial_features(twin, df):
    """
    Extract DE-local radial features consistent with the real dataset:
      - radial velocity RMS [mm/s]
      - radial acceleration RMS [g RMS]
      - radial acceleration peak-to-peak [g]

    Assumption:
      local y-direction at DE corresponds to radial sensor axis.
    """
    xb = twin.bearings["DE"]["x"]

    t = df["t"].values
    vx = df["vx"].values
    vy = df["vy"].values
    wx = df["wx"].values
    wy = df["wy"].values

    # Local DE rigid-body velocity
    v_x_de = vx - wy * xb
    v_y_de = vy + wx * xb

    # Radial axis assumption -> local y
    v_rad = v_y_de
    rms_radial_mm_s = np.sqrt(np.mean(v_rad**2)) * 1000.0

    # Local DE radial acceleration from EOM
    states = df[["x", "y", "thx", "thy", "vx", "vy", "wx", "wy"]].values
    a_rad = []

    for ti, s in zip(t, states):
        ds = twin.eom(ti, s)
        ax, ay, athx, athy = ds[4], ds[5], ds[6], ds[7]

        a_x_de = ax - athy * xb
        a_y_de = ay + athx * xb

        a_rad.append(a_y_de)

    a_rad = np.asarray(a_rad)

    # Convert m/s² -> g
    a_rad_g = a_rad / 9.81

    acc_rms_radial_g = np.sqrt(np.mean(a_rad_g**2))
    p2p_radial_g = np.max(a_rad_g) - np.min(a_rad_g)

    return {
        "sim_rms_radial_mm_s": float(rms_radial_mm_s),
        "sim_acc_rms_radial_g": float(acc_rms_radial_g),
        "sim_p2p_radial_g": float(p2p_radial_g),
    }


def generate_lifecycle(params, cycle_id, max_hours=12000):
    """
    Synthetic run-to-failure using the updated 4-DOF digital twin.

    Degradation acts on bearing properties.
    Features are extracted from a DE-local radial channel to match the real dataset.
    """

    records = []
    t_hour = 0.0
    D_DE = 0.0
    D_NDE = 0.0

    # stochastic resistance factor per lifecycle
    lambda_cycle = LAMBDA_BASE * np.random.uniform(0.7, 1.3)

    # cycle-level operating envelope variation
    rpm_cycle_scale = np.random.uniform(0.97, 1.03)
    power_cycle_scale = np.random.uniform(0.75, 1.10)

    while max(D_DE, D_NDE) < 0.8 and t_hour < max_hours:
        # step-level operating variation (small)
        rpm_step = params["rpm"] * rpm_cycle_scale * np.random.uniform(0.995, 1.005)
        power_step = params["power_kw"] * power_cycle_scale * np.random.uniform(0.97, 1.03)

        twin = build_twin(params, rpm=rpm_step, power_kw=power_step)

        # apply evolving damage
        twin.bearings["DE"]["damage"] = min(D_DE, 0.95)
        twin.bearings["NDE"]["damage"] = min(D_NDE, 0.95)

        # IMPORTANT: damage changes equilibrium
        twin._q0 = None

        try:
            df = twin.simulate(T=2.0, fs=5000, settling_time=0.2)

            feats = extract_de_radial_features(twin, df)

            rms_rad = feats["sim_rms_radial_mm_s"]
            acc_rms_rad = feats["sim_acc_rms_radial_g"]
            p2p_rad = feats["sim_p2p_radial_g"]

            noise = np.random.lognormal(mean=0.0, sigma=0.25)

            # Operating-severity-aware damage law
            severity_signal = (rms_rad / RMS_REF_RADIAL_MM_S) ** M_EXP
            severity_power = (power_step / max(POWER_REF_KW, 1e-6)) ** A_POWER
            severity_rpm = (rpm_step / max(RPM_REF, 1e-6)) ** B_RPM

            dD = lambda_cycle * noise * severity_signal * severity_power * severity_rpm * DT_HOURS

            # gearbox side degrades faster
            D_DE = min(D_DE + 1.3 * dD, 0.95)
            D_NDE = min(D_NDE + 0.7 * dD, 0.95)

            records.append({
                "cycle_id": cycle_id,
                "hours_elapsed": t_hour,
                "rpm": rpm_step,
                "power_kw": power_step,

                "sim_rms_radial_mm_s": rms_rad,
                "sim_acc_rms_radial_g": acc_rms_rad,
                "sim_p2p_radial_g": p2p_rad,

                "rms_radial_norm": rms_rad / RMS_REF_RADIAL_MM_S,
                "acc_rms_radial_norm": acc_rms_rad / ACC_REF_RADIAL_G,
                "p2p_radial_norm": p2p_rad / P2P_REF_RADIAL_G,
                "rpm_norm": rpm_step / RPM_REF,
                "power_norm": power_step / POWER_REF_KW,

                "damage_DE": D_DE,
                "damage_NDE": D_NDE,
            })

        except Exception as e:
            print(f"[cycle {cycle_id}] simulation failed at {t_hour:.1f} h: {e}")
            break

        t_hour += DT_HOURS

    if not records:
        return pd.DataFrame()

    t_fail = records[-1]["hours_elapsed"]
    for r in records:
        r["RUL"] = t_fail - r["hours_elapsed"]

    df_out = pd.DataFrame(records)

    return df_out[
        [
            "cycle_id",
            "hours_elapsed",
            "RUL",
            "rpm",
            "power_kw",
            "sim_rms_radial_mm_s",
            "sim_acc_rms_radial_g",
            "sim_p2p_radial_g",
            "rms_radial_norm",
            "acc_rms_radial_norm",
            "p2p_radial_norm",
            "rpm_norm",
            "power_norm",
            "damage_DE",
            "damage_NDE",
        ]
    ]


def main():
    print("🧨 4-DOF DIGITAL TWIN — SYNTHETIC RTF GENERATOR")

    if not os.path.exists("digital_twin_calibration.json"):
        raise RuntimeError("Calibration file not found")

    with open("digital_twin_calibration.json", "r") as f:
        params = json.load(f)

    all_cycles = []
    N_CYCLES = 40

    for i in range(N_CYCLES):
        print(f"→ Generating cycle {i+1}/{N_CYCLES}")
        df = generate_lifecycle(params, cycle_id=i)

        if not df.empty:
            print(f"   ✓ Failure at {df['hours_elapsed'].max():.0f} h")
            all_cycles.append(df)

    if not all_cycles:
        raise RuntimeError("No synthetic lifecycles were generated.")

    master = pd.concat(all_cycles, ignore_index=True)
    master.to_csv("Synthetic_RunToFailure_Dataset.csv", index=False)

    print("✅ Synthetic dataset generated")
    print(f"   Records: {len(master)}")
    print(f"   Cycles:  {master['cycle_id'].nunique()}")


if __name__ == "__main__":
    main()