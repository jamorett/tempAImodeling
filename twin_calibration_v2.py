import sys
import json
import warnings
import numpy as np
from scipy.optimize import differential_evolution
from scipy.fft import fft, fftfreq
from scipy.interpolate import interp1d

from twin_core_v2 import ExtruderDigitalTwin
from api_service import ApiService

warnings.filterwarnings("ignore")

EVAL_COUNTER = 0


# ----------------------------------------------------
# 1. LOAD REAL FFT TARGET
# ----------------------------------------------------
def get_target_fft_spectrum(asset_id="103481"):
    api = ApiService()
    api.authenticate()

    try:
        fft_data = api.get_last_fft(asset_id)
        acc_sensor = next(s for s in fft_data["sensors"] if s["sensorType"] == "acc")
        radial = next(ax for ax in acc_sensor["dataValues"] if ax["sensorAxisName"] == "Radial")

        freqs = np.array([p["frequency"] for p in radial["sensorAxisDataValues"]], dtype=float)
        mags = np.array([p["magnitude"] for p in radial["sensorAxisDataValues"]], dtype=float)

        mask = (freqs >= 1.0) & (freqs <= 800.0)
        return freqs[mask], mags[mask]

    except Exception as e:
        print(f"FFT read failed: {e}")
        return None, None


TARGET_FREQS, TARGET_MAGS = get_target_fft_spectrum()
if TARGET_FREQS is None:
    sys.exit("No valid FFT")


# ----------------------------------------------------
# 2. MOTOR SPEED ANCHOR
# ----------------------------------------------------
RPM_BAND = (1450, 1650)
band = (TARGET_FREQS >= RPM_BAND[0] / 60.0) & (TARGET_FREQS <= RPM_BAND[1] / 60.0)

if not np.any(band):
    sys.exit("No spectral content in expected RPM band.")

MOTOR_1X = TARGET_FREQS[band][np.argmax(TARGET_MAGS[band])]
OMEGA_1X = MOTOR_1X * 2.0 * np.pi

print(f"Motor 1X locked at {MOTOR_1X:.2f} Hz")


# ----------------------------------------------------
# 3. SIMULATED VELOCITY FFT
# ----------------------------------------------------
def simulated_velocity_fft(df, fs):
    acc = df["ax"].values.astype(float)
    acc = acc - np.mean(acc)

    N = len(acc)
    window = np.hanning(N)

    yf = fft(acc * window)
    xf = fftfreq(N, 1.0 / fs)[:N // 2]

    # amplitude correction for Hann window
    scale = 2.0 / np.sum(window)
    acc_mag = scale * np.abs(yf[:N // 2])

    omega = 2.0 * np.pi * xf
    omega_eff = np.maximum(omega, 2.0 * np.pi * 1.0)  # avoid division blow-up below 1 Hz

    vel_mag = acc_mag / omega_eff   # m/s
    return xf, vel_mag * 1000.0     # mm/s


# ----------------------------------------------------
# 4. OBJECTIVE FUNCTION
# ----------------------------------------------------
def objective(x):
    global EVAL_COUNTER
    EVAL_COUNTER += 1

    m, Id, Kh_scale, c_scale, ecc, gain = x

    try:
        # keep Jp tied to Id unless you truly need both
        Jp = 1.35 * Id

        twin = ExtruderDigitalTwin(
            m_rotor=m,
            Id_rotor=Id,
            Jp_rotor=Jp,
            bearing_span=1.2,
            power_kw=450.0,
            custom_rpm=MOTOR_1X * 60.0,
            include_gravity=True,
            use_rolling_elements=False,
            sensor_noise_std=0.0
        )

        # scale nonlinear bearing stiffness
        twin.bearings["DE"]["Kh"] *= Kh_scale
        twin.bearings["NDE"]["Kh"] *= Kh_scale

        # scale damping
        for k in twin.bearings:
            twin.bearings[k]["Cx"] *= c_scale
            twin.bearings[k]["Cy"] *= c_scale

        # unbalance
        twin.ecc = ecc

        # simulate
        df = twin.simulate(T=2.0, fs=5000, settling_time=0.2)

        # synthetic spectrum
        f_sim, v_sim = simulated_velocity_fft(df, 5000)

        # interpolate to measured grid
        interp = interp1d(f_sim, v_sim, bounds_error=False, fill_value=0.0)
        v_sim_i = interp(TARGET_FREQS) * gain

        # spectral weights
        w = np.full_like(TARGET_FREQS, 0.15)

        # Motor 1X emphasis
        w[np.abs(TARGET_FREQS - MOTOR_1X) < 0.8] = 4.0

        # 2X and 3X
        for h, wh in [(2, 2.0), (3, 1.2)]:
            w[np.abs(TARGET_FREQS - h * MOTOR_1X) < 1.0] = np.maximum(
                w[np.abs(TARGET_FREQS - h * MOTOR_1X) < 1.0], wh
            )

        # broadband mid-band weighting
        mid = (TARGET_FREQS >= 50.0) & (TARGET_FREQS <= 300.0)
        w[mid] = np.maximum(w[mid], 1.0)

        # squared error
        err = (v_sim_i - TARGET_MAGS) ** 2
        obj = np.average(err, weights=w)

        # soft regularization / engineering priors
        penalty = 0.0
        penalty += 0.05 * ((Kh_scale - 1.0) / 0.5) ** 2
        penalty += 0.05 * ((c_scale - 1.0) / 0.5) ** 2
        penalty += 0.02 * ((ecc - 5e-6) / (5e-6)) ** 2

        return obj + penalty

    except Exception:
        return 1e9


# ----------------------------------------------------
# 5. OPTIMIZATION
# ----------------------------------------------------
bounds = [
    (1800.0, 3500.0),   # m_rotor
    (40.0, 200.0),      # Id_rotor
    (0.4, 2.2),         # Kh_scale
    (0.3, 3.0),         # c_scale
    (1e-6, 8e-5),       # ecc
    (0.05, 2.0),        # spectral gain
]

print("Running 4-DOF twin calibration...")

res = differential_evolution(
    objective,
    bounds,
    maxiter=25,
    popsize=15,
    tol=0.01,
    disp=True,
    polish=True,
    updating="deferred",
    workers=1
)

m, Id, Kh_s, c_s, ecc, g = res.x
Jp = 1.35 * Id

params = {
    "m_rotor": float(m),
    "Id_rotor": float(Id),
    "Jp_rotor": float(Jp),
    "Kh_scale": float(Kh_s),
    "c_scale": float(c_s),
    "ecc": float(ecc),
    "spectral_gain": float(g),
    "rpm": float(MOTOR_1X * 60.0),
    "power_kw": 450.0,
    "include_gravity": True,
    "use_rolling_elements": False
}

with open("digital_twin_calibration.json", "w") as f:
    json.dump(params, f, indent=4)

print("✅ 4-DOF digital twin calibrated and saved.")