import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import warnings

warnings.filterwarnings('ignore')

class ExtruderDigitalTwin:
    def __init__(self, m_rotor=2500.0, k_shaft=1e8, c_sys=20000.0, power_kw=450.0, custom_rpm=None):
        """
        [NÚCLEO FÍSICO MDOF: Asset 103481 (Extrusora 3)]
        HIBRIDACIÓN CINEMÁTICA: Puente de Reducción 5.33:1
        """
        self.m = m_rotor
        self.k_shaft = k_shaft
        self.c = c_sys
        
        # ==========================================
        # 1. KINEMATIC BRIDGE (Motor vs Gearbox)
        # ==========================================
        self.motor_rpm = custom_rpm if custom_rpm else 1582.0 
        self.omega_motor = self.motor_rpm * (2 * np.pi / 60.0)
        
        self.D2 = 120.0e-3 
        self.reduction_ratio = 5.33
        self.D1 = self.D2 * self.reduction_ratio 
        
        self.omega_gearbox = self.omega_motor / self.reduction_ratio
        
        self.power_w = power_kw * 1000.0
        self.tau_in = self.power_w / self.omega_motor if self.omega_motor > 0 else 0
        self.F_t = (2 * self.tau_in) / self.D2
        
        alpha_n = 20 * (np.pi / 180.0)
        beta = 15 * (np.pi / 180.0)
        self.F_r = self.F_t * (np.tan(alpha_n) / np.cos(beta))
        self.F_a = self.F_t * np.tan(beta)
        
        self.unbalance_motor = 2.5e-6 
        self.unbalance_gearbox = 8.0e-6 
        
        # ==========================================
        # 2. BEARING PARAMETERS (SKF 6322)
        # ==========================================
        self.Z = 8 
        self.d = 35.7e-3          
        self.D_bearing = 175.0e-3          
        self.alpha = 0.0          
        self.Kh = 6.56e9          
        self.damage_severity = 0.0
        
        # [FIX]: Added 15 micron radial clearance for physical realism and ODE stability
        self.clearance = 15.0e-6 
        
    def get_hertzian_restoring_force(self, x, y, t):
        Fx, Fy = 0.0, 0.0
        gamma = self.d / self.D_bearing
        omega_cage = self.omega_motor * (1 - gamma * np.cos(self.alpha)) / 2.0
        
        for j in range(self.Z):
            theta_j = omega_cage * t + (2 * np.pi * j / self.Z)
            
            # [FIX]: Subtract clearance from the deformation
            delta = x * np.cos(theta_j) + y * np.sin(theta_j) - self.clearance
            
            if delta > 0:
                # [FIX]: Removed the singular np.sqrt() factor. Standard Hertzian mechanics is naturally stable.
                local_kh = self.Kh 
                
                if self.damage_severity > 0:
                    theta_mod = theta_j % (2*np.pi)
                    lam = 50.0 
                    t_smooth = 0.5 * (np.tanh(lam * (theta_mod - 4.3)) - np.tanh(lam * (theta_mod - 4.9)))
                    local_kh = local_kh * (1.0 - (self.damage_severity * t_smooth))
                
                f_contact = local_kh * (delta ** 1.5)
                Fx -= f_contact * np.cos(theta_j)
                Fy -= f_contact * np.sin(theta_j)
                
        return Fx, Fy

    def equations_of_motion(self, t, state):
        x, y, vx, vy = state
        F_hertz_x, F_hertz_y = self.get_hertzian_restoring_force(x, y, t)
        
        # ==========================================
        # 3. MULTI-SOURCE FORCING SUMMATION
        # ==========================================
        F_unb_motor_x = self.m * self.unbalance_motor * (self.omega_motor**2) * np.cos(self.omega_motor * t)
        F_unb_motor_y = self.m * self.unbalance_motor * (self.omega_motor**2) * np.sin(self.omega_motor * t)
        
        F_unb_gb_x = self.m * self.unbalance_gearbox * (self.omega_gearbox**2) * np.cos(self.omega_gearbox * t)
        F_unb_gb_y = self.m * self.unbalance_gearbox * (self.omega_gearbox**2) * np.sin(self.omega_gearbox * t)
        
        F_static_x = -self.F_t
        F_static_y = -(self.m * 9.81) - self.F_r
        
        ax = (F_unb_motor_x + F_unb_gb_x + F_static_x + F_hertz_x - (self.c * vx) - (self.k_shaft * x)) / self.m
        ay = (F_unb_motor_y + F_unb_gb_y + F_static_y + F_hertz_y - (self.c * vy) - (self.k_shaft * y)) / self.m
        
        return [vx, vy, ax, ay]

    def simulate_vibration(self, duration_sec=1.0, sampling_hz=5000):
        # [FIX]: Add a 0.1s settling time to absorb the massive initial state transient
        settling_time = 0.1
        total_duration = duration_sec + settling_time
        
        t_span = (0, total_duration)
        t_eval = np.linspace(0, total_duration, int(total_duration * sampling_hz))
        
        # ==========================================
        # 4. EQUILIBRIUM q0 SOLVER
        # ==========================================
        k_total_est = self.k_shaft + (self.Kh * 0.0001**0.5) 
        x_eq = -self.F_t / k_total_est
        y_eq = -(self.m*9.81 + self.F_r) / k_total_est
        q0 = [x_eq, y_eq, 0.0, 0.0] 
        
        sol = solve_ivp(
            fun=self.equations_of_motion, 
            t_span=t_span, 
            y0=q0, 
            t_eval=t_eval, 
            method='BDF', 
            rtol=1e-5, 
            atol=1e-10
        )
        
        # Slice off the initial settling transient
        mask = sol.t >= settling_time
        t_clean = sol.t[mask] - settling_time
        x_clean, y_clean = sol.y[0][mask], sol.y[1][mask]
        vx_clean, vy_clean = sol.y[2][mask], sol.y[3][mask]
        
        ax_list, ay_list = [], []
        for i in range(len(t_clean)):
            _, _, ax, ay = self.equations_of_motion(t_clean[i] + settling_time, [x_clean[i], y_clean[i], vx_clean[i], vy_clean[i]])
            
            # RUIDO FISICO CONTROLADO (Executed beautifully outside the ODE solver)
            ax += np.random.normal(0, 0.05)
            ay += np.random.normal(0, 0.05)
            
            ax_list.append(ax)
            ay_list.append(ay)
            
        return pd.DataFrame({
            'time': t_clean, 
            'acc_x_ms2': ax_list, 
            'acc_y_ms2': ay_list,
            'disp_x_m': x_clean,
            'disp_y_m': y_clean
        })

if __name__ == "__main__":
    print("[INIT] Evaluando estabilidad del Simulador IEC 710kW (Extrusora 3)...")
    sim = ExtruderDigitalTwin(power_kw=710.0)
    df = sim.simulate_vibration(duration_sec=0.2, sampling_hz=5000)
    rms_x = np.sqrt(np.mean(df['acc_x_ms2']**2))
    rms_y = np.sqrt(np.mean(df['acc_y_ms2']**2))
    g_rms = rms_x / 9.81
    status = '✅ FISICAMENTE VALIDO' if g_rms < 10.0 else '❌ ODE INESTABLE'
    print(f"{status} | RMS = {rms_x:.3f} m/s2 = {g_rms:.3f} g  (objetivo: < 10g)")
    print(f"  Y: {rms_y:.3f} m/s2")
