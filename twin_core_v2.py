import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import root
import warnings

warnings.filterwarnings("ignore")


class ExtruderDigitalTwin:
    """
    4-DOF rigid rotor on two bearings (DE / NDE), with:
      - nonlinear radial support
      - optional rolling-element bearing contact model
      - gearbox radial load at DE
      - gravity
      - local support damping
      - optional synthetic measurement noise

    State:
        [x, y, thx, thy, vx, vy, wx, wy]

    Coordinates:
        x, y   : rotor CG translations
        thx    : rotation about x-axis
        thy    : rotation about y-axis

    Local bearing displacement at axial station xb:
        dx = x - thy*xb
        dy = y + thx*xb
    """

    def __init__(
        self,
        m_rotor=2500.0,
        Id_rotor=80.0,              # transverse inertia [kg m^2]
        Jp_rotor=120.0,             # polar inertia [kg m^2]
        bearing_span=1.2,
        power_kw=450.0,
        custom_rpm=None,
        include_gravity=True,
        use_rolling_elements=False,
        sensor_noise_std=0.0
    ):
        self.m = m_rotor
        self.Id = Id_rotor
        self.Jp = Jp_rotor
        self.L = bearing_span
        self.include_gravity = include_gravity
        self.use_rolling_elements = use_rolling_elements
        self.sensor_noise_std = sensor_noise_std

        # ------------------------------
        # Speed / power
        # ------------------------------
        self.motor_rpm = 1582.0 if custom_rpm is None else float(custom_rpm)
        self.omega = self.motor_rpm * 2 * np.pi / 60.0
        self.power_w = power_kw * 1000.0
        self.torque = self.power_w / self.omega if self.omega > 1e-9 else 0.0

        # ------------------------------
        # Gear load decomposition
        # ------------------------------
        self.reduction_ratio = 5.33
        self.D2 = 0.120               # reference pitch diameter [m]
        self.F_t = 2.0 * self.torque / self.D2

        self.alpha_n = np.deg2rad(20.0)   # normal pressure angle
        self.beta = np.deg2rad(15.0)      # helix angle

        self.F_r = self.F_t * (np.tan(self.alpha_n) / np.cos(self.beta))
        self.F_a = self.F_t * np.tan(self.beta)   # stored for future axial DOF

        # ------------------------------
        # Unbalance
        # ------------------------------
        self.ecc = 2.5e-6

        # Optional phenomenological transmitted forcing from gearbox side
        self.enable_output_side_surrogate = False
        self.omega_gb = self.omega / self.reduction_ratio
        self.ecc_gb = 8.0e-6

        # ------------------------------
        # Bearing data
        # ------------------------------
        self.bearings = {
            "DE": {
                "Kh": 6.56e9,
                "Cx": 6.0e4,
                "Cy": 6.0e4,
                "clearance": 15e-6,
                "damage": 0.0,
                "x": +self.L/2,
                # rolling element data
                "Z": 8,
                "d_roll": 35.7e-3,
                "D_pitch": 175.0e-3,
                "alpha": 0.0,
                "defect_center": None,       # radians
                "defect_width": None,        # radians
            },
            "NDE": {
                "Kh": 4.2e9,
                "Cx": 5.0e4,
                "Cy": 5.0e4,
                "clearance": 12e-6,
                "damage": 0.0,
                "x": -self.L/2,
                "Z": 8,
                "d_roll": 35.7e-3,
                "D_pitch": 175.0e-3,
                "alpha": 0.0,
                "defect_center": None,
                "defect_width": None,
            }
        }

        self._q0 = None

    # -------------------------------------------------
    # Helper: local kinematics at a bearing station
    # -------------------------------------------------
    def bearing_local_state(self, xb, x, y, thx, thy, vx, vy, wx, wy):
        dx = x - thy * xb
        dy = y + thx * xb
        dvx = vx - wy * xb
        dvy = vy + wx * xb
        return dx, dy, dvx, dvy

    # -------------------------------------------------
    # Simple nonlinear radial support model
    # -------------------------------------------------
    def radial_bearing_force(self, b, dx, dy, dvx, dvy):
        r = np.hypot(dx, dy)
        delta = r - b["clearance"]

        if delta <= 0:
            return 0.0, 0.0

        Kh = b["Kh"] * (1.0 - b["damage"])
        F = Kh * delta**1.5

        # restoring force
        Fx = -F * dx / r
        Fy = -F * dy / r

        # local damping (always active once in contact)
        Fx += -b["Cx"] * dvx
        Fy += -b["Cy"] * dvy
        return Fx, Fy

    # -------------------------------------------------
    # Rolling-element support model (optional)
    # -------------------------------------------------
    def rolling_element_bearing_force(self, b, dx, dy, dvx, dvy, t):
        Fx, Fy = 0.0, 0.0

        Z = b["Z"]
        d = b["d_roll"]
        Dp = b["D_pitch"]
        alpha = b["alpha"]

        gamma = d / Dp
        omega_cage = self.omega * (1.0 - gamma * np.cos(alpha)) / 2.0

        for j in range(Z):
            theta_j = omega_cage * t + 2.0 * np.pi * j / Z

            # projection of local displacement along rolling element direction
            delta = dx * np.cos(theta_j) + dy * np.sin(theta_j) - b["clearance"]

            if delta <= 0:
                continue

            Kh_local = b["Kh"] * (1.0 - b["damage"])

            # optional smooth defect modulation
            if b["defect_center"] is not None and b["defect_width"] is not None:
                theta_mod = (theta_j - b["defect_center"] + np.pi) % (2*np.pi) - np.pi
                lam = 80.0
                half_w = 0.5 * b["defect_width"]
                smooth_window = 0.5 * (
                    np.tanh(lam * (theta_mod + half_w)) -
                    np.tanh(lam * (theta_mod - half_w))
                )
                Kh_local *= (1.0 - b["damage"] * smooth_window)

            f_contact = Kh_local * delta**1.5
            Fx += -f_contact * np.cos(theta_j)
            Fy += -f_contact * np.sin(theta_j)

        # local viscous damping
        Fx += -b["Cx"] * dvx
        Fy += -b["Cy"] * dvy
        return Fx, Fy

    # -------------------------------------------------
    # Unified bearing force
    # -------------------------------------------------
    def bearing_force(self, bearing_name, x, y, thx, thy, vx, vy, wx, wy, t):
        b = self.bearings[bearing_name]
        xb = b["x"]
        dx, dy, dvx, dvy = self.bearing_local_state(xb, x, y, thx, thy, vx, vy, wx, wy)

        if self.use_rolling_elements:
            return self.rolling_element_bearing_force(b, dx, dy, dvx, dvy, t)
        return self.radial_bearing_force(b, dx, dy, dvx, dvy)

    # -------------------------------------------------
    # Static equilibrium
    # -------------------------------------------------
    def solve_equilibrium(self):
        x_de = self.bearings["DE"]["x"]

        def residual(q):
            x, y, thx, thy = q
            Fx = Fy = Mx = My = 0.0

            for k in self.bearings:
                fx, fy = self.bearing_force(k, x, y, thx, thy, 0.0, 0.0, 0.0, 0.0, 0.0)
                xb = self.bearings[k]["x"]
                Fx += fx
                Fy += fy
                Mx += fy * xb
                My -= fx * xb

            # external gearbox radial load at DE
            Fy -= self.F_r
            Mx += (-self.F_r) * x_de

            # gravity
            if self.include_gravity:
                Fy -= self.m * 9.81

            return [Fx, Fy, Mx, My]

        y0 = -(max(b["clearance"] for b in self.bearings.values()) + 30e-6)
        sol = root(residual, [0.0, y0, 0.0, 0.0])

        if not sol.success:
            raise RuntimeError(f"Equilibrium did not converge: {sol.message}")

        self._q0 = list(sol.x) + [0.0, 0.0, 0.0, 0.0]
        return self._q0

    # -------------------------------------------------
    # Equations of motion
    # -------------------------------------------------
    def eom(self, t, s):
        x, y, thx, thy, vx, vy, wx, wy = s

        Fx = Fy = Mx = My = 0.0
        bearing_reactions = {}

        # bearing reactions
        for k in self.bearings:
            fx, fy = self.bearing_force(k, x, y, thx, thy, vx, vy, wx, wy, t)
            xb = self.bearings[k]["x"]

            Fx += fx
            Fy += fy
            Mx += fy * xb
            My -= fx * xb
            bearing_reactions[k] = (fx, fy)

        # rotor unbalance at spin speed
        Fx += self.m * self.ecc * self.omega**2 * np.cos(self.omega * t)
        Fy += self.m * self.ecc * self.omega**2 * np.sin(self.omega * t)

        # optional surrogate transmitted forcing from output side
        if self.enable_output_side_surrogate:
            Fx += self.m * self.ecc_gb * self.omega_gb**2 * np.cos(self.omega_gb * t)
            Fy += self.m * self.ecc_gb * self.omega_gb**2 * np.sin(self.omega_gb * t)

        # gearbox radial force at DE
        x_de = self.bearings["DE"]["x"]
        Fy -= self.F_r
        Mx += (-self.F_r) * x_de

        # gravity
        if self.include_gravity:
            Fy -= self.m * 9.81

        ax = Fx / self.m
        ay = Fy / self.m

        # gyroscopic coupling (signs depend on convention; keep consistent)
        athx = (Mx - self.Jp * self.omega * wy) / self.Id
        athy = (My + self.Jp * self.omega * wx) / self.Id

        return np.array([vx, vy, wx, wy, ax, ay, athx, athy])

    # -------------------------------------------------
    # Simulation with settling and acceleration outputs
    # -------------------------------------------------
    def simulate(self, T=1.0, fs=5000, settling_time=0.1):
        if self._q0 is None:
            self.solve_equilibrium()

        total_T = T + settling_time
        t_eval = np.linspace(0.0, total_T, int(total_T * fs) + 1)

        sol = solve_ivp(
            self.eom,
            [0.0, total_T],
            self._q0,
            t_eval=t_eval,
            method="BDF",
            rtol=1e-6,
            atol=1e-9
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        mask = sol.t >= settling_time
        t = sol.t[mask] - settling_time

        x = sol.y[0, mask]
        y = sol.y[1, mask]
        thx = sol.y[2, mask]
        thy = sol.y[3, mask]
        vx = sol.y[4, mask]
        vy = sol.y[5, mask]
        wx = sol.y[6, mask]
        wy = sol.y[7, mask]

        ax_list = []
        ay_list = []

        for i in range(len(t)):
            ds = self.eom(sol.t[mask][i], [x[i], y[i], thx[i], thy[i], vx[i], vy[i], wx[i], wy[i]])
            ax = ds[4]
            ay = ds[5]

            if self.sensor_noise_std > 0:
                ax += np.random.normal(0.0, self.sensor_noise_std)
                ay += np.random.normal(0.0, self.sensor_noise_std)

            ax_list.append(ax)
            ay_list.append(ay)

        return pd.DataFrame({
            "t": t,
            "x": x,
            "y": y,
            "thx": thx,
            "thy": thy,
            "vx": vx,
            "vy": vy,
            "wx": wx,
            "wy": wy,
            "ax": np.array(ax_list),
            "ay": np.array(ay_list),
        })