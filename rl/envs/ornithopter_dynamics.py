"""
rl/envs/ornithopter_dynamics.py — 6-DOF Ornithopter Physics Simulator

Replaces MuJoCo. Full rigid-body flight dynamics with:
  - 6-DOF state: position (x,y,z), Euler angles (φ,θ,ψ), velocities
  - Flapping aerodynamics: lift/drag from quasi-steady blade-element theory
  - Wing inertia: each wing contributes angular momentum during stroke
  - Tail surfaces: elevator (pitch) + rudder (yaw) control
  - Gravity + atmospheric drag
  - Domain randomization: mass, inertia, aerodynamic coefficients, wind

State vector (18-dim):
  [x, y, z,          — position (m)
   phi, theta, psi,  — roll, pitch, yaw (rad)
   vx, vy, vz,       — linear velocity body frame (m/s)
   p, q, r,          — angular rate body frame (rad/s)
   phi_wl, phi_wr,   — left/right wing phase (rad)
   dphi_wl, dphi_wr] — left/right wing angular rate (rad/s)

Action vector (5-dim, maps from CPG/actuator):
  [delta_wl, delta_wr, — wing amplitude modulation [-1,1]
   tail_pitch,          — elevator deflection [-1,1]
   tail_yaw,            — rudder deflection [-1,1]
   throttle]            — motor throttle [0,1]

References:
  - Paranjape et al. (2012) "Novel dihedral-based control of flapping-wing
    aircraft with application to perching" IEEE T-RO
  - DeLaurier (1993) "An aerodynamic model for flapping-wing flight"
  - Grauer & Hubbard (2009) "Multibody model of an ornithopter" AIAA
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Physical Constants
# ─────────────────────────────────────────────────────────────────────────────

G       = 9.81    # gravity (m/s²)
RHO_AIR = 1.225   # air density (kg/m³) at sea level


# ─────────────────────────────────────────────────────────────────────────────
# Ornithopter Physical Parameters
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OrnithopterParams:
    """
    Physical parameters for one ornithopter configuration.
    Defaults match a ~500g eagle-scale ornithopter.
    Domain randomization perturbs these each episode.
    """
    # Body
    mass:        float = 0.50       # kg
    Ixx:         float = 0.0024     # roll inertia  (kg·m²)
    Iyy:         float = 0.0045     # pitch inertia
    Izz:         float = 0.0060     # yaw inertia

    # Wing geometry
    wingspan:    float = 0.80       # m (total)
    chord:       float = 0.12       # m (mean)
    wing_mass:   float = 0.040      # kg per wing
    flap_offset: float = 0.25       # spanwise CG offset of wing mass (m)

    # Aerodynamic coefficients (quasi-steady)
    CL_alpha:    float = 4.5        # lift curve slope (per rad)
    CD0:         float = 0.025      # zero-lift drag
    CD_alpha:    float = 0.8        # induced drag
    CL_max:      float = 1.4        # stall limit

    # Tail
    tail_area:   float = 0.010      # m²
    tail_arm:    float = 0.30       # m (tail CG to body CG)
    CL_tail:     float = 3.0        # tail lift slope

    # Motor/thrust
    k_thrust:    float = 0.35       # thrust per throttle unit at cruise (N)
    motor_tau:   float = 0.05       # motor time constant (s)

    # Atmospheric
    wind_x:      float = 0.0        # m/s (body frame)
    wind_y:      float = 0.0
    wind_z:      float = 0.0

    def randomize(self, rng: np.random.Generator,
                  level: float = 0.10) -> 'OrnithopterParams':
        """
        Return a new params instance with ±level% random perturbation.
        Used for domain randomization each episode.

        Args:
            rng:   random generator
            level: fractional perturbation (0.10 = ±10%)
        """
        def jitter(val, frac=level):
            return val * (1.0 + rng.uniform(-frac, frac))

        return OrnithopterParams(
            mass       = jitter(self.mass),
            Ixx        = jitter(self.Ixx),
            Iyy        = jitter(self.Iyy),
            Izz        = jitter(self.Izz),
            wingspan   = jitter(self.wingspan, 0.05),
            chord      = jitter(self.chord,    0.05),
            wing_mass  = jitter(self.wing_mass),
            flap_offset= jitter(self.flap_offset, 0.05),
            CL_alpha   = jitter(self.CL_alpha),
            CD0        = jitter(self.CD0),
            CD_alpha   = jitter(self.CD_alpha),
            CL_max     = self.CL_max,
            tail_area  = jitter(self.tail_area),
            tail_arm   = jitter(self.tail_arm, 0.05),
            CL_tail    = jitter(self.CL_tail),
            k_thrust   = jitter(self.k_thrust),
            motor_tau  = jitter(self.motor_tau),
            wind_x     = rng.uniform(-2.0, 2.0) * level * 10,
            wind_y     = rng.uniform(-2.0, 2.0) * level * 10,
            wind_z     = rng.uniform(-0.5, 0.5) * level * 10,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Aerodynamics
# ─────────────────────────────────────────────────────────────────────────────

def _rotation_matrix(phi: float, theta: float, psi: float) -> np.ndarray:
    """ZYX Euler → rotation matrix (body → world)."""
    cp, sp = np.cos(phi),   np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    cy, sy = np.cos(psi),   np.sin(psi)
    return np.array([
        [ct*cy,  sp*st*cy - cp*sy,  cp*st*cy + sp*sy],
        [ct*sy,  sp*st*sy + cp*cy,  cp*st*sy - sp*cy],
        [-st,    sp*ct,             cp*ct            ]
    ])


def _wing_aerodynamics(vx_b: float, vz_b: float,
                        phi_w: float, dphi_w: float,
                        side: float,
                        p: OrnithopterParams) -> Tuple[float, float, float]:
    """
    Quasi-steady blade-element aerodynamics for one wing.
    Returns (Lift_z, Drag_x, Rolling_moment) in body frame.

    Args:
        vx_b, vz_b: body-frame forward and vertical velocity (m/s)
        phi_w:      wing flap angle (rad, positive = upstroke)
        dphi_w:     wing flap rate (rad/s)
        side:       +1 = left wing, -1 = right wing
        p:          physical parameters
    """
    b = p.wingspan / 2.0    # semi-span
    c = p.chord

    # Effective local velocity at 3/4 span station
    r_eff  = 0.75 * b
    v_flap = dphi_w * r_eff   # tangential velocity from flapping

    # Resultant velocity seen by wing element
    v_x    = vx_b
    v_z    = vz_b + v_flap * np.cos(phi_w)
    v_tot  = float(np.sqrt(v_x**2 + v_z**2) + 0.1)   # avoid div/0

    # Effective angle of attack
    alpha = np.arctan2(v_z, max(v_x, 0.5))   # clip to avoid negative AoA issues
    alpha = float(np.clip(alpha, -0.4, 0.4))  # ±23° stall limit

    # Quasi-steady lift and drag
    q_dyn = 0.5 * RHO_AIR * v_tot**2
    S_eff = b * c / 2.0   # one wing area

    CL = float(np.clip(p.CL_alpha * alpha, -p.CL_max, p.CL_max))
    CD = p.CD0 + p.CD_alpha * alpha**2

    L = q_dyn * S_eff * CL    # lift (perpendicular to local flow)
    D = q_dyn * S_eff * CD    # drag (parallel to local flow)

    # Body-frame forces
    Fz = L * np.cos(alpha) - D * np.sin(alpha)   # vertical (thrust)
    Fx = -(D * np.cos(alpha) + L * np.sin(alpha)) # horizontal (drag)

    # Rolling moment from asymmetric lift
    M_roll = side * Fz * r_eff

    return Fx, Fz, M_roll


def _tail_aerodynamics(vx_b: float, vz_b: float,
                        vy_b: float,
                        tail_pitch: float, tail_yaw: float,
                        p: OrnithopterParams) -> Tuple[float, float, float, float]:
    """
    Tail surface forces and moments.
    Returns (Fz_tail, My_tail, Mz_tail, Fx_tail).
    """
    v_tot = float(np.sqrt(vx_b**2 + vz_b**2 + vy_b**2) + 0.1)
    q_dyn = 0.5 * RHO_AIR * v_tot**2

    # Elevator: pitch moment
    alpha_e = np.arctan2(vz_b, max(vx_b, 0.5)) + tail_pitch * 0.35
    Fz_tail = q_dyn * p.tail_area * p.CL_tail * float(np.clip(alpha_e, -0.5, 0.5))
    My_tail = -Fz_tail * p.tail_arm

    # Rudder: yaw moment
    beta    = np.arctan2(vy_b, max(vx_b, 0.5)) + tail_yaw * 0.35
    Fy_tail = q_dyn * p.tail_area * p.CL_tail * float(np.clip(beta, -0.5, 0.5))
    Mz_tail = -Fy_tail * p.tail_arm

    Fx_tail = -q_dyn * p.tail_area * 0.02   # tail drag

    return Fz_tail, My_tail, Mz_tail, Fx_tail


# ─────────────────────────────────────────────────────────────────────────────
# ODE Right-Hand Side
# ─────────────────────────────────────────────────────────────────────────────

def ornithopter_ode(t: float,
                    state: np.ndarray,
                    action: np.ndarray,
                    p: OrnithopterParams) -> np.ndarray:
    """
    18-DOF ornithopter equations of motion.

    State:  [x, y, z, phi, theta, psi, vx, vy, vz, p_r, q_r, r_r,
             phi_wl, phi_wr, dphi_wl, dphi_wr, thrust, 0]
    Action: [delta_wl, delta_wr, tail_pitch, tail_yaw, throttle]
    """
    x, y, z         = state[0],  state[1],  state[2]
    phi, theta, psi = state[3],  state[4],  state[5]
    vx, vy, vz      = state[6],  state[7],  state[8]
    p_r, q_r, r_r   = state[9],  state[10], state[11]
    phi_wl, phi_wr  = state[12], state[13]
    dphi_wl, dphi_wr= state[14], state[15]
    thrust_actual   = state[16]
    # state[17] unused padding

    # ── Action parsing ────────────────────────────────────────────────────
    delta_wl   = float(np.clip(action[0], -1.0, 1.0))
    delta_wr   = float(np.clip(action[1], -1.0, 1.0))
    tail_pitch = float(np.clip(action[2], -1.0, 1.0))
    tail_yaw   = float(np.clip(action[3], -1.0, 1.0))
    throttle   = float(np.clip(action[4],  0.0, 1.0))

    # ── Wing drive: CPG drives wing as a forced 2nd-order oscillator ──────
    # omega_w, zeta from profile — treated as fixed here (CPG provides phase)
    omega_w = 2 * np.pi * 1.0   # 1 Hz base (scaled by action)
    zeta_w  = 0.1                # lightly damped
    amp_l   = (1.0 + delta_wl) * 0.5   # [0,1] amplitude
    amp_r   = (1.0 + delta_wr) * 0.5

    # Wing equation: dphi'' + 2ζω dphi' + ω² phi = ω² * amp * sin(ωt)
    ddphi_wl = (-2*zeta_w*omega_w*dphi_wl
                - omega_w**2 * phi_wl
                + omega_w**2 * amp_l * np.sin(omega_w * t))
    ddphi_wr = (-2*zeta_w*omega_w*dphi_wr
                - omega_w**2 * phi_wr
                + omega_w**2 * amp_r * np.sin(omega_w * t + np.pi))

    # ── Aerodynamic forces (body frame) ──────────────────────────────────
    vx_rel = vx - p.wind_x
    vy_rel = vy - p.wind_y
    vz_rel = vz - p.wind_z

    Fx_l, Fz_l, Mroll_l = _wing_aerodynamics(vx_rel, vz_rel, phi_wl,  dphi_wl,  +1.0, p)
    Fx_r, Fz_r, Mroll_r = _wing_aerodynamics(vx_rel, vz_rel, phi_wr, dphi_wr, -1.0, p)

    Fz_t, My_t, Mz_t, Fx_t = _tail_aerodynamics(
        vx_rel, vz_rel, vy_rel, tail_pitch, tail_yaw, p)

    # Body drag
    v_sq = vx_rel**2 + vy_rel**2 + vz_rel**2
    Fx_drag = -0.5 * RHO_AIR * 0.005 * v_sq * np.sign(vx_rel)
    Fy_drag = -0.5 * RHO_AIR * 0.003 * v_sq * np.sign(vy_rel)

    # Total body-frame forces
    Fx_b = Fx_l + Fx_r + Fx_t + Fx_drag + thrust_actual
    Fy_b = Fy_drag
    Fz_b = Fz_l + Fz_r + Fz_t

    # ── Thrust ────────────────────────────────────────────────────────────
    thrust_cmd = throttle * p.k_thrust
    d_thrust   = (thrust_cmd - thrust_actual) / p.motor_tau

    # ── Rotation matrix body → world ──────────────────────────────────────
    R = _rotation_matrix(phi, theta, psi)

    # ── Linear acceleration (world frame) ─────────────────────────────────
    F_body = np.array([Fx_b, Fy_b, Fz_b])
    F_world = R @ F_body
    ax = F_world[0] / p.mass
    ay = F_world[1] / p.mass
    az = F_world[2] / p.mass - G      # gravity

    # ── Angular dynamics ──────────────────────────────────────────────────
    # Gyroscopic wing inertia: rolling moment from flapping
    Iw  = p.wing_mass * p.flap_offset**2   # wing rotational inertia
    Mx  = (Mroll_l + Mroll_r               # aerodynamic roll
           + Iw * (ddphi_wl - ddphi_wr))   # gyroscopic coupling
    My  = My_t                              # pitch from tail
    Mz  = Mz_t                              # yaw from tail

    dp_r = (Mx - (p.Izz - p.Iyy) * q_r * r_r) / p.Ixx
    dq_r = (My - (p.Ixx - p.Izz) * p_r * r_r) / p.Iyy
    dr_r = (Mz - (p.Iyy - p.Ixx) * p_r * q_r) / p.Izz

    # ── Euler angle kinematics ────────────────────────────────────────────
    cp, sp = np.cos(phi), np.sin(phi)
    ct, tt = np.cos(theta), np.tan(theta)
    dphi_dt   = p_r + (sp * q_r + cp * r_r) * tt
    dtheta_dt = cp * q_r - sp * r_r
    dpsi_dt   = (sp * q_r + cp * r_r) / (ct + 1e-6)

    return np.array([
        vx, vy, vz,                     # position rates
        dphi_dt, dtheta_dt, dpsi_dt,    # attitude rates
        ax, ay, az,                     # velocity rates (world frame)
        dp_r, dq_r, dr_r,               # angular rate derivatives
        dphi_wl, dphi_wr,               # wing angle rates
        ddphi_wl, ddphi_wr,             # wing angular acceleration
        d_thrust, 0.0,                  # motor + padding
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Simulator class
# ─────────────────────────────────────────────────────────────────────────────

class OrnithopterSim:
    """
    Integrates the ornithopter ODE forward in time.

    Usage:
        sim = OrnithopterSim(params)
        sim.reset()
        for _ in range(200):
            obs, crashed = sim.step(action, dt=0.005)
    """

    STATE_DIM  = 18
    ACTION_DIM = 5

    def __init__(self, params: Optional[OrnithopterParams] = None):
        self.params = params or OrnithopterParams()
        self.state  = np.zeros(self.STATE_DIM)
        self.t      = 0.0
        self._reset_state()

    def reset(self, params: Optional[OrnithopterParams] = None) -> np.ndarray:
        if params is not None:
            self.params = params
        self._reset_state()
        self.t = 0.0
        return self._obs()

    def _reset_state(self) -> None:
        """Initial condition: level flight at 10 m altitude, 8 m/s forward."""
        self.state = np.zeros(self.STATE_DIM)
        self.state[2] = 10.0    # z = 10m altitude
        self.state[6] = 8.0     # vx = 8 m/s forward cruise
        self.state[16] = 0.3    # initial thrust
        # Small random perturbation to break symmetry
        self.state[3:6] += np.random.default_rng().normal(0, 0.02, 3)

    def step(self, action: np.ndarray,
             dt: float = 0.005) -> Tuple[np.ndarray, bool]:
        """
        Integrate ODE forward by dt using RK45.

        Returns:
            obs:     observation vector
            crashed: True if ground contact or diverged
        """
        action = np.clip(action, [-1,-1,-1,-1,0], [1,1,1,1,1])
        sol = solve_ivp(
            ornithopter_ode,
            [self.t, self.t + dt],
            self.state,
            args=(action, self.params),
            method="RK45",
            max_step=dt,
            rtol=1e-3, atol=1e-4,
        )
        if sol.success:
            self.state = sol.y[:, -1]
        self.t += dt

        # Clamp angles to avoid gimbal lock singularity
        self.state[4] = float(np.clip(self.state[4], -1.4, 1.4))  # pitch ±80°

        # Check for crash or divergence
        crashed = (self.state[2] < 0.3 or                    # ground
                   abs(self.state[3]) > 1.5 or               # extreme roll
                   abs(self.state[4]) > 1.4 or               # extreme pitch
                   not np.all(np.isfinite(self.state)))

        return self._obs(), crashed

    def _obs(self) -> np.ndarray:
        """
        32-dim observation vector for RL policy.
        Normalized to roughly [-1, 1] range.
        """
        s = self.state
        return np.array([
            # Position (normalized, relative to 10m target altitude)
            s[0] / 50.0,                    # x (forward distance / 50m)
            s[1] / 20.0,                    # y (lateral / 20m)
            (s[2] - 10.0) / 10.0,          # altitude error / 10m
            # Attitude (rad)
            s[3] / np.pi,                   # roll / π
            s[4] / (np.pi/2),               # pitch / (π/2)
            s[5] / np.pi,                   # yaw / π
            # Linear velocity (m/s, normalized by cruise speed 8 m/s)
            s[6] / 8.0,
            s[7] / 4.0,
            s[8] / 4.0,
            # Angular rates (rad/s, normalized)
            s[9]  / 3.0,   # roll rate
            s[10] / 2.0,   # pitch rate
            s[11] / 2.0,   # yaw rate
            # Wing state
            np.sin(s[12]),  np.cos(s[12]),  # left wing phase (sin/cos)
            np.sin(s[13]),  np.cos(s[13]),  # right wing phase
            s[14] / 10.0,                   # left wing rate
            s[15] / 10.0,                   # right wing rate
            # Thrust
            s[16] / 0.5,
            # Derived quantities
            float(np.sqrt(s[6]**2 + s[7]**2 + s[8]**2)) / 10.0,  # airspeed
            float(np.arctan2(s[8], max(s[6], 0.1))),               # AoA (rad)
            float(np.sqrt(s[9]**2 + s[10]**2 + s[11]**2)) / 3.0, # angular speed
            # Wing differential (asymmetry signal)
            (s[12] - s[13]) / np.pi,
            (s[14] - s[15]) / 10.0,
            # Altitude rate
            s[8] / 5.0,
            # Energy state proxy (kinetic + potential per unit mass)
            (0.5*(s[6]**2+s[7]**2+s[8]**2) + G*s[2]) / 500.0,
            # Padding (reserved for future sensor channels)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ], dtype=np.float32)

    @property
    def obs_dim(self) -> int:
        return 32

    @property
    def act_dim(self) -> int:
        return self.ACTION_DIM