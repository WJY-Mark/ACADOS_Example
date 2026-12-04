from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver, AcadosSimSolver
import numpy as np
import scipy.linalg
import os
import logging

import os
import sys
import shutil
import errno
import timeit

import time
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

import numpy as np
import scipy.linalg
from typing import List

import numpy as np
import casadi as ca
import math

from scipy.linalg import expm


logger = logging.getLogger()
handler = logging.StreamHandler()
formatter = logging.Formatter(
    '%(asctime)s %(name)-12s %(levelname)-8s %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(logging.DEBUG)

# State indices
IDX_BETA = 0
IDX_YAW_RATE = 1
IDX_HEADING_ERROR = 2
IDX_LATERAL_ERROR = 3
IDX_FYF = 4

# Normalization: x_or_u_normalized = x_or_u_physical / SCALE
# Set SCALE = 1.0 to disable normalization for that variable
FYF_SCALE = 1.0e4              # Fyf_n = Fyf / FYF_SCALE
DF_SCALE = 1.0e4               # dFyf_n = dFyf / DF_SCALE

# State bounds (physical values, Fyf auto-scaled by FYF_SCALE)
BETA_UPPER = 0.2               # ~11.5 deg
YAW_RATE_UPPER = 0.5           # rad/s
HEADING_ERROR_UPPER = 1.0      # rad (~17 deg)
LATERAL_ERROR_UPPER = 5.0      # m
FYF_PHYSICAL_MAX = 0.8e4       # N
FYF_N_UPPER = FYF_PHYSICAL_MAX / FYF_SCALE
FYF_N_LOWER = -FYF_N_UPPER

BETA_LOWER = -BETA_UPPER
YAW_RATE_LOWER = -YAW_RATE_UPPER
HEADING_ERROR_LOWER = -HEADING_ERROR_UPPER
LATERAL_ERROR_LOWER = -LATERAL_ERROR_UPPER

# Control bounds (physical value, auto-scaled by DF_SCALE)
DFYF_PHYSICAL_MAX = 1.0e5     # N/s
DFYF_N_UPPER = DFYF_PHYSICAL_MAX / DF_SCALE
DFYF_N_LOWER = -DFYF_N_UPPER
# Initial state (physical values, Fyf auto-scaled)
BETA_INIT = 0.0
YAW_RATE_INIT = 0.0
HEADING_ERROR_INIT = 0.0
LATERAL_ERROR_INIT = 0.0
FYF_N_INIT = 0.0               # = Fyf_physical_init / FYF_SCALE

# Vehicle parameters (default values)
VEHICLE_MASS = 2594.0          # kg
VEHICLE_LF = 1.588               # m, CG to front axle
VEHICLE_LR = 1.451               # m, CG to rear axle
VEHICLE_IZ = 2500.0            # kg*m^2, yaw inertia
# Nominal operating parameters
VX_NOMINAL = 33.39            # m/s
KAPPA_REF_NOMINAL = 0.0        # 1/m
SLOPE_R_NOMINAL = 149738        # N/rad, rear tire cornering stiffness
ALPHA_R_BAR_NOMINAL = 0.0      # rad
FYR_BAR_NOMINAL = 0.0          # N

# Discretization mode: True = ZOH (pre-computed, exact for LTI),
#                      False = acados IRK (implicit Runge-Kutta)
USE_ZOH = False

USE_STATE_REF = True

# Constraint 1: Front wheel angle (linear path constraint)
#   Geometric slip + linear tire: α_f ≈ β + (lf/vx)*yaw_rate − δ,  Fyf ≈ Cf * α_f
#   ⇒  δ ≈ β + (lf/vx)*yaw_rate − Fyf / Cf
#   State uses Fyf_n = Fyf / FYF_SCALE  ⇒  Fyf = FYF_SCALE * Fyf_n
#   Cf = CF_FIT [N/rad]: secant from brush tire at ALPHA_F_FIT (see compute_cf_fit_front_secant)
ALPHA_F_FIT = 4.0 / 180.0 * math.pi
CF = 1.2e5
DELTA_MAX = 0.07
DELTA_MIN = -DELTA_MAX
W_SLACK_DELTA_L1 = 10000.0
W_SLACK_DELTA_L2 = 10000.0

# Constraint 3: Soft lateral error bounds
#   lat_error ∈ [LATERAL_ERROR_LOWER - sl, LATERAL_ERROR_UPPER + su]
W_SLACK_LAT_L1 = 100.0       # linear penalty (N/m per meter violation)
W_SLACK_LAT_L2 = 0.0         # quadratic penalty

# Constraint 4: Soft yaw rate bounds
#   yaw_rate ∈ [YAW_RATE_LOWER - sl, YAW_RATE_UPPER + su]
W_SLACK_YAW_RATE_L1 = 1000.0  # linear penalty (per rad/s violation)
W_SLACK_YAW_RATE_L2 = 0.0     # quadratic penalty

# Constraint 5: Soft front lateral force bounds (normalized)
#   Fyf_n ∈ [FYF_N_LOWER - sl, FYF_N_UPPER + su]
#   Fyf_n is a pure integrator of dFyf_n, so a large L1 weight (exact penalty)
#   keeps the slack at zero whenever the hard problem is feasible.
W_SLACK_FYF_L1 = 10000.0      # linear penalty (per unit Fyf_n violation = FYF_SCALE N)
W_SLACK_FYF_L2 = 0.0          # quadratic penalty

# Constraint 6: Soft rear slip angle (linear path constraint, row 1 of C)
#   α_r = β − (lr/vx)*yaw_rate ∈ [ALPHA_R_MIN - sl, ALPHA_R_MAX + su]
ALPHA_R_MAX = 5.0 / 180.0 * math.pi
ALPHA_R_MIN = -ALPHA_R_MAX
W_SLACK_ALPHA_R_L1 = 10000.0
W_SLACK_ALPHA_R_L2 = 10000.0

# General constraint rows (C·x + D·u ∈ [lg, ug]): 0 = δ, 1 = α_r
NG = 2

# Cost weights (Bryson's rule inspired)
W_BETA = 1e-2
W_YAW_RATE = 15.0
W_HEADING_ERROR = 20.0
W_LATERAL_ERROR = 1.5

# ---- Cost mode switch -------------------------------------------------
# The 5th residual row of Vx is shared by two alternative costs:
#   USE_DELTA_LIN_COST = True : row = δ_lin, weight = W_DELTA_LIN
#   USE_DELTA_LIN_COST = False: row = Fyf_n, weight = W_FYF_N
# Exactly one is active; the other weight is unused.
USE_DELTA_LIN_COST = True

# Physical weight for Fyf, auto-scaled by FYF_SCALE^2 (switch = False)
W_FYF_PHYSICAL = 1e-10
W_FYF_N = W_FYF_PHYSICAL * (FYF_SCALE * FYF_SCALE)
# Physical weight for dFyf, auto-scaled by DF_SCALE^2
W_DFYF_PHYSICAL = 1.0e-8
W_DFYF_N = W_DFYF_PHYSICAL * (DF_SCALE * DF_SCALE)
# Weight on the linear front-wheel-angle estimate (switch = True)
#   δ_lin = β + (lf/vx)*yaw_rate − (FYF_SCALE/CF_FIT)*Fyf_n
# applied as W_DELTA_LIN * δ_lin² by replacing Vx[IDX_FYF, :] with c:
#   cost_x = x^T (Q + W_DELTA_LIN*c*c^T) x,  c = [1, lf/vx, 0, 0, -FYF_SCALE/CF_FIT]
# with Q the diagonal state weights (Fyf weight = 0). Vx is rebuilt per stage
# because vx / lf vary; W stays constant and diagonal.
# Units: 1/rad². Tune against W_HEADING_ERROR and DELTA_MAX (0.07 rad).
W_DELTA_LIN = 1.0


NX = 5
NU = 1
# Discrete parameter layout: [A_d(25), Bu_d(5), Bd_d(5)] = 35
N_PARAM_DISC = NX * NX + NX * NU + NX  # 35

# Tire / gravity (used for CF_FIT secant from brush model)
mu = 1.0
g = 9.81


def brush_tire_lateral_force(C_alpha, Fz, alpha):
    alpha_threshold = math.atan(3 * mu * Fz / C_alpha)
    tan_alpha = math.tan(alpha)
    sec_alpha = 1.0 / math.cos(alpha)
    sec2_alpha = sec_alpha * sec_alpha

    if abs(alpha) < alpha_threshold:
        Fy = (-C_alpha * tan_alpha + (C_alpha**2) /
              (3.0 * mu * Fz) * abs(tan_alpha) * tan_alpha - (C_alpha**3) /
              (27.0 * mu**2 * Fz**2) * tan_alpha**3)

        dFy_dalpha = (-C_alpha * sec2_alpha + 2 * C_alpha**2 /
                      (3.0 * mu * Fz) * abs(tan_alpha) * sec2_alpha -
                      C_alpha**3 /
                      (9.0 * mu**2 * Fz**2) * tan_alpha**2 * sec2_alpha)
    else:
        Fy = -mu * Fz * math.copysign(1.0, alpha)
        dFy_dalpha = 0.0
    return Fy, dFy_dalpha


def compute_cf_fit_front_secant(C_alpha, alpha_fit):
    """
    Match C++: Fzf = m*g*lr/(lf+lr), BrushTireLateralForce(C,Fzf,α,&Fyf),
    CF_FIT = Fyf / α.  Secant stiffness [N/rad]; sign follows brush Fy convention.
    """
    Fzf = VEHICLE_MASS * g * VEHICLE_LR / (VEHICLE_LF + VEHICLE_LR)
    Fyf_fit, _ = brush_tire_lateral_force(C_alpha, Fzf, alpha_fit)
    return Fyf_fit / alpha_fit

CF_FIT = compute_cf_fit_front_secant(CF, ALPHA_F_FIT)


def compute_continuous_matrices(vx, kappa_ref, slope_r, alpha_r_bar, Fyr_bar,
                                mass, lf, lr, Iz):
    """Build A_con, Bu_con, Bd_con from physical parameters (after normalization)."""
    Sf = FYF_SCALE
    Sd = DF_SCALE
    d_rear = slope_r * alpha_r_bar + Fyr_bar

    A_con = np.array([
        [-slope_r / (mass * vx), slope_r * lr / (mass * vx**2) - 1, 0, 0, Sf / (mass * vx)],
        [slope_r * lr / Iz,     -slope_r * lr**2 / (Iz * vx),       0, 0, Sf * lf / Iz],
        [0,                      1,                                   0, 0, 0],
        [vx,                     0,                                   vx, 0, 0],
        [0,                      0,                                   0, 0, 0],
    ])

    Bu_con = np.array([
        [0],
        [0],
        [0],
        [0],
        [Sd / Sf],
    ])

    Bd_con = np.array([
        d_rear / (mass * vx),
        -d_rear * lr / Iz,
        -vx * kappa_ref,
        0,
        0,
    ])

    return A_con, Bu_con, Bd_con


def c2d_zoh(A_con, Bu_con, Bd_con, dt):
    """Zero-order hold discretization via matrix exponential (exact for LTI)."""
    nx = A_con.shape[0]
    nu = Bu_con.shape[1]

    M = np.zeros((nx + nu + 1, nx + nu + 1))
    M[:nx, :nx] = A_con * dt
    M[:nx, nx:nx + nu] = Bu_con * dt
    M[:nx, nx + nu] = Bd_con * dt

    eM = expm(M)

    A_d = eM[:nx, :nx]
    Bu_d = eM[:nx, nx:nx + nu]
    Bd_d = eM[:nx, nx + nu]

    return A_d, Bu_d, Bd_d


def discretize_stage(phys_params, dt):
    """Compute discrete matrices for one stage and pack into parameter vector.
    phys_params: [vx, kappa_ref, slope_r, alpha_r_bar, Fyr_bar, mass, lf, lr, Iz]
    Returns: flat array of length N_PARAM_DISC = 35
    """
    A_con, Bu_con, Bd_con = compute_continuous_matrices(*phys_params)
    A_d, Bu_d, Bd_d = c2d_zoh(A_con, Bu_con, Bd_con, dt)
    return np.concatenate([A_d.flatten(order='F'), Bu_d.flatten(order='F'), Bd_d])


N_PARAM_PHYS = 9   # [vx, kappa_ref, slope_r, alpha_r_bar, Fyr_bar, mass, lf, lr, Iz]


def build_kkt_matrix(A_list, Bu_list, Q, R, Q_e, N, nx, nu, sigma=0.0):
    """
    Build the KKT matrix of the OCP QP, optionally with IPM barrier diagonal.

    HPIPM solves at each IPM iteration:
        [H + Σ   G^T] [Δz]     [−r_z ]
        [G       0  ] [Δλ]  =  [−r_λ ]

    where:
        H = blkdiag(Q,R, Q,R, ..., Q,R, Q_e)   (cost Hessian)
        G = [A_k  B_k  -I]                       (dynamics Jacobian)
        Σ = diag(μ_i/s_i)                        (barrier term from box constraints)

    Since Σ depends on the IPM iterate (not accessible from Python API),
    sigma provides a uniform scalar approximation: Σ ≈ sigma * I.
        sigma = 0   → equality-only KKT (lower bound on conditioning)
        sigma > 0   → approximate first IPM iteration (e.g. sigma = 1e-2)

    Returns (KKT_matrix, condition_number).
    """
    nz = (N + 1) * nx + N * nu
    nc = N * nx
    dim = nz + nc

    KKT = np.zeros((dim, dim))

    def x_idx(k):
        return k * (nx + nu)

    def u_idx(k):
        return k * (nx + nu) + nx

    for k in range(N):
        ix = x_idx(k)
        iu = u_idx(k)
        KKT[ix:ix+nx, ix:ix+nx] = Q + sigma * np.eye(nx)
        KKT[iu:iu+nu, iu:iu+nu] = R + sigma * np.eye(nu)

    ix_N = x_idx(N)
    KKT[ix_N:ix_N+nx, ix_N:ix_N+nx] = Q_e + sigma * np.eye(nx)

    for k in range(N):
        row = nz + k * nx
        ix_k = x_idx(k)
        iu_k = u_idx(k)
        ix_k1 = x_idx(k + 1)

        KKT[row:row+nx, ix_k:ix_k+nx] = A_list[k]
        KKT[ix_k:ix_k+nx, row:row+nx] = A_list[k].T

        KKT[row:row+nx, iu_k:iu_k+nu] = Bu_list[k]
        KKT[iu_k:iu_k+nu, row:row+nx] = Bu_list[k].T

        KKT[row:row+nx, ix_k1:ix_k1+nx] = -np.eye(nx)
        KKT[ix_k1:ix_k1+nx, row:row+nx] = -np.eye(nx)

    svs = np.linalg.svd(KKT, compute_uv=False)
    cond = svs[0] / svs[svs > 1e-15][-1] if np.any(svs > 1e-15) else np.inf

    return KKT, cond


def export_esa_mpc_model():
    """
    ESA MPC lateral control model (5 states, 1 control).

    When USE_ZOH=True  (DISCRETE):
        Parameters p = [A_d_flat(25), Bu_d_flat(5), Bd_d(5)]  (total 35)
        Dynamics: x_{k+1} = A_d @ x_k + Bu_d @ u_k + Bd_d

    When USE_ZOH=False (IRK continuous):
        Parameters p = [vx, kappa_ref, slope_r, alpha_r_bar, Fyr_bar,
                        mass, lf, lr, Iz]  (total 9)
        Dynamics: xdot = f_expl(x, u, p)
    """
    model_name = "esa_mpc_ocp_v2"
    nx = NX
    nu = NU

    beta = ca.SX.sym("beta")
    yaw_rate = ca.SX.sym("yaw_rate")
    delta_theta = ca.SX.sym("delta_theta")
    lat_error = ca.SX.sym("lat_error")
    Fyf_n = ca.SX.sym("Fyf_n")
    x = ca.vertcat(beta, yaw_rate, delta_theta, lat_error, Fyf_n)

    dFyf_n = ca.SX.sym("dFyf_n")
    u = ca.vertcat(dFyf_n)

    model = AcadosModel()

    if USE_ZOH:
        A_d_flat = ca.SX.sym("A_d", nx * nx)
        Bu_d_flat = ca.SX.sym("Bu_d", nx * nu)
        Bd_d = ca.SX.sym("Bd_d", nx)
        p = ca.vertcat(A_d_flat, Bu_d_flat, Bd_d)

        A_d = ca.reshape(A_d_flat, nx, nx)
        Bu_d = ca.reshape(Bu_d_flat, nx, nu)

        model.disc_dyn_expr = A_d @ x + Bu_d @ u + Bd_d
    else:
        vx = ca.SX.sym("vx")
        kappa_ref = ca.SX.sym("kappa_ref")
        slope_r = ca.SX.sym("slope_r")
        alpha_r_bar = ca.SX.sym("alpha_r_bar")
        Fyr_bar = ca.SX.sym("Fyr_bar")
        mass = ca.SX.sym("mass")
        lf = ca.SX.sym("lf")
        lr = ca.SX.sym("lr")
        Iz = ca.SX.sym("Iz")
        p = ca.vertcat(vx, kappa_ref, slope_r, alpha_r_bar, Fyr_bar,
                       mass, lf, lr, Iz)

        Sf = FYF_SCALE
        Sd = DF_SCALE
        d_rear = slope_r * alpha_r_bar + Fyr_bar

        f_expl = ca.vertcat(
            -slope_r / (mass * vx) * beta
            + (slope_r * lr / (mass * vx**2) - 1) * yaw_rate
            + Sf / (mass * vx) * Fyf_n
            + d_rear / (mass * vx),

            slope_r * lr / Iz * beta
            - slope_r * lr**2 / (Iz * vx) * yaw_rate
            + Sf * lf / Iz * Fyf_n
            - d_rear * lr / Iz,

            yaw_rate - vx * kappa_ref,

            vx * beta + vx * delta_theta,

            Sd / Sf * dFyf_n,
        )

        beta_dot = ca.SX.sym("beta_dot")
        yaw_rate_dot = ca.SX.sym("yaw_rate_dot")
        delta_theta_dot = ca.SX.sym("delta_theta_dot")
        lat_error_dot = ca.SX.sym("lat_error_dot")
        Fyf_n_dot = ca.SX.sym("Fyf_n_dot")
        xdot = ca.vertcat(beta_dot, yaw_rate_dot, delta_theta_dot,
                           lat_error_dot, Fyf_n_dot)

        model.f_expl_expr = f_expl
        model.f_impl_expr = xdot - f_expl
        model.xdot = xdot

    model.x = x
    model.u = u
    model.p = p
    model.name = model_name

    return model


def output_debug_info_ocp(ocp):
    logger.debug('[Size of the Problem............]')
    logger.debug('state dimension of the problem: %d', ocp.dims.nx)
    logger.debug('control dimension of the problem: %d', ocp.dims.nu)
    logger.debug('dimension of the parameters: %d', ocp.dims.np)
    logger.debug('dimension of the lagrange term: %d', ocp.dims.ny)
    logger.debug('number of state bounds: %d', ocp.dims.nbx)
    logger.debug('number of control bounds: %d', ocp.dims.nbu)
    logger.debug('number of nonlinear constraints: %d', ocp.dims.nh)
    logger.debug('number of soft nonlinear constraints: %d', ocp.dims.nsh)
    logger.debug('total number of slacks: %d', ocp.dims.ns)
    logger.debug('cost type: %s', ocp.cost.cost_type)
    logger.debug('default coefficient for objectives: \n %s',
                 ocp.cost.W.__str__())
    logger.debug('init parameters: %s', ocp.model.p.__str__())

    logger.debug('[Solver general settings.............]')
    logger.debug('Stages numbers: %d', ocp.dims.N)
    logger.debug('horizon of the problem: %d', ocp.solver_options.tf)
    logger.debug('step size:%f', ocp.solver_options.tf/ocp.dims.N)

    logger.debug('qp solver type:%s', ocp.solver_options.qp_solver)
    logger.debug('nlp solver type:%s', ocp.solver_options.nlp_solver_type)
    logger.debug('hessian_approx method:%s', ocp.solver_options.hessian_approx)
    logger.debug('integrator_type:%s', ocp.solver_options.integrator_type)
    if ocp.solver_options.integrator_type != "DISCRETE":
        logger.debug('sim_method_num_stages:%d',
                     ocp.solver_options.sim_method_num_stages)
        logger.debug('sim_method_num_steps:%d',
                     ocp.solver_options.sim_method_num_steps)
    logger.debug('print_level:%d', ocp.solver_options.print_level)
    logger.debug('tollerance:%f', ocp.solver_options.tol)

    logger.debug('init state:%s', ocp.constraints.x0.__str__())


def safe_mkdir_recursive(directory, overwrite=False):
    if not os.path.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as exc:
            if exc.errno == errno.EEXIST and os.path.isdir(directory):
                pass
            else:
                raise
    else:
        if overwrite:
            try:
                shutil.rmtree(directory)
            except:
                print("Error while removing directory {}".format(directory))


def compute_delta_C(vx, lf=VEHICLE_LF):
    """
    Row of the linear δ constraint for a given stage:
      δ_lin = β + (lf/vx)*ẏ − (FYF_SCALE/CF_FIT)*Fyf_n
    The lf/vx term depends on the stage vx, so C must be set per stage at solve time.
    """
    return np.array([[1.0, lf / vx, 0.0, 0.0, -FYF_SCALE / CF_FIT]])


def compute_alpha_r_C(vx, lr=VEHICLE_LR):
    """
    Row of the linear rear slip angle constraint for a given stage:
      α_r = β − (lr/vx)*ẏ
    """
    return np.array([[1.0, -lr / vx, 0.0, 0.0, 0.0]])


def compute_general_C(vx, lf=VEHICLE_LF, lr=VEHICLE_LR):
    """Stacked general constraint matrix, rows [δ, α_r] (shape (NG, nx))."""
    return np.vstack([compute_delta_C(vx, lf), compute_alpha_r_C(vx, lr)])


# LINEAR_LS residual layout (unchanged dimension):
#   stage rows:    [β, yaw_rate, Δθ, lat_error, 5th row, dFyf_n]
#   terminal rows: [β, yaw_rate, Δθ, lat_error, 5th row]
# The 5th row is δ_lin (switch ON) or Fyf_n identity (switch OFF).
NY = NX + NU
NY_E = NX


def fyf_slot_weight():
    """Weight of the shared 5th W diagonal slot (δ_lin or Fyf_n)."""
    return W_DELTA_LIN if USE_DELTA_LIN_COST else W_FYF_N


def delta_cost_row(vx, lf=VEHICLE_LF):
    """Coefficient row of δ_lin; identical to the δ constraint row."""
    return compute_delta_C(vx, lf).ravel()


def build_cost_Vx(vx, lf=VEHICLE_LF, use_delta_row=None):
    """Stage Vx (NY, NX): identity; row IDX_FYF = δ_lin when the switch is on."""
    if use_delta_row is None:
        use_delta_row = USE_DELTA_LIN_COST
    Vx = np.zeros((NY, NX))
    Vx[:NX, :NX] = np.eye(NX)
    if use_delta_row:
        Vx[IDX_FYF, :] = delta_cost_row(vx, lf)
    return Vx


def build_cost_Vx_e(vx, lf=VEHICLE_LF, use_delta_row=None):
    """Terminal Vx_e (NX, NX): identity; row IDX_FYF = δ_lin when switch is on."""
    if use_delta_row is None:
        use_delta_row = USE_DELTA_LIN_COST
    Vx_e = np.eye(NX)
    if use_delta_row:
        Vx_e[IDX_FYF, :] = delta_cost_row(vx, lf)
    return Vx_e


def effective_state_cost(vx, lf=VEHICLE_LF, use_delta_row=None):
    """State Hessian of the stage cost: Q_eff = Vxᵀ W Vx."""
    if use_delta_row is None:
        use_delta_row = USE_DELTA_LIN_COST
    if not use_delta_row:
        return np.diag([W_BETA, W_YAW_RATE, W_HEADING_ERROR,
                        W_LATERAL_ERROR, W_FYF_N])
    Q = np.diag([W_BETA, W_YAW_RATE, W_HEADING_ERROR, W_LATERAL_ERROR, 0.0])
    c = delta_cost_row(vx, lf)
    return Q + W_DELTA_LIN * np.outer(c, c)


def set_acados_model(stage_n, tf, time_steps=None):
    """
    time_steps: optional array of length stage_n specifying per-stage dt.
                If None, uniform dt = tf/stage_n is used.
                If provided, tf is ignored and computed from sum(time_steps).
    """
    os.chdir(os.path.dirname(os.path.realpath(__file__)))
    acados_models_dir = "./acados_models"
    safe_mkdir_recursive(os.path.join(os.getcwd(), acados_models_dir))
    acados_source_path = os.environ["ACADOS_SOURCE_DIR"]
    sys.path.insert(0, acados_source_path)

    if time_steps is not None:
        time_steps = np.array(time_steps, dtype=float)
        assert len(time_steps) == stage_n
        tf = float(np.sum(time_steps))

    ocp = AcadosOcp()
    model = export_esa_mpc_model()
    ocp.model = model

    nx = model.x.size()[0]   # 5
    nu = model.u.size()[0]   # 1
    ny = nx + nu             # 6: [x(5); dFyf_n(1)]
    ny_e = nx                # 5

    ocp.dims.N = stage_n

    # cost: LINEAR_LS  y = Vx*x + Vu*u,  cost = 0.5*||y - yref||_W
    #   5th residual row: δ_lin (USE_DELTA_LIN_COST=True)
    #                     Fyf_n (USE_DELTA_LIN_COST=False)
    #   stage rows:    [β, yaw_rate, Δθ, lat_error, 5th row, dFyf_n]
    #   terminal rows: [β, yaw_rate, Δθ, lat_error, 5th row]
    # W is constant and diagonal; only Vx changes per stage when the δ_lin
    # cost is active (vx / lf vary).
    ocp.cost.cost_type = "LINEAR_LS"
    ocp.cost.cost_type_e = "LINEAR_LS"

    Vx = build_cost_Vx(VX_NOMINAL)       # placeholder, per-stage in run_single_solve
    Vu = np.zeros((ny, nu))
    Vu[nx, 0] = 1.0

    W = np.diag([W_BETA, W_YAW_RATE, W_HEADING_ERROR, W_LATERAL_ERROR,
                 fyf_slot_weight(), W_DFYF_N])
    W_e = np.diag([W_BETA, W_YAW_RATE, W_HEADING_ERROR, W_LATERAL_ERROR,
                   fyf_slot_weight()])
    Vx_e = build_cost_Vx_e(VX_NOMINAL)   # placeholder, per-stage in run_single_solve

    ocp.cost.W_0 = W
    ocp.cost.Vx_0 = Vx
    ocp.cost.Vu_0 = Vu
    ocp.cost.yref_0 = np.zeros(ny)

    ocp.cost.W = W
    ocp.cost.Vx = Vx
    ocp.cost.Vu = Vu
    ocp.cost.yref = np.zeros(ny)

    ocp.cost.W_e = W_e
    ocp.cost.Vx_e = Vx_e
    ocp.cost.yref_e = np.zeros(ny_e)

    # ------------------------------------------------------------------
    # Initial state x0 fixing (required by solve_for_x0)
    #   solve_for_x0 calls set(0, "lbx", x0) internally, so idxbx_0 must
    #   cover all nx states.
    # ------------------------------------------------------------------
    ocp.constraints.idxbx_0 = np.arange(nx)
    ocp.constraints.lbx_0   = np.zeros(nx)   # placeholder, overwritten at solve time
    ocp.constraints.ubx_0   = np.zeros(nx)

    # ------------------------------------------------------------------
    # Constraint 1: Front wheel angle (linear path constraint)
    #   δ_lin = β + (lf/vx_nom)*ẏ − (FYF_SCALE/CF_FIT)*Fyf_n ∈ [DELTA_MIN, DELTA_MAX]
    #   C*x + D*u ∈ [lg, ug]
    #   C built here with vx_nom as a placeholder; run_single_solve overwrites
    #   it per stage with the stage vx (see compute_general_C).
    # Constraint 6: Rear slip angle (row 1 of the same C)
    #   α_r = β − (lr/vx)*ẏ ∈ [ALPHA_R_MIN, ALPHA_R_MAX], soft
    # ------------------------------------------------------------------
    C_gen = compute_general_C(VX_NOMINAL)
    D_gen = np.zeros((NG, nu))
    lg_gen = np.array([DELTA_MIN, ALPHA_R_MIN])
    ug_gen = np.array([DELTA_MAX, ALPHA_R_MAX])
    # Intermediate stages (1 .. N-1)
    ocp.constraints.C = C_gen
    ocp.constraints.D = D_gen
    ocp.constraints.lg = lg_gen
    ocp.constraints.ug = ug_gen
    ocp.constraints.idxsg = np.arange(NG)
    ocp.constraints.lsg   = np.zeros(NG)
    ocp.constraints.usg   = np.zeros(NG)
    # Terminal stage N (no control column)
    ocp.constraints.C_e = C_gen
    ocp.constraints.lg_e = lg_gen
    ocp.constraints.ug_e = ug_gen
    ocp.constraints.idxsg_e = np.arange(NG)
    ocp.constraints.lsg_e   = np.zeros(NG)
    ocp.constraints.usg_e   = np.zeros(NG)

    # ------------------------------------------------------------------
    # Constraint 2: Control box (hard) — dFyf_n ∈ [lower, upper]
    # ------------------------------------------------------------------
    ocp.constraints.lbu = np.array([DFYF_N_LOWER])
    ocp.constraints.ubu = np.array([DFYF_N_UPPER])
    ocp.constraints.idxbu = np.array([0])

    # ------------------------------------------------------------------
    # Constraint 3: Soft lateral error box
    #   lat_error ∈ [LATERAL_ERROR_LOWER - sl, LATERAL_ERROR_UPPER + su]
    #   Hard bound + softened via slack variable s
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Constraint 4: Soft yaw rate box
    #   yaw_rate ∈ [YAW_RATE_LOWER - sl, YAW_RATE_UPPER + su]
    #   Shares lbx/ubx with constraint 3
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Constraint 5: Soft front lateral force box
    #   Fyf_n ∈ [FYF_N_LOWER - sl, FYF_N_UPPER + su]
    #   Box order: [lat_error, yaw_rate, Fyf_n]
    # ------------------------------------------------------------------
    ns = 5   # lat_error / yaw_rate / Fyf_n box slacks + delta / alpha_r general slacks
    # Intermediate stages
    ocp.constraints.lbx   = np.array([LATERAL_ERROR_LOWER, YAW_RATE_LOWER, FYF_N_LOWER])
    ocp.constraints.ubx   = np.array([LATERAL_ERROR_UPPER, YAW_RATE_UPPER, FYF_N_UPPER])
    ocp.constraints.idxbx = np.array([IDX_LATERAL_ERROR, IDX_YAW_RATE, IDX_FYF])
    ocp.constraints.idxsbx = np.array([0, 1, 2])
    ocp.constraints.lsbx  = np.zeros(3)
    ocp.constraints.usbx  = np.zeros(3)
    # Terminal stage
    ocp.constraints.lbx_e   = np.array([LATERAL_ERROR_LOWER, YAW_RATE_LOWER, FYF_N_LOWER])
    ocp.constraints.ubx_e   = np.array([LATERAL_ERROR_UPPER, YAW_RATE_UPPER, FYF_N_UPPER])
    ocp.constraints.idxbx_e = np.array([IDX_LATERAL_ERROR, IDX_YAW_RATE, IDX_FYF])
    ocp.constraints.idxsbx_e = np.array([0, 1, 2])
    ocp.constraints.lsbx_e  = np.zeros(3)
    ocp.constraints.usbx_e  = np.zeros(3)

    # Slack costs: L(s) = Zl/Zu * s^2 + zl/zu * s
    # stage 0: only general constraint slacks (nsg=NG), no box slack (idxbx_0 fixes x0)
    sg_L2 = np.array([W_SLACK_DELTA_L2, W_SLACK_ALPHA_R_L2])
    sg_L1 = np.array([W_SLACK_DELTA_L1, W_SLACK_ALPHA_R_L1])
    ocp.cost.Zl_0 = sg_L2.copy()
    ocp.cost.Zu_0 = sg_L2.copy()
    ocp.cost.zl_0 = sg_L1.copy()
    ocp.cost.zu_0 = sg_L1.copy()
    # order: [sbx (lat_error), sbx (yaw_rate), sbx (Fyf_n), sg (delta), sg (alpha_r)]
    slack_L2 = np.array([W_SLACK_LAT_L2, W_SLACK_YAW_RATE_L2, W_SLACK_FYF_L2, *sg_L2])
    slack_L1 = np.array([W_SLACK_LAT_L1, W_SLACK_YAW_RATE_L1, W_SLACK_FYF_L1, *sg_L1])
    ocp.cost.Zl = slack_L2.copy()
    ocp.cost.Zu = slack_L2.copy()
    ocp.cost.zl = slack_L1.copy()
    ocp.cost.zu = slack_L1.copy()
    ocp.cost.Zl_e = slack_L2.copy()
    ocp.cost.Zu_e = slack_L2.copy()
    ocp.cost.zl_e = slack_L1.copy()
    ocp.cost.zu_e = slack_L1.copy()

    default_phys = np.array([
        VX_NOMINAL, KAPPA_REF_NOMINAL,
        SLOPE_R_NOMINAL, ALPHA_R_BAR_NOMINAL, FYR_BAR_NOMINAL,
        VEHICLE_MASS, VEHICLE_LF, VEHICLE_LR, VEHICLE_IZ
    ])

    default_dt = tf / stage_n
    if USE_ZOH:
        ocp.parameter_values = discretize_stage(default_phys, default_dt)
    else:
        ocp.parameter_values = default_phys

    # solver settings
    # ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver = "FULL_CONDENSING_HPIPM"
    ocp.solver_options.nlp_solver_type = "SQP_RTI"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    if USE_ZOH:
        ocp.solver_options.integrator_type = "DISCRETE"
    else:
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.sim_method_num_stages = 4 # runge-kutta, 4 stages is for 4th order accuracy
        ocp.solver_options.sim_method_num_steps = 14

        # ocp.solver_options.integrator_type = "IRK"
        # ocp.solver_options.sim_method_num_stages = 2 # gauss-legendre, 2 stages is for 4th order accuracy
        # ocp.solver_options.sim_method_num_steps = 1
    ocp.solver_options.print_level = 0
    ocp.solver_options.tol = 1e-6
    ocp.solver_options.tf = tf
    # ocp.solver_options.hpipm_mode = "BALANCE"
    ocp.solver_options.hpipm_mode = "SPEED_ABS"
    # ocp.solver_options.qp_solver_iter_max = 100   # HPIPM max IPM iterations (acados default 50)
    ocp.solver_options.qp_solver_warm_start = 1
    ocp.solver_options.nlp_solver_warm_start_first_qp = True
    # ocp.solver_options.nlp_solver_ext_qp_res = 1
    ocp.solver_options.N_horizon = stage_n
    ocp.solver_options.qp_solver_cond_N = stage_n
    if time_steps is not None:
        ocp.solver_options.time_steps = time_steps

    output_debug_info_ocp(ocp)
    json_file = os.path.join("./" + model.name + "_acados_ocp.json")
    acados_solver = AcadosOcpSolver(ocp, json_file=json_file)

    sim_solver = None
    if not USE_ZOH:
        sim_solver = AcadosSimSolver(ocp, json_file=json_file)
    return acados_solver, sim_solver

def get_lat_error_bounds(N, time_steps):
    """
    Return per-stage lat_error bounds that change every second.

    Bound schedule (example, modify as needed):
      t ∈ [0,   1) s  →  [-2.0,  2.0] m
      t ∈ [1,   2) s  →  [-3.0,  3.0] m
      t ∈ [2,   3) s  →  [-4.0,  4.0] m
      t ∈ [3,   4) s  →  [-5.0,  5.0] m
      t ∈ [4, inf) s  →  [-5.0,  5.0] m  (max range)

    Returns:
        lb_list: list of length N+1, each entry is np.array([lower_bound])
        ub_list: list of length N+1, each entry is np.array([upper_bound])

    Note:
        Stage 0 uses idxbx_0 (full x0 fix via solve_for_x0). Do **not** call
        constraints_set(0, "lbx", ...) with these 1-D vectors — only use
        stages i = 1 .. N.
    """
    # Cumulative time at each stage node 0..N
    t_nodes = np.concatenate([[0.0], np.cumsum(time_steps)])

    # Bound schedule: list of (t_start, lb, ub)
    schedule = [
        (0.0, 0.0,  3.5),
        (1.0, 2.5,  3.5),
        (2.0, 2.5,  4.0),
        (3.0, 2.5,  5.0),
        (4.0, 2.5,  5.0),
    ]

    # schedule = [
    #     (0.0, 0.0,  1.0),
    #     (1.0, -4,  -2.5),
    #     (2.0, -5,  -2.5),
    #     (3.0, -5,  -2.5),
    #     (4.0, -5,  -2.5),
    # ]

    def lookup(t):
        lb, ub = schedule[-1][1], schedule[-1][2]
        for (t_start, lo, hi) in reversed(schedule):
            if t >= t_start:
                lb, ub = lo, hi
                break
        return lb, ub

    lb_list, ub_list = [], []
    for k in range(N + 1):
        lb, ub = lookup(t_nodes[k])
        lb_list.append(np.array([lb]))
        ub_list.append(np.array([ub]))

    return lb_list, ub_list


def get_reference(N):
    """Generate reference trajectory for the 5-state ESA MPC model.
    y_ref: [beta, yaw_rate, delta_theta, lat_error, 5th row, dFyf_n]
    y_ref_e: [beta, yaw_rate, delta_theta, lat_error, 5th row]
    (the 5th row is the δ_lin reference when USE_DELTA_LIN_COST=True,
     otherwise the Fyf reference; both are normally 0)
    """
    ny = NX + NU
    y_ref = []
    for i in range(N):
        ref = np.zeros(ny)
        if i < N * 0.2:
            ref[IDX_LATERAL_ERROR] = 3.0
        elif i < N * 0.6:
            ref[IDX_LATERAL_ERROR] = 3.0
        else:
            ref[IDX_LATERAL_ERROR] = 3.0
        y_ref.append(ref)

    y_ref_e = np.zeros(NX)
    y_ref_e[IDX_LATERAL_ERROR] = 3.0
    return y_ref, y_ref_e

def print_qp_diagnostics(acados_solver, N):
    """
    Print QP diagnostic information after a solve call.

    Uses:
      - acados_solver.qp_diagnostics('FULL_HESSIAN')      : per-stage H=blkdiag(R,Q) eigenvalues
      - acados_solver.qp_diagnostics('PROJECTED_HESSIAN') : Riccati projected H + P matrices
      - acados_solver.get_hessian_block(i)                : [[R, S^T],[S, Q]] at stage i
      - acados_solver.get_from_qp_in(i, field)            : A,B,b,Q,R,S,P,K,Lr,...
    """

    def _print_mat(label, M):
        """Pretty-print a numpy matrix with fixed indentation."""
        if M.size == 0:
            print(f"    {label} shape={M.shape} (empty)")
            return
        s = np.array2string(
            M, precision=4, suppress_small=True, max_line_width=120, floatmode="fixed"
        )
        print(f"    {label} shape={M.shape}:")
        for line in s.split("\n"):
            print(f"        {line}")

    np.set_printoptions(precision=4, linewidth=140, suppress=True)
    print("=" * 65)
    print("QP DIAGNOSTICS")
    print("=" * 65)

    # 1. Full Hessian diagnostics (H = blkdiag(R,Q) at each stage)
    diag_full = acados_solver.qp_diagnostics('FULL_HESSIAN')
    print(f"\n[1] Full Hessian H = blkdiag(R,Q):")
    print(f"    min_eig_global = {diag_full['min_eigv_global']:.3e}")
    print(f"    max_eig_global = {diag_full['max_eigv_global']:.3e}")
    print(f"    cond_global    = {diag_full['condition_number_global']:.3e}  "
          f"(log10 = {np.log10(max(diag_full['condition_number_global'], 1e-30)):.1f})")
    cond_stages = np.array(diag_full['condition_number_stage'])
    print(f"    worst stage cond: {np.max(cond_stages):.3e} at stage {np.argmax(cond_stages)}")

    # 2. Projected Hessian diagnostics (Riccati R_ric + B^T P B per stage)
    try:
        diag_proj = acados_solver.qp_diagnostics('PROJECTED_HESSIAN')
        print(f"\n[2] Projected Hessian (Riccati R_ric + B^T*P*B):")
        print(f"    min_eig_global    = {diag_proj['min_eigv_global']:.3e}")
        print(f"    max_eig_global    = {diag_proj['max_eigv_global']:.3e}")
        print(f"    cond_global       = {diag_proj['condition_number_global']:.3e}  "
              f"(log10 = {np.log10(max(diag_proj['condition_number_global'], 1e-30)):.1f})")
        print(f"    min_eig_P_global  = {diag_proj['min_eigv_P_global']:.3e}")
        print(f"    min_abs_eig_P     = {diag_proj['min_abs_eigv_P_global']:.3e}")
    except Exception as e:
        print(f"\n[2] Projected Hessian: not available ({e})")

    # 3. Per-stage QP matrices at stages 0 and N//2
    for stage in range(0, N+1, 10):
        print(f"\n[3] QP matrices at stage {stage}:")
        try:
            Q_k = acados_solver.get_from_qp_in(stage, "Q")
            R_k = acados_solver.get_from_qp_in(stage, "R")
            S_k = acados_solver.get_from_qp_in(stage, "S")
            H_k = acados_solver.get_hessian_block(stage)
            eigs_H = np.linalg.eigvalsh(H_k)
            cond_H = np.max(np.abs(eigs_H)) / max(np.min(np.abs(eigs_H)), 1e-30)
            _print_mat("Q", Q_k)
            _print_mat("R", R_k)
            _print_mat("S", S_k)
            _print_mat("H (HPIPM [[R,S],[S^T,Q]])", H_k)
            print(f"    Q  diag = {np.diag(Q_k)}")
            print(f"    R  diag = {np.diag(R_k)}")
            print(f"    H  eigs = {eigs_H}  cond = {cond_H:.3e}")
        except Exception as e:
            print(f"    Q/R/H not available: {e}")

        if stage < N:
            try:
                A_k = acados_solver.get_from_qp_in(stage, "A")
                B_k = acados_solver.get_from_qp_in(stage, "B")
                b_k = acados_solver.get_from_qp_in(stage, "b")
                eigs_A = np.linalg.eigvals(A_k)
                _print_mat("A", A_k)
                _print_mat("B", B_k)
                _print_mat("b", b_k.reshape(-1, 1) if b_k.ndim == 1 else b_k)
                print(f"    A  eigs = {np.abs(eigs_A)}  (|λ|)")
            except Exception as e:
                print(f"    A/B/b not available: {e}")

        try:
            P_k = acados_solver.get_from_qp_in(stage, "P")
            eigs_P = np.linalg.eigvalsh(P_k)
            cond_P = np.max(np.abs(eigs_P)) / max(np.min(np.abs(eigs_P)), 1e-30)
            _print_mat("P (Riccati)", P_k)
            print(f"    P  eigs = {eigs_P}  cond = {cond_P:.3e}")
        except Exception as e:
            print(f"    P not available at stage {stage}: {e}")

        try:
            K_k = acados_solver.get_from_qp_in(stage, "K")
            Lr_k = acados_solver.get_from_qp_in(stage, "Lr")
            _print_mat("K (Riccati gain)", K_k)
            _print_mat("Lr (Cholesky factor of R_ric)", Lr_k)
        except Exception as e:
            print(f"    K/Lr not available at stage {stage}: {e}")

    print("=" * 65)


def plot_acados_results(
    x,
    u,
    N,
    tf,
    y_ref=None,
    y_ref_e=None,
    time_steps=None,
    lat_lb_list=None,
    lat_ub_list=None,
    yaw_rate_lb_list=None,
    yaw_rate_ub_list=None,
    fyf_lb_list=None,
    fyf_ub_list=None,
    dfyf_lb_list=None,
    dfyf_ub_list=None,
    plot_delta_figure=True,
    x0=None,
    delta_min_list=None,
    delta_max_list=None,
    ws_x=None,
    ws_u=None,
    vx_list=None,
    delta_C_list=None,
    delta_D_list=None,
    alpha_r_min_list=None,
    alpha_r_max_list=None,
):
    """
    Plot the results from Acados solver for the 5-state ESA MPC model.

    Args:
        x: array (N+1, 5)  — optimal state trajectory
        u: array (N, 1)    — optimal control trajectory
        N: Number of control intervals
        tf: Final time
        y_ref: list of (N,) refs, each shape (NX + NU,) = (6,)
        y_ref_e: terminal ref shape (NX,) = (5,)
        time_steps: optional per-stage dt array (length N) for non-uniform grids
        lat_lb_list, lat_ub_list: optional list length N+1 of 1-D arrays; lat_error
            bounds vs node time (step plot, same schedule as get_lat_error_bounds).
        yaw_rate_lb_list, yaw_rate_ub_list: optional list length N+1; yaw_rate
            soft bounds per stage (stage 0 value is only a placeholder).
        fyf_lb_list, fyf_ub_list: optional list length N+1; normalized Fyf_n
            soft bounds per stage (stage 0 value is only a placeholder).
        dfyf_lb_list, dfyf_ub_list: optional list length N; dFyf_n per-stage bounds.
        plot_delta_figure: if True, second figure: δ_lin vs DELTA_* (same linear form as ocp.constraints.C).
        x0: optional initial state (5,), plotted as marker on each state subplot.
        delta_min_list, delta_max_list: optional list length N+1; δ constraint bounds per stage.
        ws_x: optional array (N+1, 5) — warm-start states (plotted for comparison).
        ws_u: optional array (N, 1)   — warm-start controls (plotted for comparison).
        vx_list: optional array/list (N+1,) — longitudinal velocity per node for lateral accel plot.
        delta_C_list, delta_D_list: optional list length N+1 of the C / D matrices read back
            from the solver (get_delta_CD_from_solver); δ = C[0]·x + D[0]·u is plotted as
            the value the solver actually constrains. If C has a second row, α_r = C[1]·x
            is plotted the same way.
        alpha_r_min_list, alpha_r_max_list: optional list length N+1 (rad) for the α_r band;
            None -> ALPHA_R_MIN / ALPHA_R_MAX.
    """
    x = np.array(x)
    u = np.array(u)
    if time_steps is not None:
        t_x = np.concatenate([[0.0], np.cumsum(time_steps)])
        t_u = t_x[:-1]
    else:
        t_x = np.linspace(0, tf, N + 1)
        t_u = np.linspace(0, tf, N)

    has_ref = y_ref is not None and y_ref_e is not None
    if has_ref:
        yr = np.array(y_ref)
        yre = np.array(y_ref_e)

    has_lat_bounds = (
        lat_lb_list is not None
        and lat_ub_list is not None
        and len(lat_lb_list) == N + 1
        and len(lat_ub_list) == N + 1
    )
    if has_lat_bounds:
        lat_lb = np.array([float(np.asarray(lb).ravel()[0]) for lb in lat_lb_list])
        lat_ub = np.array([float(np.asarray(ub).ravel()[0]) for ub in lat_ub_list])

    has_yaw_rate_bounds = (
        yaw_rate_lb_list is not None
        and yaw_rate_ub_list is not None
        and len(yaw_rate_lb_list) == N + 1
        and len(yaw_rate_ub_list) == N + 1
    )
    if has_yaw_rate_bounds:
        yaw_rate_lb = np.array(yaw_rate_lb_list, dtype=float)
        yaw_rate_ub = np.array(yaw_rate_ub_list, dtype=float)

    has_fyf_bounds = (
        fyf_lb_list is not None
        and fyf_ub_list is not None
        and len(fyf_lb_list) == N + 1
        and len(fyf_ub_list) == N + 1
    )
    if has_fyf_bounds:
        fyf_lb = np.array(fyf_lb_list, dtype=float)
        fyf_ub = np.array(fyf_ub_list, dtype=float)

    state_labels = [
        (IDX_BETA, "beta (rad)", "Sideslip Angle"),
        (IDX_YAW_RATE, "yaw_rate (rad/s)", "Yaw Rate"),
        (IDX_HEADING_ERROR, "delta_theta (rad)", "Heading Error"),
        (IDX_LATERAL_ERROR, "lat_error (m)", "Lateral Error"),
        (IDX_FYF, "Fyf_n (normalized)", "Front Lateral Force (x FYF_SCALE = N)"),
    ]

    fig, axes = plt.subplots(len(state_labels) + 1, 1, figsize=(12, 14), sharex=True)

    has_x0 = x0 is not None
    has_ws_x = ws_x is not None
    has_ws_u = ws_u is not None
    if has_ws_x:
        ws_x = np.array(ws_x)
    if has_ws_u:
        ws_u = np.array(ws_u)

    for ax, (idx, ylabel, title) in zip(axes, state_labels):
        ax.plot(t_x, x[:, idx], 'b-', linewidth=2, label=ylabel.split()[0])
        if has_ws_x:
            ax.plot(t_x, ws_x[:, idx], 'c--', linewidth=1.2, alpha=0.7, label='warm start')
        if has_ref:
            ref_vals = np.concatenate([yr[:, idx], [yre[idx]]])
            ax.step(t_x, ref_vals, 'm--', linewidth=1.2, where='post', label='ref')
        if idx == IDX_LATERAL_ERROR and has_lat_bounds:
            ax.step(t_x, lat_lb, 'g--', linewidth=1.2, where='post', label='lat lb')
            ax.step(t_x, lat_ub, 'r--', linewidth=1.2, where='post', label='lat ub')
        if idx == IDX_YAW_RATE and has_yaw_rate_bounds:
            ax.step(t_x, yaw_rate_lb, 'g--', linewidth=1.2, where='post', label='yaw_rate lb')
            ax.step(t_x, yaw_rate_ub, 'r--', linewidth=1.2, where='post', label='yaw_rate ub')
        if idx == IDX_FYF and has_fyf_bounds:
            ax.step(t_x, fyf_lb, 'g--', linewidth=1.2, where='post', label='Fyf lb')
            ax.step(t_x, fyf_ub, 'r--', linewidth=1.2, where='post', label='Fyf ub')
        if has_x0:
            ax.plot(0.0, x0[idx], 'r*', markersize=12, zorder=5, label='x0')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True)

    axes[-1].step(t_u, u[:, 0], 'b-', linewidth=2, where='post', label='dFyf_n')
    if has_ws_u:
        axes[-1].step(t_u, ws_u[:, 0], 'c--', linewidth=1.2, alpha=0.7, where='post', label='warm start')
    if has_ref:
        axes[-1].step(t_u, yr[:, -1], 'm--', linewidth=1.2, where='post', label='ref')
    has_dfyf_bounds = (
        dfyf_lb_list is not None
        and dfyf_ub_list is not None
        and len(dfyf_lb_list) == N
        and len(dfyf_ub_list) == N
    )
    if has_dfyf_bounds:
        dfyf_lb_arr = np.array([float(v) for v in dfyf_lb_list])
        dfyf_ub_arr = np.array([float(v) for v in dfyf_ub_list])
        axes[-1].step(t_u, dfyf_lb_arr, 'g--', linewidth=1.0, where='post', label='dFyf lb')
        axes[-1].step(t_u, dfyf_ub_arr, 'r--', linewidth=1.0, where='post', label='dFyf ub')
    if has_x0:
        axes[-1].plot(0.0, 0.0, 'r*', markersize=12, zorder=5, label='u0 (dFyf init)')
    axes[-1].set_xlabel('Time (s)')
    axes[-1].set_ylabel('dFyf_n (normalized)')
    axes[-1].set_title('Control: dFyf_n (x DF_SCALE = physical N/s)')
    axes[-1].legend()
    axes[-1].grid(True)

    plt.tight_layout()

    if plot_delta_figure:
        has_vx = vx_list is not None and len(vx_list) >= N + 1
        # rows: δ, α_r, (a_y, v_x if vx is given)
        n_rows = 4 if has_vx else 2
        fig2, axes2 = plt.subplots(n_rows, 1, figsize=(10, 4 * n_rows), sharex=True,
                                   squeeze=False)
        ax_d = axes2[0, 0]

        # Per-node lf/vx to match the per-stage C used by the solver
        if has_vx:
            lf_over_vx = VEHICLE_LF / np.array(vx_list[:N + 1], dtype=float)
        else:
            lf_over_vx = np.full(N + 1, VEHICLE_LF / VX_NOMINAL)
        delta_traj = (
            x[:, IDX_BETA]
            + lf_over_vx * x[:, IDX_YAW_RATE]
            - (FYF_SCALE / CF_FIT) * x[:, IDX_FYF]
        )
        has_delta_bounds = (
            delta_min_list is not None
            and delta_max_list is not None
            and len(delta_min_list) == N + 1
            and len(delta_max_list) == N + 1
        )
        d_lo = np.array([float(v) if abs(float(v)) <= 1.0 else np.nan for v in delta_min_list]) if has_delta_bounds else np.full(N + 1, DELTA_MIN)
        d_hi = np.array([float(v) if abs(float(v)) <= 1.0 else np.nan for v in delta_max_list]) if has_delta_bounds else np.full(N + 1, DELTA_MAX)
        ax_d.fill_between(
            t_x,
            d_lo,
            d_hi,
            alpha=0.15,
            color='gray',
            step='post',
            label='δ linear constraint band',
        )
        ax_d.plot(
            t_x,
            delta_traj,
            'b-',
            linewidth=2,
            label=r'$\delta_{\mathrm{lin}}$ = β + (lf/v$_x$)·ẏ − F$_{yf}$/C$_f$',
        )
        has_delta_CD = (
            delta_C_list is not None
            and delta_D_list is not None
            and len(delta_C_list) == N + 1
            and len(delta_D_list) == N + 1
        )
        if has_delta_CD:
            # value the solver actually constrains: row 0 of C·x + D·u (no u at stage N)
            delta_solver = np.zeros(N + 1)
            for k in range(N + 1):
                C_k = np.asarray(delta_C_list[k])
                D_k = np.asarray(delta_D_list[k])
                delta_solver[k] = C_k[0, :] @ x[k]
                if k < N and D_k.size:
                    delta_solver[k] += D_k[0, :] @ u[k]
            ax_d.plot(t_x, delta_solver, 'm-.', linewidth=1.8,
                      label=r'$\delta_{\mathrm{solver}}$ = C·x + D·u (from solver)')
            print(f"δ plot: max|δ_solver - δ_lin| = "
                  f"{np.max(np.abs(delta_solver - delta_traj)):.3e} rad")
        ax_d.step(t_x, d_lo, 'g--', linewidth=1.2, where='post',
                  label='DELTA_MIN')
        ax_d.step(t_x, d_hi, 'r--', linewidth=1.2, where='post',
                  label='DELTA_MAX')
        if has_x0:
            delta_x0 = (x0[IDX_BETA]
                        + lf_over_vx[0] * x0[IDX_YAW_RATE]
                        - (FYF_SCALE / CF_FIT) * x0[IDX_FYF])
            ax_d.plot(0.0, delta_x0, 'r*', markersize=12, zorder=5,
                      label=f'x0 δ={delta_x0:.4f}')
        ax_d.set_ylabel('δ (rad)')
        ax_d.set_title(
            r'$\delta_{\mathrm{lin}}$ = β + (lf/v$_x$)·ẏ − F$_{yf}$/C$_f$  (C$_f$=CF_FIT) vs bounds'
        )
        ax_d.legend(loc='best')
        ax_d.grid(True)

        # ---- rear slip angle α_r = β − (lr/vx)·ẏ ----
        ax_ar = axes2[1, 0]
        vx_ar = (np.array(vx_list[:N + 1], dtype=float) if has_vx
                 else np.full(N + 1, VX_NOMINAL))
        alpha_r_traj = x[:, IDX_BETA] - (VEHICLE_LR / vx_ar) * x[:, IDX_YAW_RATE]
        has_ar_bounds = (
            alpha_r_min_list is not None
            and alpha_r_max_list is not None
            and len(alpha_r_min_list) == N + 1
            and len(alpha_r_max_list) == N + 1
        )
        ar_lo = (np.array([float(v) if abs(float(v)) <= 1.0 else np.nan for v in alpha_r_min_list])
                 if has_ar_bounds else np.full(N + 1, ALPHA_R_MIN))
        ar_hi = (np.array([float(v) if abs(float(v)) <= 1.0 else np.nan for v in alpha_r_max_list])
                 if has_ar_bounds else np.full(N + 1, ALPHA_R_MAX))
        ax_ar.fill_between(t_x, ar_lo, ar_hi, alpha=0.15, color='gray', step='post',
                           label=r'$\alpha_r$ constraint band')
        ax_ar.plot(t_x, alpha_r_traj, 'b-', linewidth=2,
                   label=r'$\alpha_r$ = β − (lr/v$_x$)·ẏ  (VEHICLE_LR)')
        if has_delta_CD and np.asarray(delta_C_list[0]).shape[0] > 1:
            alpha_r_solver = np.array([np.asarray(delta_C_list[k])[1, :] @ x[k]
                                       + (np.asarray(delta_D_list[k])[1, :] @ u[k]
                                          if k < N and np.asarray(delta_D_list[k]).size else 0.0)
                                       for k in range(N + 1)])
            ax_ar.plot(t_x, alpha_r_solver, 'm-.', linewidth=1.8,
                       label=r'$\alpha_{r,\mathrm{solver}}$ = C[1]·x + D[1]·u (from solver)')
            print(f"α_r plot: max|α_r_solver - α_r_lin| = "
                  f"{np.max(np.abs(alpha_r_solver - alpha_r_traj)):.3e} rad")
        ax_ar.step(t_x, ar_lo, 'g--', linewidth=1.2, where='post', label='ALPHA_R_MIN')
        ax_ar.step(t_x, ar_hi, 'r--', linewidth=1.2, where='post', label='ALPHA_R_MAX')
        if has_x0:
            ar_x0 = x0[IDX_BETA] - (VEHICLE_LR / vx_ar[0]) * x0[IDX_YAW_RATE]
            ax_ar.plot(0.0, ar_x0, 'r*', markersize=12, zorder=5, label=f'x0 α_r={ar_x0:.4f}')
        ax_ar.set_ylabel(r'$\alpha_r$ (rad)')
        ax_ar.set_title(r'Rear slip angle $\alpha_r$ = β − (lr/v$_x$)·ẏ vs bounds')
        ax_ar.legend(loc='best')
        ax_ar.grid(True)

        if has_vx:
            ax_ay = axes2[2, 0]
            vx_arr = np.array(vx_list[:N + 1], dtype=float)
            dt_arr = np.diff(t_x)

            ay_kin = vx_arr * x[:, IDX_YAW_RATE]

            vy = vx_arr * x[:, IDX_BETA]
            ay_body = np.zeros(N + 1)
            ay_body[1:-1] = (vy[2:] - vy[:-2]) / (t_x[2:] - t_x[:-2])
            ay_body[0] = (vy[1] - vy[0]) / dt_arr[0] if dt_arr[0] > 0 else 0.0
            ay_body[-1] = (vy[-1] - vy[-2]) / dt_arr[-1] if dt_arr[-1] > 0 else 0.0
            ay_dyn = ay_body + ay_kin

            ax_ay.plot(t_x, ay_kin, 'b-', linewidth=2, label=r'kinematic $a_y = v_x \cdot \dot{\psi}$')
            ax_ay.plot(t_x, ay_dyn, 'r-', linewidth=2, label=r'dynamic $a_y = \ddot{y} + v_x \dot{\psi}$')
            if has_ws_x:
                ay_ws_kin = vx_arr * ws_x[:, IDX_YAW_RATE]
                vy_ws = vx_arr * ws_x[:, IDX_BETA]
                ay_ws_body = np.zeros(N + 1)
                ay_ws_body[1:-1] = (vy_ws[2:] - vy_ws[:-2]) / (t_x[2:] - t_x[:-2])
                ay_ws_body[0] = (vy_ws[1] - vy_ws[0]) / dt_arr[0] if dt_arr[0] > 0 else 0.0
                ay_ws_body[-1] = (vy_ws[-1] - vy_ws[-2]) / dt_arr[-1] if dt_arr[-1] > 0 else 0.0
                ax_ay.plot(t_x, ay_ws_kin, 'b--', linewidth=1.2, alpha=0.5, label='ws kinematic')
                ax_ay.plot(t_x, ay_ws_body + ay_ws_kin, 'r--', linewidth=1.2, alpha=0.5, label='ws dynamic')
            ax_ay.set_ylabel(r'$a_y$ (m/s²)')
            ax_ay.set_title('Lateral Acceleration (kinematic vs dynamic)')
            ax_ay.legend(loc='best')
            ax_ay.grid(True)

            ax_vx = axes2[3, 0]
            ax_vx.plot(t_x, vx_arr, 'b-', linewidth=2, label=r'$v_x$')
            ax_vx.set_xlabel('Time (s)')
            ax_vx.set_ylabel(r'$v_x$ (m/s)')
            ax_vx.set_title('Longitudinal Velocity')
            ax_vx.legend(loc='best')
            ax_vx.grid(True)
        else:
            axes2[-1, 0].set_xlabel('Time (s)')

        plt.tight_layout()


def visualize_in_cartesian(x, N, tf, vx_list, kappa_list, time_steps=None):
    """
    Visualize vehicle trajectory vs reference line in Cartesian coordinates.

    Args:
        x: array (N+1, 5) - states [beta, yaw_rate, delta_theta, lat_error, Fyf]
        N: Number of control intervals
        tf: Final time
        vx_list: longitudinal velocity per step (N+1,)
        kappa_list: reference curvature per step (N+1,)
        time_steps: optional per-stage dt array (length N) for non-uniform grids
    """
    x = np.array(x)
    if time_steps is None:
        time_steps = np.full(N, tf / N)

    ref_x = np.zeros(N + 1)
    ref_y = np.zeros(N + 1)
    ref_theta = np.zeros(N + 1)
    veh_x = np.zeros(N + 1)
    veh_y = np.zeros(N + 1)

    veh_y[0] = x[0, IDX_LATERAL_ERROR]
    veh_theta = ref_theta.copy()
    veh_theta[0] = x[0, IDX_HEADING_ERROR]

    for i in range(1, N + 1):
        vx = vx_list[i - 1]
        kr = kappa_list[i - 1]
        dt_i = time_steps[i - 1]

        ref_theta[i] = ref_theta[i - 1] + vx * kr * dt_i
        ref_x[i] = ref_x[i - 1] + vx * np.cos(ref_theta[i - 1]) * dt_i
        ref_y[i] = ref_y[i - 1] + vx * np.sin(ref_theta[i - 1]) * dt_i

        heading = ref_theta[i - 1] + x[i - 1, IDX_HEADING_ERROR]
        veh_x[i] = veh_x[i - 1] + vx * np.cos(heading) * dt_i
        veh_y[i] = veh_y[i - 1] + vx * np.sin(heading) * dt_i

    plt.figure(figsize=(12, 6))
    plt.plot(ref_x, ref_y, 'b-', label='Reference line', linewidth=2)
    plt.plot(veh_x, veh_y, 'r-', label='Vehicle trajectory', linewidth=2)
    plt.plot(ref_x[0], ref_y[0], 'bo', markersize=8, label='Ref start')
    plt.plot(veh_x[0], veh_y[0], 'ro', markersize=8, label='Veh start')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('Vehicle Trajectory vs Reference Line')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')


def print_qp_residual_report(acados_solver, N, qp_res, nlp_res):
    """
    Print a detailed residual report comparing QP/NLP residuals against
    HPIPM tolerances and NLP tolerances. Helps diagnose QP failures.

    HPIPM SPEED mode tolerances:
        res_g (stationarity) <= 1e-6
        res_b (equality)     <= 1e-8
        res_d (inequality)   <= 1e-8
        res_m (comp/mu)      <= 1e-8
    """
    print("\n" + "=" * 70)
    print("QP / NLP RESIDUAL REPORT")
    print("=" * 70)

    # Print full statistics table
    # SQP_RTI + ext_qp_res=1: rows = [iter, qp_stat, qp_iter,
    #   qp_res_stat, qp_res_eq, qp_res_ineq, qp_res_comp]
    try:
        stat = acados_solver.get_stats("statistics")
        n_rows, n_cols = stat.shape
        print(f"\nStatistics matrix: {n_rows} rows x {n_cols} cols")
        header = "iter  qp_stat  qp_iter"
        if n_rows > 6:
            header += "  qp_res_stat  qp_res_eq  qp_res_ineq  qp_res_comp"
        print(header)
        for j in range(n_cols):
            line = f"{int(stat[0, j]):4d}  {int(stat[1, j]):7d}  {int(stat[2, j]):7d}"
            if n_rows > 6:
                line += (f"  {stat[3, j]:11.3e}  {stat[4, j]:9.3e}  "
                         f"{stat[5, j]:11.3e}  {stat[6, j]:11.3e}")
            print(line)
    except Exception as e:
        print(f"  Could not read statistics: {e}")

    # HPIPM SPEED mode default tolerances
    hpipm_tol = {"stat": 1e-6, "eq": 1e-8, "ineq": 1e-8, "comp": 1e-8}
    # NLP tolerances (set by ocp.solver_options.tol = 1e-6)
    nlp_tol = {"stat": 1e-6, "eq": 1e-6, "ineq": 1e-6, "comp": 1e-6}

    if qp_res is not None:
        print("\n--- Last QP residuals vs HPIPM tolerances ---")
        print(f"  {'field':<12} {'QP residual':>12} {'HPIPM tol':>12} {'ratio':>10} {'status':>8}")
        for key in ["stat", "eq", "ineq", "comp"]:
            val = qp_res.get(key)
            tol = hpipm_tol[key]
            if val is not None:
                ratio = val / tol if tol > 0 else float('inf')
                ok = "OK" if val <= tol else "EXCEED"
                print(f"  {key:<12} {val:12.3e} {tol:12.3e} {ratio:10.1f}x   {ok:>8}")
            else:
                print(f"  {key:<12} {'N/A':>12}")

    if nlp_res is not None:
        print("\n--- Last NLP residuals vs NLP tolerances ---")
        print(f"  {'field':<12} {'NLP residual':>12} {'NLP tol':>12} {'ratio':>10} {'status':>8}")
        for key in ["stat", "eq", "ineq", "comp"]:
            val = nlp_res.get(key)
            tol = nlp_tol[key]
            if val is not None:
                ratio = val / tol if tol > 0 else float('inf')
                ok = "OK" if val <= tol else "EXCEED"
                print(f"  {key:<12} {val:12.3e} {tol:12.3e} {ratio:10.1f}x   {ok:>8}")
            else:
                print(f"  {key:<12} {'N/A':>12}")

    # Print QP solution status and iterate info
    print(f"\n--- Solver status ---")
    print(f"  NLP status:  {acados_solver.status}")
    try:
        print(f"  NLP iter:    {acados_solver.get_stats('nlp_iter')}")
    except Exception:
        pass

    # Print the solution at a few stages to check for NaN or wild values
    print(f"\n--- Solution spot check ---")
    for stage in range(N+1):
        try:
            x_k = acados_solver.get(stage, "x")
            has_nan = np.any(np.isnan(x_k))
            has_large = np.any(np.abs(x_k) > 1e6)
            flag = ""
            if has_nan:
                flag += " [NaN!]"
            if has_large:
                flag += " [LARGE!]"
            print(f"  x[{stage:3d}] = {x_k}{flag}")
        except Exception as e:
            print(f"  x[{stage:3d}] unavailable: {e}")
        if stage < N:
            try:
                u_k = acados_solver.get(stage, "u")
                print(f"  u[{stage:3d}] = {u_k}")
            except Exception:
                pass

    print("=" * 70 + "\n")


# acados return codes (acados/utils/types.h)
ACADOS_STATUS_NAMES = {
    -1: "UNKNOWN", 0: "SUCCESS", 1: "NAN_DETECTED", 2: "MAXITER",
    3: "MINSTEP", 4: "QP_FAILURE", 5: "READY", 6: "UNBOUNDED",
    7: "TIMEOUT", 8: "QPSCALING_BOUNDS_NOT_SATISFIED", 9: "INFEASIBLE",
}
# HPIPM exit tolerances, overwritten by acados after hpipm_mode is set
# (acados/dense_qp/dense_qp_hpipm.c: dense_qp_hpipm_opts_overwrite_mode_opts)
HPIPM_TOL = {"stat": 1e-6, "eq": 1e-8, "ineq": 1e-8, "comp": 1e-8}


def get_delta_CD_from_solver(acados_solver, N):
    """
    Read the general linear constraint matrices C_k, D_k (δ constraint, lg <= C·x + D·u <= ug)
    from the QP of the last solve. Returns (C_list, D_list), each of length N+1; stage N has
    no u, so D_N is an empty (ng, 0) array.
    """
    C_list, D_list = [], []
    for k in range(N + 1):
        C_k = np.atleast_2d(np.asarray(acados_solver.get_from_qp_in(k, "C"), dtype=float))
        if k < N:
            D_k = np.atleast_2d(np.asarray(acados_solver.get_from_qp_in(k, "D"), dtype=float))
        else:
            D_k = np.zeros((C_k.shape[0], 0))
        C_list.append(C_k)
        D_list.append(D_k)
    return C_list, D_list


def print_qp_convergence_report(acados_solver, N):
    """
    Check whether the QP of the last SQP_RTI call converged.

    Note: SQP_RTI only treats QP status other than SUCCESS / MAXITER as failure,
    so NLP status stays 0 even if HPIPM stopped at qp_solver_iter_max.
    Do NOT call get_stats('qp_tau_iter') here: dense_qp_hpipm (FULL_CONDENSING)
    does not provide it and calls exit(1).
    """
    print("\n" + "=" * 70)
    print("QP CONVERGENCE REPORT")
    print("=" * 70)

    opts = acados_solver.acados_ocp.solver_options
    iter_max = getattr(opts, "qp_solver_iter_max", 50)
    ext_qp_res = bool(getattr(opts, "nlp_solver_ext_qp_res", 0))
    rti_log_res = bool(getattr(opts, "rti_log_residuals", 0))
    print(f"  nlp_solver={opts.nlp_solver_type}  qp_solver={opts.qp_solver}  "
          f"hpipm_mode={opts.hpipm_mode}  qp_iter_max={iter_max}  "
          f"qp_warm_start={opts.qp_solver_warm_start}  ext_qp_res={int(ext_qp_res)}")

    # statistics rows: [iter, qp_stat, qp_iter, (qp_res x4 if ext_qp_res),
    #                   (nlp_res x4 if rti_log_residuals)]
    # columns: 0 = preparation (empty for RTI), last = feedback QP
    stat = acados_solver.get_stats("statistics")
    n_rows, n_cols = stat.shape
    last = n_cols - 1
    qp_stat = int(stat[1, last])
    qp_iter = int(stat[2, last])
    print(f"\n  statistics matrix: {n_rows} rows x {n_cols} cols (use last col)")

    stat_name = ACADOS_STATUS_NAMES.get(qp_stat, "?")
    print(f"  QP status : {qp_stat} ({stat_name})")
    print(f"  QP iter   : {qp_iter} / {iter_max}"
          + ("   <-- hit qp_solver_iter_max" if qp_iter >= iter_max else ""))
    print(f"  NLP status: {acados_solver.status} "
          f"({ACADOS_STATUS_NAMES.get(acados_solver.status, '?')})")
    if qp_stat == 2 and acados_solver.status == 0:
        print("  WARNING: QP hit MAXITER but SQP_RTI still reports NLP status 0, "
              "the step is from a non-converged QP")

    res_ok = True
    if ext_qp_res and n_rows >= 7:
        # ocp_qp_res_compute_nrm_inf on the expanded (non-condensed) OCP QP;
        # HPIPM checks the condensed dense QP, so values can differ slightly.
        qp_res = {"stat": stat[3, last], "eq": stat[4, last],
                  "ineq": stat[5, last], "comp": stat[6, last]}
        print("\n  QP residuals (inf-norm) vs HPIPM tol:")
        for key in ["stat", "eq", "ineq", "comp"]:
            val, tol = qp_res[key], HPIPM_TOL[key]
            ok = np.isfinite(val) and val <= tol
            res_ok &= bool(ok)
            print(f"    {key:<5} {val:11.3e}  tol {tol:8.1e}  {'OK' if ok else 'EXCEED'}")
    else:
        print("\n  QP residuals: N/A (set ocp.solver_options.nlp_solver_ext_qp_res = 1)")
    if rti_log_res:
        r0 = 3 + 4 * int(ext_qp_res)
        if n_rows >= r0 + 4:
            print(f"  NLP residuals (rti_log_residuals): stat {stat[r0, last]:.3e}  "
                  f"eq {stat[r0 + 1, last]:.3e}  ineq {stat[r0 + 2, last]:.3e}  "
                  f"comp {stat[r0 + 3, last]:.3e}")

    # NaN / Inf check of the QP-updated iterate
    bad = []
    for k in range(N + 1):
        fields = ["x", "lam"] + (["u", "pi"] if k < N else [])
        for f in fields:
            v = acados_solver.get(k, f)
            if v.size and not np.all(np.isfinite(v)):
                bad.append(f"{f}[{k}]")
    print(f"\n  NaN/Inf in solution: {', '.join(bad) if bad else 'none'}")

    # active slacks; order is idxsbx first, then idxsg
    names_mid = ["lat", "yaw", "fyf", "delta", "alpha_r"]
    slack_max = {}
    for k in range(N + 1):
        sl = acados_solver.get(k, "sl")
        su = acados_solver.get(k, "su")
        if sl.size == 0:
            continue
        names = names_mid[-sl.size:] if k == 0 else names_mid[:sl.size]
        for j, name in enumerate(names):
            s = max(sl[j], su[j])
            if s > slack_max.get(name, (0.0, -1))[0]:
                slack_max[name] = (s, k)
    if slack_max:
        print("  max slack (> 0 means soft constraint violated):")
        for name in names_mid:
            if name in slack_max:
                s, k = slack_max[name]
                print(f"    {name:<6} {s:11.3e}  at stage {k}")
    else:
        print("  max slack: all zero")

    converged = (qp_stat == 0 and qp_iter < iter_max and not bad)
    print(f"\n  ==> QP 收敛: {'是' if converged else '否'}"
          + ("" if res_ok else "  (ext QP 残差超过 HPIPM tol，见上表)"))
    print("=" * 70 + "\n", flush=True)
    return converged


def run_single_solve(print_diagnostics, acados_solver, sim_solver, N, time_steps, x0, phys_params,
                     y_ref, y_ref_e, lat_lb_list, lat_ub_list,
                     yaw_rate_lb_list, yaw_rate_ub_list,
                     delta_min_list, delta_max_list, dfyf_lb_list, dfyf_ub_list,
                     fyf_lb_list=None, fyf_ub_list=None,
                     alpha_r_min_list=None, alpha_r_max_list=None):
    """
    Configure and solve one OCP instance. Returns a dict with timing and solution.

    yaw_rate_lb_list, yaw_rate_ub_list: list of length N+1 (stages 0..N;
                                    stage 0 unused since x0 is fixed)
    fyf_lb_list, fyf_ub_list:      list of length N+1 (normalized Fyf_n, stage 0
                                    unused); None -> FYF_N_LOWER / FYF_N_UPPER
    delta_min_list, delta_max_list: list of length N+1 (stages 0..N)
    dfyf_lb_list, dfyf_ub_list:    list of length N   (stages 0..N-1)
    alpha_r_min_list, alpha_r_max_list: list of length N+1 (stages 0..N);
                                    None -> ALPHA_R_MIN / ALPHA_R_MAX
    """
    tf = float(np.sum(time_steps))
    if fyf_lb_list is None:
        fyf_lb_list = [FYF_N_LOWER] * (N + 1)
    if fyf_ub_list is None:
        fyf_ub_list = [FYF_N_UPPER] * (N + 1)
    if alpha_r_min_list is None:
        alpha_r_min_list = [ALPHA_R_MIN] * (N + 1)
    if alpha_r_max_list is None:
        alpha_r_max_list = [ALPHA_R_MAX] * (N + 1)

    if USE_ZOH:
        solver_params = [discretize_stage(phys_params[i], time_steps[i])
                         for i in range(N)]
    else:
        solver_params = [p.copy() for p in phys_params]

    for i in range(N):
        acados_solver.set(i, 'p', solver_params[i])
        # δ_lin cost row uses the same per-stage vx / lf as the constraint C row
        acados_solver.cost_set(
            i, "Vx", build_cost_Vx(phys_params[i][0], phys_params[i][6]),
            api='new')
        if USE_STATE_REF:
            acados_solver.cost_set(i, "yref", y_ref[i])
        if i >= 1:
            # lbx/ubx order: [lat_error, yaw_rate, Fyf_n]
            acados_solver.constraints_set(
                i, "lbx", np.hstack([lat_lb_list[i], yaw_rate_lb_list[i], fyf_lb_list[i]]))
            acados_solver.constraints_set(
                i, "ubx", np.hstack([lat_ub_list[i], yaw_rate_ub_list[i], fyf_ub_list[i]]))
        # δ / α_r rows use the stage vx / lf / lr (phys_params: [vx, ..., lf(6), lr(7), ...])
        # api='new': C is (NG, nx) C-ordered, passed to acados in column-major order
        acados_solver.constraints_set(
            i, "C", compute_general_C(phys_params[i][0], phys_params[i][6], phys_params[i][7]),
            api='new')
        acados_solver.constraints_set(
            i, "lg", np.array([delta_min_list[i], alpha_r_min_list[i]]))
        acados_solver.constraints_set(
            i, "ug", np.array([delta_max_list[i], alpha_r_max_list[i]]))
        acados_solver.constraints_set(i, "lbu", np.array([dfyf_lb_list[i]]))
        acados_solver.constraints_set(i, "ubu", np.array([dfyf_ub_list[i]]))

    acados_solver.set(N, 'p', solver_params[-1])
    acados_solver.cost_set(
        N, "Vx", build_cost_Vx_e(phys_params[-1][0], phys_params[-1][6]),
        api='new')
    if USE_STATE_REF:
        acados_solver.cost_set(N, "yref", y_ref_e)
    acados_solver.constraints_set(
        N, "lbx", np.hstack([lat_lb_list[N], yaw_rate_lb_list[N], fyf_lb_list[N]]))
    acados_solver.constraints_set(
        N, "ubx", np.hstack([lat_ub_list[N], yaw_rate_ub_list[N], fyf_ub_list[N]]))
    acados_solver.constraints_set(
        N, "C", compute_general_C(phys_params[-1][0], phys_params[-1][6], phys_params[-1][7]),
        api='new')
    acados_solver.constraints_set(
        N, "lg", np.array([delta_min_list[N], alpha_r_min_list[N]]))
    acados_solver.constraints_set(
        N, "ug", np.array([delta_max_list[N], alpha_r_max_list[N]]))

    acados_solver.reset()

    start_time = time.perf_counter()
    acados_solver.solve_for_x0(x0, fail_on_nonzero_status=False, print_stats_on_failure=False)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    status = acados_solver.status
    nlp_iter = acados_solver.get_stats("nlp_iter")
    time_tot = acados_solver.get_stats("time_tot") * 1000.0
    time_qp = acados_solver.get_stats("time_qp") * 1000.0
    time_lin = acados_solver.get_stats("time_lin") * 1000.0

    x_sol = [acados_solver.get(i, "x") for i in range(N + 1)]
    u_sol = [acados_solver.get(i, "u") for i in range(N)]

    # Collect QP residual from statistics (nlp_solver_ext_qp_res=1)
    # SQP_RTI layout: row 0=iter, 1=qp_stat, 2=qp_iter,
    #                  3=qp_res_stat, 4=qp_res_eq, 5=qp_res_ineq, 6=qp_res_comp
    qp_res = None
    nlp_res = None
    try:
        stat = acados_solver.get_stats("statistics")
        if stat.shape[0] > 6:
            last = stat.shape[1] - 1
            qp_res = {
                "stat": stat[3, last],
                "eq":   stat[4, last],
                "ineq": stat[5, last],
                "comp": stat[6, last],
            }
    except Exception:
        pass
    # NLP residuals via get_residuals (works for LINEAR_LS unlike rti_log_residuals)
    try:
        r = acados_solver.get_residuals(recompute=False)
        nlp_res = {"stat": r[0], "eq": r[1], "ineq": r[2], "comp": r[3]}
    except Exception:
        pass
    if print_diagnostics:
        print_qp_residual_report(acados_solver, N, qp_res, nlp_res)
        print_qp_diagnostics(acados_solver, N)

    return {
        "status": status,
        "nlp_iter": nlp_iter,
        "elapsed_ms": elapsed_ms,
        "time_tot_ms": time_tot,
        "time_qp_ms": time_qp,
        "time_lin_ms": time_lin,
        "x_sol": x_sol,
        "u_sol": u_sol,
        "x0": x0.copy(),
        "time_steps": time_steps.copy(),
        "tf": tf,
        "y_ref": y_ref,
        "y_ref_e": y_ref_e,
        "lat_lb_list": lat_lb_list,
        "lat_ub_list": lat_ub_list,
        "yaw_rate_lb_list": yaw_rate_lb_list,
        "yaw_rate_ub_list": yaw_rate_ub_list,
        "fyf_lb_list": fyf_lb_list,
        "fyf_ub_list": fyf_ub_list,
        "phys_params": phys_params,
        "delta_min_list": delta_min_list,
        "delta_max_list": delta_max_list,
        "alpha_r_min_list": alpha_r_min_list,
        "alpha_r_max_list": alpha_r_max_list,
        "dfyf_lb_list": dfyf_lb_list,
        "dfyf_ub_list": dfyf_ub_list,
        "qp_res": qp_res,
        "nlp_res": nlp_res,
    }


def run_benchmark(n_calls=1, plot_call_idx=0):
    """
    Run the ESA MPC solver n_calls times with randomized inputs.

    Each call varies:
      - time_steps: first 20 = 0.02s, step 21 uniform in [0.1, 0.2], rest = 0.2s
      - x0:  default ± small perturbation
      - yref: default ± small perturbation on lat_error reference
      - model params: default ± small perturbation on vx, mass, Iz, slope_r
      - constraints: delta bounds ± perturbation, control bounds ± perturbation

    Args:
        n_calls: number of solve calls
        plot_call_idx: which call to plot (0-based); set -1 to skip plotting
    """
    rng = np.random.default_rng(seed=42)
    N = 40

    base_time_steps = np.concatenate([
        np.full(20, 0.02),
        np.full(20, 0.2),
    ])
    base_tf = float(np.sum(base_time_steps))
    acados_solver, sim_solver = set_acados_model(N, base_tf, time_steps=base_time_steps)

    default_phys = np.array([
        VX_NOMINAL, KAPPA_REF_NOMINAL,
        SLOPE_R_NOMINAL, ALPHA_R_BAR_NOMINAL, FYR_BAR_NOMINAL,
        VEHICLE_MASS, VEHICLE_LF, VEHICLE_LR, VEHICLE_IZ
    ])

    results = []

    for k in range(n_calls):
        # --- 1. Randomize time_steps ---
        dt_21 = rng.uniform(0.1, 0.2)
        ts = np.concatenate([
            np.full(20, 0.02),
            np.array([dt_21]),
            np.full(19, 0.2),
        ])
        acados_solver.set_new_time_steps(ts)

        # --- 2. Randomize x0 ---
        x0 = np.array([
            BETA_INIT       + rng.uniform(-0.02, 0.02),
            YAW_RATE_INIT   + rng.uniform(-0.1,  0.1),
            HEADING_ERROR_INIT + rng.uniform(-0.05, 0.05),
            rng.uniform(0.2, 1.5),
            FYF_N_INIT      + rng.uniform(-0.3, 0.3),
        ])

        # --- 3. Randomize model parameters ---
        phys_params = []
        vx_jitter = rng.uniform(-5.0, 5.0)
        kappa_jitter = rng.uniform(-0.005, 0.005)
        mass_jitter = rng.uniform(-200.0, 200.0)
        lf_jitter = rng.uniform(-0.001, 0.001)
        lr_jitter = rng.uniform(-0.001, 0.001)
        Iz_jitter = rng.uniform(-300.0, 300.0)
        slope_r_jitter = rng.uniform(-20000.0, 20000.0)
        alpha_r_bar_jitter = rng.uniform(-0.001, 0.001)
        Fyr_bar_jitter = rng.uniform(-0.001, 0.001)
        for i in range(N):
            p = default_phys.copy()
            p[0] += vx_jitter                # vx
            p[1] += kappa_jitter             # kappa_ref
            p[2] += slope_r_jitter           # slope_r
            p[3] += alpha_r_bar_jitter       # alpha_r_bar
            p[4] += Fyr_bar_jitter           # Fyr_bar
            p[5] += mass_jitter              # mass
            p[6] += lf_jitter                # lf
            p[7] += lr_jitter                # lr
            p[8] += Iz_jitter                # Iz
            phys_params.append(p)

        # --- 4. Randomize yref ---
        lat_ref_target = 3.0 + rng.uniform(-0.5, 0.5)
        # lat_ref_target = -3.0 + rng.uniform(-0.5, 0.5)
        y_ref = []
        for i in range(N):
            ref = np.zeros(NX + NU)
            ref[IDX_LATERAL_ERROR] = lat_ref_target
            y_ref.append(ref)
        y_ref_e = np.zeros(NX)
        y_ref_e[IDX_LATERAL_ERROR] = lat_ref_target

        # --- 5. Randomize constraints ---
        lat_lb_list, lat_ub_list = get_lat_error_bounds(N, ts)
        lat_shift = rng.uniform(-0.3, 0.3)
        for i in range(N + 1):
            lat_lb_list[i] = lat_lb_list[i] + lat_shift
            lat_ub_list[i] = lat_ub_list[i] + lat_shift
        yaw_rate_lb_list = [YAW_RATE_LOWER] * (N + 1)
        yaw_rate_ub_list = [YAW_RATE_UPPER] * (N + 1)

        delta_min = DELTA_MIN + rng.uniform(-0.005, 0.005)
        delta_max = DELTA_MAX + rng.uniform(-0.005, 0.005)
        delta_min_list = [delta_min] * (N + 1)
        delta_max_list = [delta_max] * (N + 1)
        dfyf_n_lower = DFYF_N_LOWER * (1.0 + rng.uniform(-0.1, 0.1))
        dfyf_n_upper = DFYF_N_UPPER * (1.0 + rng.uniform(-0.1, 0.1))
        dfyf_lb_list = [dfyf_n_lower] * N
        dfyf_ub_list = [dfyf_n_upper] * N

        # --- 6. Solve ---
        print_diagnostics = False
        res = run_single_solve(print_diagnostics,
            acados_solver, sim_solver, N, ts, x0, phys_params,
            y_ref, y_ref_e, lat_lb_list, lat_ub_list,
            yaw_rate_lb_list, yaw_rate_ub_list,
            delta_min_list, delta_max_list, dfyf_lb_list, dfyf_ub_list,
        )
        results.append(res)

        is_fail = res["status"] != 0
        verbose = k < 2 or k == n_calls - 1 or is_fail
        tag = "FAIL" if is_fail else "OK"
        summary = (f"[{k:4d}] {tag}  status={res['status']}  "
                   f"iter={res['nlp_iter']}  "
                   f"wall={res['elapsed_ms']:.3f}  "
                   f"tot={res['time_tot_ms']:.3f}  "
                   f"qp={res['time_qp_ms']:.3f} ms")

        if verbose:
            p0 = phys_params[0]
            print(summary)
            print(f"  x0: beta={x0[IDX_BETA]:.4f}  yr={x0[IDX_YAW_RATE]:.4f}  "
                  f"head={x0[IDX_HEADING_ERROR]:.4f}  lat={x0[IDX_LATERAL_ERROR]:.4f}  "
                  f"Fyf={x0[IDX_FYF]:.4f}")
            print(f"  params: vx={p0[0]:.1f}  kappa={p0[1]:.4f}  "
                  f"slope_r={p0[2]:.0f}  mass={p0[5]:.0f}  Iz={p0[8]:.0f}")
            print(f"  ref: lat_ref={y_ref[0][IDX_LATERAL_ERROR]:.3f}  "
                  f"lat_ref_e={y_ref_e[IDX_LATERAL_ERROR]:.3f}")
            print(f"  constr: lat_lb[1]={float(lat_lb_list[1]):.3f}  "
                  f"lat_ub[1]={float(lat_ub_list[1]):.3f}  "
                  f"delta=[{delta_min_list[0]:.4f},{delta_max_list[0]:.4f}]  "
                  f"dFyf=[{dfyf_lb_list[0]:.3f},{dfyf_ub_list[0]:.3f}]")
            if is_fail:
                x_end = res["x_sol"][-1]
                print(f"  x[N]: beta={x_end[IDX_BETA]:.4f}  "
                      f"yr={x_end[IDX_YAW_RATE]:.4f}  "
                      f"he={x_end[IDX_HEADING_ERROR]:.4f}  "
                      f"lat={x_end[IDX_LATERAL_ERROR]:.4f}  "
                      f"Fyf={x_end[IDX_FYF]:.4f}")
                print(f"  dt[20]={ts[20]:.4f}  tf={float(np.sum(ts)):.3f}")


    # --- Summary statistics ---
    elapsed_arr = np.array([r["elapsed_ms"] for r in results])
    tot_arr     = np.array([r["time_tot_ms"] for r in results])
    qp_arr      = np.array([r["time_qp_ms"] for r in results])
    lin_arr     = np.array([r["time_lin_ms"] for r in results])
    iter_arr    = np.array([r["nlp_iter"] for r in results])
    status_arr  = np.array([r["status"] for r in results])

    n_fail = np.sum(status_arr != 0)
    print("\n" + "=" * 70)
    print(f"BENCHMARK SUMMARY  ({n_calls} calls)")
    print("=" * 70)
    print(f"  Failures:  {n_fail} / {n_calls}  ({100*n_fail/n_calls:.1f}%)")
    print(f"  elapsed   (Python wall): mean={np.mean(elapsed_arr):.3f}  "
          f"median={np.median(elapsed_arr):.3f}  "
          f"p95={np.percentile(elapsed_arr, 95):.3f}  "
          f"max={np.max(elapsed_arr):.3f} ms")
    print(f"  time_tot  (acados C):    mean={np.mean(tot_arr):.3f}  "
          f"median={np.median(tot_arr):.3f}  "
          f"p95={np.percentile(tot_arr, 95):.3f}  "
          f"max={np.max(tot_arr):.3f} ms")
    print(f"  time_qp:                 mean={np.mean(qp_arr):.3f}  "
          f"median={np.median(qp_arr):.3f}  "
          f"p95={np.percentile(qp_arr, 95):.3f}  "
          f"max={np.max(qp_arr):.3f} ms")
    print(f"  time_lin:                mean={np.mean(lin_arr):.3f}  "
          f"median={np.median(lin_arr):.3f}  "
          f"p95={np.percentile(lin_arr, 95):.3f}  "
          f"max={np.max(lin_arr):.3f} ms")
    print(f"  nlp_iter:                mean={np.mean(iter_arr):.1f}  "
          f"median={np.median(iter_arr):.0f}  "
          f"max={np.max(iter_arr)}")
    print("=" * 70)

    # --- Timing distribution plot ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"ESA MPC Benchmark ({n_calls} calls)", fontsize=14)

    axes[0, 0].hist(tot_arr, bins=40, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.median(tot_arr), color='r', linestyle='--', label=f'median={np.median(tot_arr):.3f}')
    axes[0, 0].axvline(np.percentile(tot_arr, 95), color='orange', linestyle='--', label=f'p95={np.percentile(tot_arr, 95):.3f}')
    axes[0, 0].set_xlabel('time_tot (ms)')
    axes[0, 0].set_ylabel('count')
    axes[0, 0].set_title('Total solve time (acados C)')
    axes[0, 0].legend()

    axes[0, 1].hist(qp_arr, bins=40, edgecolor='black', alpha=0.7, color='tab:green')
    axes[0, 1].axvline(np.median(qp_arr), color='r', linestyle='--', label=f'median={np.median(qp_arr):.3f}')
    axes[0, 1].set_xlabel('time_qp (ms)')
    axes[0, 1].set_ylabel('count')
    axes[0, 1].set_title('QP solve time')
    axes[0, 1].legend()

    axes[1, 0].plot(iter_arr, 'o-', markersize=2, linewidth=0.5)
    axes[1, 0].set_xlabel('call index')
    axes[1, 0].set_ylabel('nlp_iter')
    axes[1, 0].set_title('NLP iterations per call')

    colors = ['tab:blue' if s == 0 else 'tab:red' for s in status_arr]
    axes[1, 1].bar(range(n_calls), tot_arr, color=colors, width=1.0)
    axes[1, 1].set_xlabel('call index')
    axes[1, 1].set_ylabel('time_tot (ms)')
    axes[1, 1].set_title('Per-call timing (red = failure)')

    plt.tight_layout()

    # --- Plot the selected call ---
    if 0 <= plot_call_idx < n_calls:
        r = results[plot_call_idx]
        print(f"\nPlotting call #{plot_call_idx}:  status={r['status']}  "
              f"elapsed={r['elapsed_ms']:.3f} ms  nlp_iter={r['nlp_iter']}")
        vx_list = [r["phys_params"][min(i, N - 1)][0] for i in range(N + 1)]
        # the solver only holds the QP of the last call
        if plot_call_idx == n_calls - 1:
            delta_C_list, delta_D_list = get_delta_CD_from_solver(acados_solver, N)
        else:
            delta_C_list, delta_D_list = None, None
        plot_acados_results(
            r["x_sol"], r["u_sol"], N, r["tf"],
            y_ref=r["y_ref"], y_ref_e=r["y_ref_e"],
            time_steps=r["time_steps"],
            lat_lb_list=r["lat_lb_list"],
            lat_ub_list=r["lat_ub_list"],
            yaw_rate_lb_list=r["yaw_rate_lb_list"],
            yaw_rate_ub_list=r["yaw_rate_ub_list"],
            fyf_lb_list=r["fyf_lb_list"],
            fyf_ub_list=r["fyf_ub_list"],
            dfyf_lb_list=r["dfyf_lb_list"],
            dfyf_ub_list=r["dfyf_ub_list"],
            plot_delta_figure=True,
            x0=r["x0"],
            delta_min_list=r["delta_min_list"],
            delta_max_list=r["delta_max_list"],
            vx_list=vx_list,
            delta_C_list=delta_C_list,
            delta_D_list=delta_D_list,
            alpha_r_min_list=r["alpha_r_min_list"],
            alpha_r_max_list=r["alpha_r_max_list"],
        )
        kappa_list = [r["phys_params"][min(i, N - 1)][1] for i in range(N + 1)]
        visualize_in_cartesian(r["x_sol"], N, r["tf"], vx_list, kappa_list,
                               time_steps=r["time_steps"])

    return results


def _print_dynamics_and_kkt_diagnostics(stages, N, time_steps,
                                        acados_solver=None,
                                        use_delta_row=False):
    """
    Print per-stage continuous A matrix and eigenvalues, then overall KKT
    condition number.  Stages printed: every 10th + last 5.

    If *acados_solver* is provided (call after solve), also prints the A
    matrix that acados actually used (from get_from_qp_in) for comparison.
    """
    nx = NX
    nu = NU

    print_stages = set(range(0, N, 10))
    print_stages.update(range(max(0, N - 4), N + 1))
    print_stages = sorted(print_stages)

    A_disc_list = []
    Bu_disc_list = []

    logger.info("=" * 72)
    logger.info("  DYNAMICS & EIGENVALUE DIAGNOSTICS")
    logger.info("=" * 72)

    for i in range(N):
        s = stages[i]
        p = np.array(s["p"], dtype=float)
        vx, kappa_ref, slope_r = p[0], p[1], p[2]
        alpha_r_bar, Fyr_bar = p[3], p[4]
        mass, lf, lr, Iz = p[5], p[6], p[7], p[8]
        dt = time_steps[i]

        A_con, Bu_con, Bd_con = compute_continuous_matrices(
            vx, kappa_ref, slope_r, alpha_r_bar, Fyr_bar, mass, lf, lr, Iz)
        A_d, Bu_d, Bd_d = c2d_zoh(A_con, Bu_con, Bd_con, dt)
        A_disc_list.append(A_d)
        Bu_disc_list.append(Bu_d)

        if i in print_stages:
            eig_con = np.linalg.eigvals(A_con)
            eig_disc = np.linalg.eigvals(A_d)
            lam_fast = eig_con[np.argmin(np.real(eig_con))]
            lam_h = abs(np.real(lam_fast)) * dt
            z = np.real(lam_fast) * dt
            rk4_growth = abs(1 + z + z**2/2 + z**3/6 + z**4/24)

            logger.info("-" * 72)
            logger.info("Stage %2d  |  vx=%.2f m/s  dt=%.4f s  slope_r=%.0f",
                        i, vx, dt, slope_r)
            logger.info("  A_con (continuous):")
            for row in range(nx):
                logger.info("    [%s]",
                            "  ".join(f"{A_con[row, c]:12.4e}" for c in range(nx)))
            logger.info("  eig(A_con)  = [%s]",
                        ", ".join(f"{e.real:+.4f}{e.imag:+.4f}j" for e in eig_con))
            logger.info("  A_disc (ZOH exact):")
            for row in range(nx):
                logger.info("    [%s]",
                            "  ".join(f"{A_d[row, c]:12.4e}" for c in range(nx)))
            logger.info("  eig(A_disc) = [%s]",
                        ", ".join(f"{e.real:+.6f}{e.imag:+.6f}j" for e in eig_disc))

            # acados QP internal A (from ERK/IRK linearization)
            if acados_solver is not None:
                try:
                    A_qp = acados_solver.get_from_qp_in(i, "A")
                    eig_qp = np.linalg.eigvals(A_qp)
                    diff = np.max(np.abs(A_qp - A_d))
                    logger.info("  A_acados (from QP, ERK/IRK linearization):")
                    for row in range(nx):
                        logger.info("    [%s]",
                                    "  ".join(f"{A_qp[row, c]:12.4e}"
                                             for c in range(nx)))
                    logger.info("  eig(A_acados) = [%s]",
                                ", ".join(f"{e.real:+.6f}{e.imag:+.6f}j"
                                          for e in eig_qp))
                    logger.info("  max|A_acados - A_zoh| = %.4e  %s",
                                diff,
                                "" if diff < 1e-3 else ">>> LARGE DIFF <<<")
                except Exception as exc:
                    logger.warning("  A_acados not available: %s", exc)

            logger.info("  |lambda_fast * dt| = %.3f  (RK4 limit=2.785)  "
                        "RK4_growth=%.2e  %s",
                        lam_h, rk4_growth,
                        "STABLE" if lam_h < 2.785 else ">>> UNSTABLE <<<")

    # ---- KKT condition number ----
    # Cost Hessian in x: Q = Vxᵀ W Vx. With the δ_lin row layout Vx is not the
    # identity, so it is rebuilt from the stage parameters (dump W is diagonal).
    s0 = stages[0]
    W0 = np.array(s0["W"], dtype=float).reshape((s0["ny"], s0["ny"]), order='F')
    R_cost = W0[NX:NX + NU, NX:NX + NU]
    W_e = np.array(stages[N]["W"], dtype=float).reshape(
        (stages[N]["ny"], stages[N]["ny"]), order='F')
    if use_delta_row:
        p0 = np.array(s0["p"], dtype=float) if s0.get("np", 0) > 0 else None
        vx0, lf0 = ((p0[0], p0[6]) if p0 is not None and p0.size >= N_PARAM_PHYS
                    else (VX_NOMINAL, VEHICLE_LF))
        pN = np.array(stages[N]["p"], dtype=float) if stages[N].get("np", 0) > 0 else None
        vxN, lfN = ((pN[0], pN[6]) if pN is not None and pN.size >= N_PARAM_PHYS
                    else (VX_NOMINAL, VEHICLE_LF))
        Vx0 = build_cost_Vx(vx0, lf0, use_delta_row=True)
        Vx_e = build_cost_Vx_e(vxN, lfN, use_delta_row=True)
        Q_cost = Vx0.T @ W0 @ Vx0
        Q_e = Vx_e.T @ W_e @ Vx_e
    else:
        # old dump: Vx = [I; 0] / I, so the x-block of W is Q directly
        Q_cost = W0[:NX, :NX]
        Q_e = W_e[:NX, :NX]

    logger.info("=" * 72)
    logger.info("  KKT CONDITION NUMBER (based on ZOH A)")
    logger.info("=" * 72)

    for sigma in [0.0, 1e-4, 1e-2]:
        _, cond = build_kkt_matrix(
            A_disc_list, Bu_disc_list, Q_cost, R_cost, Q_e, N, nx, nu,
            sigma=sigma)
        logger.info("  sigma=%.0e  =>  cond(KKT) = %.4e", sigma, cond)

    # KKT with acados QP A matrices (if available)
    if acados_solver is not None:
        A_qp_list = []
        Bu_qp_list = []
        try:
            for i in range(N):
                A_qp_list.append(acados_solver.get_from_qp_in(i, "A"))
                Bu_qp_list.append(acados_solver.get_from_qp_in(i, "B"))
            logger.info("  KKT CONDITION NUMBER (based on acados QP A)")
            for sigma in [0.0, 1e-4, 1e-2]:
                _, cond_qp = build_kkt_matrix(
                    A_qp_list, Bu_qp_list, Q_cost, R_cost, Q_e, N, nx, nu,
                    sigma=sigma)
                logger.info("  sigma=%.0e  =>  cond(KKT_qp) = %.4e",
                            sigma, cond_qp)
        except Exception as exc:
            logger.warning("  KKT from acados QP A not available: %s", exc)

    logger.info("=" * 72)


def load_and_solve_from_cpp_dump(json_path, plot=True, print_diagnostics=True):
    """
    从 C++ DumpNlpToJsonFile 输出的 JSON 中读取 acados NLP 全部输入参数，
    创建 Python 侧 acados solver，逐 stage 覆盖后求解，方便对比调试。

    Args:
        json_path: C++ 端生成的 /tmp/esa_ocp_nlp_dump.json 路径
        plot: 是否绘图
        print_diagnostics: 是否输出 QP 诊断信息
    Returns:
        dict with x_sol, u_sol, status, acados_solver
    """
    import json
    with open(json_path) as fp:
        data = json.load(fp)

    N = data["N"]
    time_steps = np.array(data["time_steps"], dtype=float)
    tf = float(np.sum(time_steps))
    stages = data["stages"]
    # New C++ dumps set "cost_delta_row": true and update Vx per stage (row
    # IDX_FYF = δ_lin). Old dumps use Vx = [I; 0] / I and are replayed as-is.
    use_delta_row = bool(data.get("cost_delta_row", False))
    logger.info("loaded C++ NLP dump: N=%d, tf=%.3f, path=%s  cost_delta_row=%s",
                N, tf, json_path, use_delta_row)

    acados_solver, sim_solver = set_acados_model(N, tf, time_steps=time_steps)

    # stage 0 的 lbx == ubx == x0 (initial state fixing, nbx0 = nx)
    x0 = np.array(stages[0]["lbx"], dtype=float)
    logger.info("x0 from dump: %s", x0)
    if False:
        steer = 1.3
        steer_rate = 1.3
        for s in stages:
            s["lg"] = [v * steer for v in s["lg"]]
            s["ug"] = [v * steer for v in s["ug"]]
            s["lbu"] = [v * steer_rate for v in s["lbu"]]
            s["ubu"] = [v * steer_rate for v in s["ubu"]]

    # 旧 dump 只有 δ 一行通用约束 (ng = NG-1)，补上 α_r 行及其 slack，
    # α_r 行用该 stage 的 p 中 vx(0) / lr(7)
    n_padded = 0
    for s in stages:
        if s["ng"] != NG - 1:
            continue
        nx_i, nu_i, ng_old = s["nx"], s["nu"], s["ng"]
        p_i = np.array(s["p"], dtype=float)
        row_C = compute_alpha_r_C(p_i[0], p_i[7])
        C_old = np.array(s["C"], dtype=float).reshape((ng_old, nx_i), order='F')
        s["C"] = np.vstack([C_old, row_C]).flatten(order='F').tolist()
        if nu_i > 0:
            D_old = np.array(s["D"], dtype=float).reshape((ng_old, nu_i), order='F')
            s["D"] = np.vstack([D_old, np.zeros((1, nu_i))]).flatten(order='F').tolist()
        s["lg"] = list(s["lg"]) + [ALPHA_R_MIN]
        s["ug"] = list(s["ug"]) + [ALPHA_R_MAX]
        # α_r slack 在 idxsbx、δ 之后，排在最后
        s["Zl"] = list(s["Zl"]) + [W_SLACK_ALPHA_R_L2]
        s["Zu"] = list(s["Zu"]) + [W_SLACK_ALPHA_R_L2]
        s["zl"] = list(s["zl"]) + [W_SLACK_ALPHA_R_L1]
        s["zu"] = list(s["zu"]) + [W_SLACK_ALPHA_R_L1]
        ns_old = s["ns"]
        for f in ("ws_sl", "ws_su"):
            if f in s and len(s[f]) == ns_old:
                s[f] = list(s[f]) + [0.0]
        # lam = [lbx, lbu, lg, ubx, ubu, ug, ls, us]，在 lg/ug/ls/us 各块末尾补 0
        nb = s["nbx"] + s["nbu"]
        lam = list(s.get("ws_lam", []))
        if len(lam) == 2 * (nb + ng_old) + 2 * ns_old:
            m = nb + ng_old
            lo, up = lam[:m], lam[m:2 * m]
            ls, us = lam[2 * m:2 * m + ns_old], lam[2 * m + ns_old:]
            s["ws_lam"] = lo + [0.0] + up + [0.0] + ls + [0.0] + us + [0.0]
        s["ng"] = ng_old + 1
        s["ns"] = ns_old + 1
        n_padded += 1
    if n_padded:
        logger.info("dump has no alpha_r row: padded %d stages with alpha_r in [%.4f, %.4f] rad",
                    n_padded, ALPHA_R_MIN, ALPHA_R_MAX)

    for i in range(N + 1):
        s = stages[i]
        ny = s["ny"]
        nx_i = s["nx"]
        nu_i = s["nu"]
        np_i = s["np"]
        nbx = s["nbx"]
        nbu = s["nbu"]
        ng = s["ng"]
        ns = s["ns"]

        # ---- cost ----
        W_flat = np.array(s["W"], dtype=float)
        W = W_flat.reshape((ny, ny), order='F')
        acados_solver.cost_set(i, "W", W)
        acados_solver.cost_set(i, "yref", np.array(s["yref"], dtype=float))

        # ---- parameters ----
        if np_i > 0:
            acados_solver.set(i, "p", np.array(s["p"], dtype=float))

        # ---- cost Vx ----
        # model default is the δ_lin-row layout; old dumps need the identity
        # layout ([I; 0] stage, I terminal) to reproduce the old cost exactly.
        if use_delta_row:
            p_stage = (np.array(s["p"], dtype=float) if np_i > 0
                       else np.array([]))
            if p_stage.size >= N_PARAM_PHYS:
                vx_i, lf_i = p_stage[0], p_stage[6]
            else:
                vx_i, lf_i = VX_NOMINAL, VEHICLE_LF
            Vx_i = (build_cost_Vx_e(vx_i, lf_i, use_delta_row=True) if i == N
                    else build_cost_Vx(vx_i, lf_i, use_delta_row=True))
        else:
            Vx_i = (np.eye(NX) if i == N
                    else np.vstack([np.eye(NX), np.zeros((NU, NX))]))
        acados_solver.cost_set(i, "Vx", Vx_i, api='new')

        # ---- state bounds (stage 0 由 solve_for_x0 处理) ----
        if i > 0 and nbx > 0:
            acados_solver.constraints_set(
                i, "lbx", np.array(s["lbx"], dtype=float))
            acados_solver.constraints_set(
                i, "ubx", np.array(s["ubx"], dtype=float))

        # ---- control bounds ----
        if nbu > 0:
            acados_solver.constraints_set(
                i, "lbu", np.array(s["lbu"], dtype=float))
            acados_solver.constraints_set(
                i, "ubu", np.array(s["ubu"], dtype=float))

        # ---- general constraints ----
        if ng > 0:
            acados_solver.constraints_set(
                i, "lg", np.array(s["lg"], dtype=float))
            acados_solver.constraints_set(
                i, "ug", np.array(s["ug"], dtype=float))
            if len(s["C"]) > 0 and nx_i > 0:
                C = np.array(s["C"], dtype=float).reshape((ng, nx_i), order='F')
                acados_solver.constraints_set(i, "C", C)
            if len(s["D"]) > 0 and nu_i > 0:
                D = np.array(s["D"], dtype=float).reshape((ng, nu_i), order='F')
                acados_solver.constraints_set(i, "D", D)

        # ---- slack cost ----
        if ns > 0:
            acados_solver.cost_set(i, "Zl", np.array(s["Zl"], dtype=float))
            acados_solver.cost_set(i, "Zu", np.array(s["Zu"], dtype=float))
            acados_solver.cost_set(i, "zl", np.array(s["zl"], dtype=float))
            acados_solver.cost_set(i, "zu", np.array(s["zu"], dtype=float))

    # ---- warm start from dump ----
    acados_solver.reset()
    for i in range(N + 1):
        s = stages[i]
        nx_i, nu_i, ns_i = s["nx"], s["nu"], s["ns"]
        if "ws_x" in s and len(s["ws_x"]) == nx_i:
            acados_solver.set(i, "x", np.array(s["ws_x"], dtype=float))
        if "ws_u" in s and len(s["ws_u"]) == nu_i:
            acados_solver.set(i, "u", np.array(s["ws_u"], dtype=float))
        if "ws_sl" in s and len(s.get("ws_sl", [])) == ns_i and ns_i > 0:
            acados_solver.set(i, "sl", np.array(s["ws_sl"], dtype=float))
        if "ws_su" in s and len(s.get("ws_su", [])) == ns_i and ns_i > 0:
            acados_solver.set(i, "su", np.array(s["ws_su"], dtype=float))
        if "ws_lam" in s and len(s["ws_lam"]) > 0:
            acados_solver.set(i, "lam", np.array(s["ws_lam"], dtype=float))
        if "ws_pi" in s and len(s.get("ws_pi", [])) > 0 and i < N:
            acados_solver.set(i, "pi", np.array(s["ws_pi"], dtype=float))
    logger.info("warm start loaded from dump for %d stages", N + 1)

    # ---- solve ----
    start_time = time.perf_counter()
    acados_solver.solve_for_x0(
        x0, fail_on_nonzero_status=False, print_stats_on_failure=True)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    status = acados_solver.status

    x_sol = [acados_solver.get(i, "x") for i in range(N + 1)]
    u_sol = [acados_solver.get(i, "u") for i in range(N)]

    logger.info("solve status=%d  elapsed=%.3f ms  time_tot=%.3f ms",
                status, elapsed_ms,
                acados_solver.get_stats("time_tot") * 1000.0)
    for k in range(0, N + 1, max(1, N // 4)):
        logger.info("  x[%2d] = %s", k, x_sol[k])
    for k in range(0, N, max(1, N // 4)):
        logger.info("  u[%2d] = %s", k, u_sol[k])

    # ---- QP convergence check (right after solve, before other getters) ----
    print_qp_convergence_report(acados_solver, N)

    # ---- print A matrices, eigenvalues, and KKT condition number ----
    # (after solve so acados QP internal A is populated by linearization)
    _print_dynamics_and_kkt_diagnostics(stages, N, time_steps,
                                        acados_solver=acados_solver,
                                        use_delta_row=use_delta_row)

    if print_diagnostics:
        qp_res, nlp_res = None, None
        try:
            stat = acados_solver.get_stats("statistics")
            if stat.shape[0] > 6:
                last = stat.shape[1] - 1
                qp_res = {"stat": stat[3, last], "eq": stat[4, last],
                           "ineq": stat[5, last], "comp": stat[6, last]}
        except Exception:
            pass
        try:
            r = acados_solver.get_residuals(recompute=False)
            nlp_res = {"stat": r[0], "eq": r[1], "ineq": r[2], "comp": r[3]}
        except Exception:
            pass
        print_qp_residual_report(acados_solver, N, qp_res, nlp_res)
        # print_qp_diagnostics 调用 acados C 层 qp_diagnostics / get_from_qp_in，
        # 在 dump-replay 场景下可能触发 segfault，默认跳过。
        # print_qp_diagnostics(acados_solver, N)
    print_qp_residual_report(acados_solver, N, qp_res, nlp_res)
    print_qp_diagnostics(acados_solver, N)
    if plot:
        y_ref = [np.array(stages[i]["yref"], dtype=float) for i in range(N)]
        y_ref_e = np.array(stages[N]["yref"], dtype=float)
        # stages 1..N 的 lbx/ubx 顺序为 [lat_error, yaw_rate]，绘图只取第 0 维
        lat_lb = [np.array(stages[i]["lbx"], dtype=float) for i in range(1, N + 1)]
        lat_ub = [np.array(stages[i]["ubx"], dtype=float) for i in range(1, N + 1)]
        # stage 0 没有独立的 lat bound，用 x0 lateral_error 占位
        lat_lb.insert(0, np.array([x0[IDX_LATERAL_ERROR]]))
        lat_ub.insert(0, np.array([x0[IDX_LATERAL_ERROR]]))
        # yaw_rate bound 在 lbx/ubx 第 1 维；旧 dump (nbx=1) 没有该维则不画
        yaw_rate_lb, yaw_rate_ub = None, None
        if all(stages[i]["nbx"] >= 2 for i in range(1, N + 1)):
            yaw_rate_lb = [float(stages[i]["lbx"][1]) for i in range(1, N + 1)]
            yaw_rate_ub = [float(stages[i]["ubx"][1]) for i in range(1, N + 1)]
            # stage 0 没有独立的 yaw_rate bound，用 stage 1 的值占位
            yaw_rate_lb.insert(0, yaw_rate_lb[0])
            yaw_rate_ub.insert(0, yaw_rate_ub[0])
        # Fyf bound 在 lbx/ubx 第 2 维；旧 dump (nbx<3) 没有该维则不画
        fyf_lb, fyf_ub = None, None
        if all(stages[i]["nbx"] >= 3 for i in range(1, N + 1)):
            fyf_lb = [float(stages[i]["lbx"][2]) for i in range(1, N + 1)]
            fyf_ub = [float(stages[i]["ubx"][2]) for i in range(1, N + 1)]
            fyf_lb.insert(0, fyf_lb[0])
            fyf_ub.insert(0, fyf_ub[0])

        dfyf_lb_list = [float(stages[i]["lbu"][0]) for i in range(N) if stages[i]["nbu"] > 0]
        dfyf_ub_list = [float(stages[i]["ubu"][0]) for i in range(N) if stages[i]["nbu"] > 0]
        delta_min_list = [float(stages[i]["lg"][0]) for i in range(N + 1) if stages[i]["ng"] > 0]
        delta_max_list = [float(stages[i]["ug"][0]) for i in range(N + 1) if stages[i]["ng"] > 0]
        alpha_r_min_list = [float(stages[i]["lg"][1]) for i in range(N + 1) if stages[i]["ng"] > 1]
        alpha_r_max_list = [float(stages[i]["ug"][1]) for i in range(N + 1) if stages[i]["ng"] > 1]

        ws_x_init = None
        ws_u_init = None
        if "ws_x" in stages[0]:
            ws_x_init = [np.array(stages[i].get("ws_x", [0.0] * stages[i]["nx"]), dtype=float)
                         for i in range(N + 1)]
        if "ws_u" in stages[0]:
            ws_u_init = [np.array(stages[i].get("ws_u", [0.0] * stages[i]["nu"]), dtype=float)
                         for i in range(N)]

        vx_from_dump = [float(stages[min(i, N - 1)]["p"][0]) for i in range(N + 1)]
        delta_C_list, delta_D_list = get_delta_CD_from_solver(acados_solver, N)

        plot_acados_results(
            x_sol, u_sol, N, tf,
            y_ref=y_ref, y_ref_e=y_ref_e,
            time_steps=time_steps,
            lat_lb_list=lat_lb, lat_ub_list=lat_ub,
            yaw_rate_lb_list=yaw_rate_lb, yaw_rate_ub_list=yaw_rate_ub,
            fyf_lb_list=fyf_lb, fyf_ub_list=fyf_ub,
            dfyf_lb_list=dfyf_lb_list, dfyf_ub_list=dfyf_ub_list,
            plot_delta_figure=True,
            x0=x0,
            delta_min_list=delta_min_list, delta_max_list=delta_max_list,
            ws_x=ws_x_init, ws_u=ws_u_init,
            vx_list=vx_from_dump,
            delta_C_list=delta_C_list, delta_D_list=delta_D_list,
            alpha_r_min_list=alpha_r_min_list, alpha_r_max_list=alpha_r_max_list,
        )

    return {
        "status": status,
        "elapsed_ms": elapsed_ms,
        "x_sol": x_sol,
        "u_sol": u_sol,
        "x0": x0,
        "acados_solver": acados_solver,
    }


def run_deterministic_solve():
    """
    Solve a fixed (no randomness) OCP instance and print results in a format
    that can be compared line-by-line with the C main_esa_mpc_ocp executable.
    """
    N = 40
    time_steps = np.concatenate([
        np.full(20, 0.02),
        np.full(20, 0.2),
    ])
    tf = float(np.sum(time_steps))
    acados_solver, sim_solver = set_acados_model(N, tf, time_steps=time_steps)

    default_phys = np.array([
        VX_NOMINAL, KAPPA_REF_NOMINAL,
        SLOPE_R_NOMINAL, ALPHA_R_BAR_NOMINAL, FYR_BAR_NOMINAL,
        VEHICLE_MASS, VEHICLE_LF, VEHICLE_LR, VEHICLE_IZ
    ])

    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

    lat_ref = 3.0
    y_ref = []
    for i in range(N):
        ref = np.zeros(NX + NU)
        ref[IDX_LATERAL_ERROR] = lat_ref
        y_ref.append(ref)
    y_ref_e = np.zeros(NX)
    y_ref_e[IDX_LATERAL_ERROR] = lat_ref

    lat_lb_list, lat_ub_list = get_lat_error_bounds(N, time_steps)
    yaw_rate_lb_list = [YAW_RATE_LOWER] * (N + 1)
    yaw_rate_ub_list = [YAW_RATE_UPPER] * (N + 1)

    phys_params = [default_phys.copy() for _ in range(N)]

    delta_min_list = [DELTA_MIN] * (N + 1)
    delta_max_list = [DELTA_MAX] * (N + 1)
    dfyf_lb_list = [DFYF_N_LOWER] * N
    dfyf_ub_list = [DFYF_N_UPPER] * N

    res = run_single_solve(
        True,
        acados_solver, sim_solver, N, time_steps, x0, phys_params,
        y_ref, y_ref_e, lat_lb_list, lat_ub_list,
        yaw_rate_lb_list, yaw_rate_ub_list,
        delta_min_list, delta_max_list, dfyf_lb_list, dfyf_ub_list,
    )

    print(f"\nstatus = {res['status']}  nlp_iter = {res['nlp_iter']}  "
          f"elapsed = {res['elapsed_ms']:.3f} ms  time_tot = {res['time_tot_ms']:.3f} ms")

    x_sol = np.array(res["x_sol"])
    u_sol = np.array(res["u_sol"])
    print("\n--- xtraj ---")
    for k in range(N + 1):
        vals = " ".join(f"{v: .15e}" for v in x_sol[k])
        print(f"  [{k:2d}] {vals}")
    print("\n--- utraj ---")
    for k in range(N):
        vals = " ".join(f"{v: .15e}" for v in u_sol[k])
        print(f"  [{k:2d}] {vals}")

    print("\nPlotting deterministic solve (states, control, δ, Cartesian)...")
    vx_list = [res["phys_params"][min(i, N - 1)][0] for i in range(N + 1)]
    delta_C_list, delta_D_list = get_delta_CD_from_solver(acados_solver, N)
    plot_acados_results(
        res["x_sol"], res["u_sol"], N, res["tf"],
        y_ref=res["y_ref"], y_ref_e=res["y_ref_e"],
        time_steps=res["time_steps"],
        lat_lb_list=res["lat_lb_list"],
        lat_ub_list=res["lat_ub_list"],
        yaw_rate_lb_list=res["yaw_rate_lb_list"],
        yaw_rate_ub_list=res["yaw_rate_ub_list"],
        fyf_lb_list=res["fyf_lb_list"],
        fyf_ub_list=res["fyf_ub_list"],
        dfyf_lb_list=res["dfyf_lb_list"],
        dfyf_ub_list=res["dfyf_ub_list"],
        plot_delta_figure=True,
        x0=res["x0"],
        delta_min_list=res["delta_min_list"],
        delta_max_list=res["delta_max_list"],
        vx_list=vx_list,
        delta_C_list=delta_C_list,
        delta_D_list=delta_D_list,
        alpha_r_min_list=res["alpha_r_min_list"],
        alpha_r_max_list=res["alpha_r_max_list"],
    )
    kappa_list = [res["phys_params"][min(i, N - 1)][1] for i in range(N + 1)]
    visualize_in_cartesian(
        res["x_sol"], N, res["tf"], vx_list, kappa_list,
        time_steps=res["time_steps"],
    )

    return res


if __name__ == "__main__":
    import argparse
    matplotlib.set_loglevel("warning")

    parser = argparse.ArgumentParser()
    parser.add_argument("--from-cpp-dump", type=str, default=None,
                        help="Path to C++ NLP dump JSON "
                             "(e.g. /tmp/esa_ocp_nlp_dump.json)")
    parser.add_argument("--deterministic", action="store_true",
                        help="Run one fixed deterministic solve for C comparison")
    args = parser.parse_args()

    if args.from_cpp_dump:
        load_and_solve_from_cpp_dump(args.from_cpp_dump)
    elif args.deterministic:
        run_deterministic_solve()
    else:
        results = run_benchmark(n_calls=1000, plot_call_idx=0)
    plt.show()
