# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 14:54:28 2026

@author: Emanuele
"""

import numpy as np

class Spacecraft:
    def __init__(self, mass, inertia_tensor, initial_state):
        # Physical parameters (Parameterized)
        self.mass = mass
        self.I = np.array(inertia_tensor)
        self.inv_I = np.linalg.inv(self.I)
        
        # State Vector: [rx, ry, rz, vx, vy, vz, q1, q2, q3, q4, wx, wy, wz]
        self.state = np.array(initial_state, dtype=np.float64)
        
        # --- Geometric/Hardware imperfections ---
        self.main_engine_offset = np.zeros(3)
        self.rcs_imbalance = np.zeros(3)
        self.rcs_arm = 1.0 # Default fallback
        
        # Accumulators for the current integration step
        self.net_force = np.zeros(3)
        self.net_torque = np.zeros(3)

    def set_geometry(self, main_offset, rcs_imbalance, rcs_arm):
        """
        Injects spacecraft-specific geometric parameters for cross-coupling.
        """
        self.main_engine_offset = np.array(main_offset, dtype=np.float64)
        self.rcs_imbalance = np.array(rcs_imbalance, dtype=np.float64)
        self.rcs_arm = float(rcs_arm)

    def apply_force(self, force_vector):
        self.net_force += force_vector

    def apply_torque(self, torque_vector):
        self.net_torque += torque_vector
        
    def clear_accumulator(self):
        self.net_force = np.zeros(3)
        self.net_torque = np.zeros(3)
        
    def normalize_quaternion(self):
        """
        Forces the quaternion norm to 1 to eliminate numerical drift.
        This method MUST be called by the main loop immediately AFTER 
        each integration step (e.g., after rk4_step).
        """
        q = self.state[6:10]
        norm = np.linalg.norm(q)
        
        # avoid zero division
        if norm > 0:
            self.state[6:10] = q / norm
        else:
            raise ValueError("Fatal Error: the quaternion norm is zero.")
        
    def _compute_quaternion_derivative(self, q, w):
        # Mathematical implementation of quaternion kinematics goes here
            
        w1, w2, w3 = w[0], w[1], w[2]
            
        omega_matrix = np.array([
            [0, -w1, -w2, -w3],
            [ w1,  0, w3, -w2],
            [ w2, -w3, 0,  w1],
            [ w3,  w2, -w1, 0]
            ], dtype=np.float64)
            
        # dq/dt = 0.5 * Omega_matrix * q
        dq = 0.5 * np.dot(omega_matrix, q)
        return dq

    def compute_derivatives(self):
        # 1. Extract current state variables
        v = self.state[3:6]
        q = self.state[6:10]
        w = self.state[10:13]
        
        # 2. Translational Dynamics (Newton)
        a = self.net_force / self.mass
        
        # 3. Attitude Kinematics (Quaternion Derivative)
        dq = self._compute_quaternion_derivative(q, w)
        
        # 4. Rotational Dynamics (Newton-Euler equations for a rigid body)
        # dw/dt = I^-1 * (Torque - w x (I * w))
        # The cross product represents the gyroscopic torque
        angular_momentum = np.dot(self.I, w)
        gyroscopic_torque = np.cross(w, angular_momentum)
        
        dw = np.dot(self.inv_I, (self.net_torque - gyroscopic_torque))
        
        # 5. Reassembly of the flat derivative vector (1D Array)
        # [dr/dt, dv/dt, dq/dt, dw/dt] -> [v, a, dq, dw]
        return np.concatenate((v, a, dq, dw))
    
    def compute_srp_dynamics(self, sun_vector_body, gmat_validation, gmat_area=10, Cr_gmat=1.2):
        """
        Virtual method to be overridden by child classes (Orbiter, CubeSat).
        """
        raise NotImplementedError("This method must be implemented by the child class.")

# Funzione di supporto modulo-level 
def _compute_total_srp(surfaces, sun_vector_body, gmat_validation, gmat_area, Cr_gmat):
    # Magnitude of the Sun vector
    sun_norm = np.linalg.norm(sun_vector_body)
    
    # Anti-crash protection
    if sun_norm < 1e-9 or np.isnan(sun_norm):
        return np.zeros(3), np.zeros(3)
        
    # Sun direction unit vector
    s_u = sun_vector_body / sun_norm
    
    # SRP dynamic pressure
    AU = 149597870700.0
    P_1AU = 4.56e-6
    P_srp = P_1AU * (AU / sun_norm)**2
    
    if gmat_validation:
        # GMAT Cannonball model
        f_srp = - (P_srp * Cr_gmat * gmat_area) * s_u
        return f_srp, np.zeros(3)

    # High-Fidelity N-Plate model
    f_total = np.zeros(3)
    t_total = np.zeros(3)
    
    for surf in surfaces:
        A = surf.get('area', 0.0)
        
        # KILLER-FIX: Ignore empty or corrupted rows from Excel
        if A is None or np.isnan(A) or A <= 0.0:
            continue
            
        n = surf.get('n_hat', np.array([0.0, 0.0, 1.0]))
        
        # Ignore surface if normal vector is corrupted
        if np.any(np.isnan(n)):
            continue
            
        # Optical factors
        rho_a = surf.get('rho_a', 0.2)
        rho_s = surf.get('rho_s', 0.6)
        rho_d = surf.get('rho_d', 0.2)
        center = surf.get('r_q', np.zeros(3))
        
        cos_theta = np.dot(n, s_u)
        
        # Calculate force only for illuminated faces
        if cos_theta > 0:
            f_surf = - P_srp * A * cos_theta * (
                2 * (rho_s * cos_theta + rho_d / 3) * n + 
                (rho_a + rho_d) * s_u
            )
            f_total += f_surf
            t_total += np.cross(center, f_surf)
            
    return f_total, t_total