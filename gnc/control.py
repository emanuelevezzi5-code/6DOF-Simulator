# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 21:55:46 2026

@author: Emanuele
"""

import numpy as np

class ControlSystem:
    """
    Control module handling attitude error and actuator allocation 
    (Reaction Wheels and RCS) with realistic gradual momentum desaturation.
    """
    def __init__(self, rw_max_momentum):
        self.Kp = np.zeros(3)
        self.Kd = np.zeros(3)
        self.rw_max_momentum = rw_max_momentum # [Nms] Typical value for a 1-ton orbiter
        self.rw_momentum = np.array([0.0, 0.0, 0.0]) # Current stored momentum
        
        # --- NEW: Gradual Desaturation Variables ---
        self.is_dumping = False
        self.dump_torque_rate = 0.005 # [Nm] Constant torque applied by RCS during desaturation

    def tune_gains_from_inertia(self, inertia_matrix, wn=0.03, zeta=1.0):
        """
        Auto-tunes PD gains based on the spacecraft's principal moments of inertia
        to achieve a critically damped response.
        """
        I_principal = np.diag(inertia_matrix)
        self.Kp = I_principal * (wn ** 2)
        self.Kd = 2.0 * zeta * wn * I_principal
        
        print(f"ControlSystem Auto-Tuned. wn={wn}, zeta={zeta}")
        print(f"Kp vector: {self.Kp}")
        print(f"Kd vector: {self.Kd}")

    def get_attitude_error(self, q_current, q_target):
        """Calculates the vector part of the error quaternion (shortest path)."""
        if np.dot(q_current, q_target) < 0:
            q_current = -q_current
            
        q0_c, q1_c, q2_c, q3_c = q_current
        q0_t, q1_t, q2_t, q3_t = q_target
        
        qc_vec = np.array([q1_c, q2_c, q3_c])
        qt_vec = np.array([q1_t, q2_t, q3_t])
        
        return q0_c * qt_vec - q0_t * qc_vec + np.cross(qt_vec, qc_vec)

    def compute_control_torque(self, q_current, w_current, q_target, w_target, dt, inertia_matrix=None):
        """
        Computes the required torque using PD feedback + Gyroscopic Feedforward.
        Includes continuous momentum management (hysteresis dumping).
        """
        q_err_vec = self.get_attitude_error(q_current, q_target)
        w_err = w_target - w_current
        
        feedback_torque = (self.Kp * q_err_vec) + (self.Kd * w_err)
        
        if inertia_matrix is not None:
            angular_momentum = np.dot(inertia_matrix, w_current)
            gyro_torque = np.cross(w_current, angular_momentum)
            torque_cmd = feedback_torque + gyro_torque
        else:
            torque_cmd = feedback_torque
            
        # 1. Normal integration of control torque into the wheels
        self.rw_momentum += torque_cmd * dt
        current_h_mag = np.linalg.norm(self.rw_momentum)
        
        # 2. Hysteresis Logic: Decide when to start and stop dumping
        if current_h_mag > self.rw_max_momentum:
            self.is_dumping = True
        elif current_h_mag < (self.rw_max_momentum * 0.10):
            # Stop dumping once wheels are back down to 10% capacity
            self.is_dumping = False
            
        # 3. Apply Gradual Desaturation
        if self.is_dumping and current_h_mag > 1e-6:
            # Find the direction of the current accumulated momentum
            h_dir = self.rw_momentum / current_h_mag
            
            # Calculate the small slice of momentum the RCS removes in this dt
            dump_step = h_dir * self.dump_torque_rate * dt
            
            # Safety catch: prevent overshooting zero and reversing direction
            if np.linalg.norm(dump_step) > current_h_mag:
                dump_step = self.rw_momentum
                
            # Physically reduce the wheel speed (momentum)
            self.rw_momentum -= dump_step

        return torque_cmd, self.rw_momentum, int(self.is_dumping)

class TranslationalController:
    """
    Control module handling translational error and force allocation (Thrusters).
    Features a Velocity-Limited Cascaded PD architecture for Proximity Operations.
    """
    def __init__(self, mass, max_thrust, max_approach_v=0.15, deadband_r=2.0, deadband_v=0.005, mib_N=0.0):
        self.mass = mass
        self.max_thrust = max_thrust # [N] Maximum thrust capability
        
        # GNC Proximity Operations Constraints
        self.max_approach_v = max_approach_v # [m/s] Cruising speed limit for transfers
        self.deadband_r = deadband_r         # [m] Position tolerance to shut off engines
        self.deadband_v = deadband_v         # [m/s] Velocity tolerance to shut off engines
        self.mib_N = mib_N                   # [N] Hardware Minimum Impulse Bit
        
        self.Kp = np.zeros(3)
        self.Kd = np.zeros(3)

    def tune_gains(self, wn=0.005, zeta=1.0):
        """
        Auto-tunes translational PD gains for critical damping.
        """
        self.Kp = np.ones(3) * (wn ** 2)
        self.Kd = np.ones(3) * (2.0 * zeta * wn)
        
        print(f"TranslationalController Auto-Tuned. wn={wn}, zeta={zeta}")
        print(f"Translational Kp: {self.Kp[0]}, Kd: {self.Kd[0]}")

    def compute_control_force(self, r_current, v_current, r_target, v_target, feedforward_accel=np.zeros(3), v_limit=None, db_r=None, db_v=None):
        """
        Computes the required 3D force vector using a saturated glide slope.
        Allows dynamic override of velocity limit and deadbands per mission phase.
        Includes physical valve limitations (MIB).
        """
        r_err = r_target - r_current
        v_err_absolute = v_target - v_current
        
        r_mag = np.linalg.norm(r_err)
        v_mag = np.linalg.norm(v_err_absolute)

        # Apply dynamic or default deadbands
        current_db_r = db_r if db_r is not None else self.deadband_r
        current_db_v = db_v if db_v is not None else self.deadband_v

        # 1. Duty Cycle / Deadband Check
        if r_mag < current_db_r and v_mag < current_db_v:
            # Maintain feedforward (e.g., gravity compensation) to prevent drift
            return self.mass * feedforward_accel
        
        # 2. Outer Loop: Position to Desired Velocity (Glide Slope Shaping)
        v_desired_rel = (self.Kp / self.Kd) * r_err
        
        # Velocity Saturation
        current_v_limit = v_limit if v_limit is not None else self.max_approach_v
        
        v_desired_rel_mag = np.linalg.norm(v_desired_rel)
        if v_desired_rel_mag > current_v_limit:
            v_desired_rel = v_desired_rel * (current_v_limit / v_desired_rel_mag)
            
        v_desired = v_target + v_desired_rel
        
        # 3. Inner Loop: Velocity to Force
        a_cmd = feedforward_accel + self.Kd * (v_desired - v_current)
        force_cmd = self.mass * a_cmd
        
        # 4. Actuator Saturation and MIB Restriction
        force_mag = np.linalg.norm(force_cmd)
        
        if force_mag < self.mib_N:
            # Physical valve cannot open for microscopic thrust requests
            force_cmd = np.zeros(3)
        elif force_mag > self.max_thrust:
            # Thrust capped at maximum physical limit
            force_cmd = force_cmd * (self.max_thrust / force_mag)
            
        return force_cmd