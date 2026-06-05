# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 22:11:13 2026

@author: Emanuele
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

class GuidanceSystem:
    """
    Guidance module.
    Determines the desired target state (attitude and position) based on the mission phase.
    """
    def __init__(self):
        # Default target: inertial pointing, perfectly still
        self.target_q = np.array([1.0, 0.0, 0.0, 0.0])
        self.target_w = np.array([0.0, 0.0, 0.0])

    def set_target(self, q_target, w_target):
        """
        Allows the mission sequence to dynamically update the target attitude.
        """
        self.target_q = np.array(q_target) / np.linalg.norm(q_target)
        self.target_w = np.array(w_target)

    def get_attitude_commands(self, t):
        """
        Returns the commanded target state for a given simulation time 't'.
        Future implementations can include time-varying attitude profiles here.
        """
        # Currently returns a static target, ready for dynamic profile generation
        return self.target_q, self.target_w

class GuidanceEngine:
    """
    Advanced Guidance Engine for 6-DOF Simulations.
    Computes rigorous target quaternions and orbital feed-forward rates
    for dynamic pointing modes.
    """
    
    # Static dictionary to map string inputs to standard Body frame vectors
    _AXIS_MAP = {
        '+X': np.array([1.0, 0.0, 0.0]), '-X': np.array([-1.0, 0.0, 0.0]),
        '+Y': np.array([0.0, 1.0, 0.0]), '-Y': np.array([0.0, -1.0, 0.0]),
        '+Z': np.array([0.0, 0.0, 1.0]), '-Z': np.array([0.0, 0.0, -1.0])
    }

    @staticmethod
    def get_lvlh_to_inertial_dcm(r_aci, v_aci):
        """
        Computes the Direction Cosine Matrix (DCM) transforming 
        from LVLH (Orbital) frame to Inertial (ACI) frame.
        Rigorous triad definition.
        """
        r_norm = np.linalg.norm(r_aci)
        v_norm = np.linalg.norm(v_aci)
        
        if r_norm < 1e-6 or v_norm < 1e-6:
            # Handle singularity near center (not expected in orbit)
            return np.eye(3)

        # 1. Triad Construction (Rigorous definition)
        # Nadir (Z_lvlh): Towards center of mass
        z_lvlh = -r_aci / r_norm                  
        
        # Negative Orbit Normal (Y_lvlh): Opposite angular momentum
        h = np.cross(r_aci, v_aci)
        h_norm = np.linalg.norm(h)
        y_lvlh = -h / h_norm
        
        # Along-Track/Transverse (X_lvlh): Completes right-handed system
        x_lvlh = np.cross(y_lvlh, z_lvlh)
        
        # Normalize to prevent numerical drift
        x_lvlh = x_lvlh / np.linalg.norm(x_lvlh)
        
        # 2. Construct DCM: Columns are basis vectors of LVLH expressed in ACI
        dcm_l_to_i = np.column_stack((x_lvlh, y_lvlh, z_lvlh))
        return dcm_l_to_i

    def get_generalized_nadir_target(self, r_aci, v_aci, target_side='+Z', secondary_axis='+X'):
        """
        Computes target quaternion and target orbital angular velocity
        for generalized Nadir-pointing.
        
        Parameters:
        r_aci, v_aci: float(3) - Inertial position and velocity
        target_side: str - Body axis to point to Nadir ('+Y', '-X', etc.)
        secondary_axis: str - Body axis to align roughly Along-Track (to define Yaw)
        
        Returns:
        q_target: float(4) - Target quaternion from BODY to INERTIAL
        w_target_body: float(3) - Target angular velocity in Body frame (Orbital rate)
        """
        
        # 1. LVLH to Inertial (ACI) DCM
        dcm_l_to_i = self.get_lvlh_to_inertial_dcm(r_aci, v_aci)
        rot_lvlh_to_aci = R.from_matrix(dcm_l_to_i)
        
        # 2. LVLH to Body DCM construction
        try:
            body_nadir_goal = self._AXIS_MAP[target_side]
            body_track_goal = self._AXIS_MAP[secondary_axis]
        except KeyError:
            print(f"Guidance Error: Invalid axis string. Options: {list(self._AXIS_MAP.keys())}")
            return np.array([1, 0, 0, 0]), np.zeros(3)

        if np.abs(np.dot(body_track_goal, body_nadir_goal)) > 0.99:
             print("Guidance Error: Target side and secondary axis cannot be parallel.")
             return np.array([1, 0, 0, 0]), np.zeros(3)
        
        # Mapping LVLH axes to Body axes
        z_lvlh_in_body = body_nadir_goal
        y_lvlh_in_body = np.cross(z_lvlh_in_body, body_track_goal)
        y_lvlh_in_body = y_lvlh_in_body / np.linalg.norm(y_lvlh_in_body)
        x_lvlh_in_body = np.cross(y_lvlh_in_body, z_lvlh_in_body)
        
        # Columns are LVLH basis vectors expressed in Body frame
        dcm_l_to_b = np.column_stack((x_lvlh_in_body, y_lvlh_in_body, z_lvlh_in_body))
        rot_lvlh_to_body = R.from_matrix(dcm_l_to_b)
        
        # 3. Final Target Quaternion (Body -> ACI)
        # Sequence: Body -> LVLH -> ACI
        rot_target = rot_lvlh_to_aci * rot_lvlh_to_body.inv()
        
        # Scipy quaternion format: [x, y, z, w] -> Convert to [w, x, y, z]
        q_scipy = rot_target.as_quat() 
        q_target = np.array([q_scipy[3], q_scipy[0], q_scipy[1], q_scipy[2]])

        # 4. Target Orbital Angular Velocity in Body frame
        h = np.cross(r_aci, v_aci)
        w_orbit_aci = h / np.dot(r_aci, r_aci)
        
        # rot_target is Body->ACI. We need ACI->Body to transform w_orbit_aci.
        w_target_body = rot_target.inv().apply(w_orbit_aci)
        
        return q_target, w_target_body    

    def step_ideal_orbit_reference(self, r_ref, v_ref, mu, dt):
        """
        Propagates an ideal Keplerian two-body reference state.
        Call this at every dt to maintain the 'ghost' target for orbit tracking.
        Uses a simple symplectic Euler integration for the reference.
        """
        r_norm = np.linalg.norm(r_ref)
        
        # Ideal point-mass gravity
        g_ideal = - (mu / (r_norm**3)) * r_ref 
        
        # Propagate reference state
        v_ref_new = v_ref + g_ideal * dt
        r_ref_new = r_ref + v_ref_new * dt
        
        return r_ref_new, v_ref_new

    def get_hovering_target(self, r_hover_body, dcm_body_to_aci, omega_asteroid_aci):
        """
        Computes the inertial target state to hover over a fixed point on the asteroid.
        
        Parameters:
        r_hover_body: float(3) - Fixed target position in Asteroid Body frame.
        dcm_body_to_aci: float(3x3) - Rotation matrix from Asteroid to Inertial frame.
        omega_asteroid_aci: float(3) - Asteroid angular velocity vector in Inertial frame.
        """
        # 1. Target Position in Inertial Frame
        r_target_aci = np.dot(dcm_body_to_aci, r_hover_body)
        
        # 2. Target Velocity (Rigid body kinematics: v = w x r)
        v_target_aci = np.cross(omega_asteroid_aci, r_target_aci)
        
        return r_target_aci, v_target_aci