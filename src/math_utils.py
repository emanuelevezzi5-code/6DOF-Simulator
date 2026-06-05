# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 22:42:45 2026

@author: Emanuele
"""

# File: src/math_utils.py
import numpy as np

def q_mult(q1, q2):
    """
    Computes the product of two quaternions q1 (X) q2.
    Scalar-first convention: q = [q0, q1, q2, q3].
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    
    # Fast matrix implementation of the Hamilton product
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ], dtype=np.float64)

def q_conjugate(q):
    """
    Returns the conjugate of the quaternion q*.
    """
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)

def inertial_to_body(vector_inertial, q_B_A):
    """
    Transforms a vector from the Inertial frame (A) to the Body Frame (B).
    Operation: q* (X) r_A (X) q
    """
    # Transforms the 3D vector into a pure quaternion (scalar = 0)
    v_quat = np.array([0.0, vector_inertial[0], vector_inertial[1], vector_inertial[2]])
    
    q_conj = q_conjugate(q_B_A)
    
    # (q* (X) v) (X) q
    temp = q_mult(q_conj, v_quat)
    v_body_quat = q_mult(temp, q_B_A)
    
    # Returns only the vector part [x, y, z]
    return v_body_quat[1:4]

def body_to_inertial(vector_body, q_B_A):
    """
    Transforms a vector from the Body Frame (B) to the Inertial frame (A).
    Operation: q (X) r_B (X) q*
    """
    v_quat = np.array([0.0, vector_body[0], vector_body[1], vector_body[2]])
    
    q_conj = q_conjugate(q_B_A)
    
    # (q (X) v) (X) q*
    temp = q_mult(q_B_A, v_quat)
    v_inertial_quat = q_mult(temp, q_conj)
    
    # Returns only the vector part [x, y, z]
    return v_inertial_quat[1:4]

def cartesian_to_keplerian(r_vec, v_vec, mu):
    """
    Converts Cartesian state vectors to classical Keplerian orbital elements.
    
    Inputs:
        r_vec : numpy array (3,) - Position vector in ACI [m]
        v_vec : numpy array (3,) - Velocity vector in ACI [m/s]
        mu    : float - Standard gravitational parameter of the central body [m^3/s^2]
        
    Outputs:
        a  : Semi-major axis [m]
        e  : Eccentricity magnitude [-]
        i  : Inclination [rad]
        RAAN : Right Ascension of the Ascending Node [rad]
        arg_p: Argument of Periapsis [rad]
        nu : True Anomaly [rad]
    """
    r = np.linalg.norm(r_vec)
    v = np.linalg.norm(v_vec)
    
    # 1. Specific angular momentum vector
    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec)
    
    # 2. Line of nodes vector (intersection of equatorial and orbital planes)
    K = np.array([0.0, 0.0, 1.0])
    n_vec = np.cross(K, h_vec)
    n = np.linalg.norm(n_vec)
    
    # 3. Eccentricity vector (points towards periapsis)
    e_vec = (1 / mu) * ((v**2 - mu / r) * r_vec - np.dot(r_vec, v_vec) * v_vec)
    e = np.linalg.norm(e_vec)
    
    # 4. Specific mechanical energy
    eps = (v**2 / 2) - (mu / r)
    
    # 5. Semi-major axis
    if abs(eps) > 1e-10:
        a = -mu / (2 * eps)
    else:
        a = np.inf # Parabolic orbit
        
    # 6. Inclination
    if h > 1e-10:
        # np.clip prevents arccos domain errors due to floating-point noise exceeding 1.0 or -1.0
        i = np.arccos(np.clip(h_vec[2] / h, -1.0, 1.0))
    else:
        i = 0.0 # Rectilinear orbit singularity: no orbital plane exists
    
    # 7. Right Ascension of Ascending Node (RAAN or Omega)
    if n != 0:
        RAAN = np.arccos(n_vec[0] / n)
        if n_vec[1] < 0:
            RAAN = 2 * np.pi - RAAN
    else:
        RAAN = 0.0 # Equatorial orbit singularity
        
    # 8. Argument of Periapsis (omega)
    if n != 0 and e != 0:
        arg_p = np.arccos(np.clip(np.dot(n_vec, e_vec) / (n * e), -1.0, 1.0))
        if e_vec[2] < 0:
            arg_p = 2 * np.pi - arg_p
    else:
        arg_p = 0.0 # Circular or equatorial orbit singularity
        
    # 9. True Anomaly (nu)
    if e != 0:
        nu = np.arccos(np.clip(np.dot(e_vec, r_vec) / (e * r), -1.0, 1.0))
        if np.dot(r_vec, v_vec) < 0:
            nu = 2 * np.pi - nu
    else:
        # For circular orbits, set anomaly relative to ascending node or X-axis
        if n != 0:
            nu = np.arccos(np.clip(np.dot(n_vec, r_vec) / (n * r), -1.0, 1.0))
            if r_vec[2] < 0:
                nu = 2 * np.pi - nu
        else:
            nu = np.arccos(r_vec[0] / r)
            if r_vec[1] < 0:
                nu = 2 * np.pi - nu

    return a, e, i, RAAN, arg_p, nu