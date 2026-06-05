# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 2026
"""

# File: src/environment.py
import numpy as np
import spiceypy as spice
from scipy.special import lpmn
import math

class Environment:
    def __init__(self, kernel_dir="data/kernels/"):
        """
        Initialize the dynamical environment loading SPICE data and 
        asteroid physical parameters into memory.
        """
        self.mu = 6.67  # Gravitational parameter translated to 6.67 m^3/s^2
        self.R_ref = 225.0    # Reference radius of the asteroid in METERS
        
        # Load SPICE kernels
        spice.furnsh(f"{kernel_dir}naif0012.tls")       
        spice.furnsh(f"{kernel_dir}de432s.bsp")         
        spice.furnsh(f"{kernel_dir}2008_ev5.bsp")       
        
        # Asteroid's rotational data (3.725 hours)
        period_sec = 3.725 * 3600.0
        self.omega_ast = (2.0 * np.pi) / period_sec

        self.asteroid_id = '20341843'
        
        # Spherical Harmonics Coefficients (Llanos et al., Table 3)
        # We store them in a matrix format for fast array operations.
        # Max degree (N) and order (M) = 4
        self.N_max = 4
        self.C = np.zeros((self.N_max + 1, self.N_max + 1))
        self.S = np.zeros((self.N_max + 1, self.N_max + 1))
        
        # Populating the matrix with values from the paper
        self.C[2, 0] = -9.89732e-3
        self.C[2, 1] = -1.11327e-4; self.S[2, 1] =  7.62812e-5
        self.C[2, 2] =  1.73162e-3; self.S[2, 2] =  4.92091e-5
        
        self.C[3, 0] = -4.09758e-3
        self.C[3, 1] =  4.39585e-4; self.S[3, 1] =  7.18890e-4
        self.C[3, 2] = -2.80316e-3; self.S[3, 2] = -2.53398e-3
        self.C[3, 3] =  1.82728e-4; self.S[3, 3] = -1.08893e-3
        
        self.C[4, 0] =  5.82646e-3; self.S[4, 0] = 0
        self.C[4, 2] = -1.22417e-5; # S42 not provided in the paper
        self.C[4, 4] =  5.35451e-7; # S44 not provided in the paper
        
        # --- GRAVITY COEFFICIENTS DE-NORMALIZATION ---
        # The spherical harmonics coefficients (C_nm, S_nm) provided in Llanos et al. 
        # are fully normalized (standard geodetic format).
        # However, SciPy's lpmn() function computes UNNORMALIZED associated Legendre polynomials.
        # Multiplying an unnormalized polynomial by a normalized coefficient causes a severe 
        # mathematical mismatch, artificially inflating the gravitational acceleration and 
        # pumping fake kinetic energy into the orbit.
        # 
        # To fix this, we multiply the paper's normalized coefficients by the standard 
        # normalization factor N_nm to convert them into unnormalized coefficients.
        
        for n in range(2, self.N_max + 1):
            for m in range(0, n + 1):
                delta_0m = 1 if m == 0 else 0
                
                # Standard geodetic normalization factor equation
                N_nm = math.sqrt( (math.factorial(n - m) * (2 * n + 1) * (2 - delta_0m)) / math.factorial(n + m) )
                
                self.C[n, m] = self.C[n, m] * N_nm
                self.S[n, m] = self.S[n, m] * N_nm

        # Base epoch for the simulation (translate relative 't' to absolute ET)
        self.start_et = spice.str2et('2038-06-01T12:00:00')

    def __del__(self):
        spice.kclear()

    def get_ephemeris_time(self, utc_string):
        return spice.str2et(utc_string)

    def get_sun_vector_aci(self, et):
        pos_km, _ = spice.spkpos('SUN', et, 'J2000', 'NONE', self.asteroid_id)
        return np.array(pos_km, dtype=np.float64) * 1000.0
    
    def get_eclipse_factor(self, r_aci, r_sun_aci):
        """
        Cylindrical shadow model for the 2008 EV5 asteroid.
        Returns 0.0 (total eclipse) or 1.0 (full illumination).
        """
        r_sun_norm = np.linalg.norm(r_sun_aci)
        if r_sun_norm == 0:
            return 1.0
            
        u_sun = r_sun_aci / r_sun_norm
        
        # Projection of the position vector along the Sun's direction
        # Negative values indicate the spacecraft is on the "night" hemisphere
        x_proj = np.dot(r_aci, u_sun)
        
        if x_proj >= 0:
            # Spacecraft is between the asteroid and the Sun (day side)
            return 1.0
            
        # Calculate the perpendicular distance from the shadow cylinder axis
        r_norm = np.linalg.norm(r_aci)
        
        # Prevent negative square root due to numerical approximation errors
        dist_sq = max(0.0, r_norm**2 - x_proj**2) 
        d_perp = np.sqrt(dist_sq)
        
        # If the perpendicular distance is less than the asteroid's radius, it's in shadow
        if d_perp < self.R_ref:
            return 0.0  # Total eclipse (No SRP)
        else:
            return 1.0  # Outside the shadow cylinder (Sunlight)

    def get_rotation_matrix_aci_to_acaf(self, simulation_time_sec):
        theta = self.omega_ast * simulation_time_sec
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        return np.array([
            [ cos_t,  sin_t, 0.0],
            [-sin_t,  cos_t, 0.0],
            [   0.0,    0.0, 1.0]
        ], dtype=np.float64)

    def get_gravity_aci(self, r_aci, t):
        """
        Calculate the total gravitational acceleration:
        Asteroid (Point Mass + Full Harmonics up to Degree 4) + Sun (Third-Body Perturbation).
        """
        norm_r = np.linalg.norm(r_aci)
        if norm_r == 0:
            return np.zeros(3, dtype=np.float64)
            
        mu_si = self.mu
        
        # 1. ASTEROID GRAVITY (ACAF to ACI)
        R_aci_to_acaf = self.get_rotation_matrix_aci_to_acaf(t)
        r_acaf = np.dot(R_aci_to_acaf, r_aci)
        g_acaf = self._compute_full_harmonics(r_acaf, norm_r, mu_si)
        g_aci_ast = np.dot(R_aci_to_acaf.T, g_acaf)

        # 2. SUN THIRD-BODY PERTURBATION (ACI)
        mu_sun = 1.32712440018e20  # Sun's gravitational parameter in m^3/s^2
        
        # Trasla il tempo relativo t in Ephemeris Time assoluto
        et_current = self.start_et + t
        
        r_sun_aci = self.get_sun_vector_aci(et_current)    # Vector from Asteroid to Sun
        r_sc_sun = r_sun_aci - r_aci                       # Vector from Spacecraft to Sun
        
        norm_r_sun = np.linalg.norm(r_sun_aci)
        norm_r_sc_sun = np.linalg.norm(r_sc_sun)
        
        # Differential acceleration
        if norm_r_sun > 0 and norm_r_sc_sun > 0:
            g_sun = mu_sun * (r_sc_sun / norm_r_sc_sun**3 - r_sun_aci / norm_r_sun**3)
        else:
            g_sun = np.zeros(3, dtype=np.float64)

        return g_aci_ast + g_sun

    def get_mu(self):
        """Returns the asteroid gravitational parameter."""
        return self.mu

    def get_asteroid_dcm(self, current_et):
        """
        Returns the Direction Cosine Matrix (DCM) from Asteroid Body (ACAF) 
        to Inertial Frame (ACI).
        """
        # Convert absolute ephemeris time back to simulation relative time 't'
        t = current_et - self.start_et
        
        # The DCM from Body to Inertial is the transpose of Inertial to Body
        r_aci_to_acaf = self.get_rotation_matrix_aci_to_acaf(t)
        return r_aci_to_acaf.T

    def get_asteroid_omega(self, current_et):
        """
        Returns the asteroid's angular velocity vector in the Inertial ACI frame.
        """
        # For a simple rotation around the Z-axis, the vector is [0, 0, w]
        return np.array([0.0, 0.0, self.omega_ast], dtype=np.float64)

    def _compute_full_harmonics(self, r_acaf, r_norm, mu):
        """
        Computes the exact Cartesian gradient of the spherical harmonics potential.
        Converts Cartesian to Spherical, computes derivatives, and maps back to Cartesian.
        """
        x, y, z = r_acaf
        
        # 1. Cartesian to Spherical Coordinates
        # r_norm is the radial distance
        phi = np.arcsin(z / r_norm)  # Latitude (-pi/2 to pi/2)
        lam = np.arctan2(y, x)       # Longitude (-pi to pi)
        
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        
        # Prevent division by zero at the poles
        if cos_phi < 1e-10:
            cos_phi = 1e-10

        # FIX SINGOLARITA' POLARE: 
        # Impedisce all'argomento di essere esattamente 1.0 o -1.0 
        # per evitare che dP (derivata di Legendre) restituisca NaN in SciPy.
        sin_phi = np.clip(sin_phi, -0.99999999, 0.99999999)

        # 2. Associated Legendre Polynomials P_nm(sin_phi) and their derivatives
        P, dP = lpmn(self.N_max, self.N_max, sin_phi)
        
        # Accumulators for the partial derivatives of the potential V
        dV_dr = 0.0
        dV_dphi = 0.0
        dV_dlam = 0.0
        
        # 3. Double summation over degree n and order m
        for n in range(2, self.N_max + 1):
            r_ratio = (self.R_ref / r_norm)**n
            
            for m in range(0, n + 1):
                # Trigonometric terms for longitude
                cos_mlam = np.cos(m * lam)
                sin_mlam = np.sin(m * lam)
                
                # Coefficients combination
                C_S_term = self.C[n, m] * cos_mlam + self.S[n, m] * sin_mlam
                S_C_term = self.S[n, m] * cos_mlam - self.C[n, m] * sin_mlam
                
                # Radial derivative (gravity along the radius)
                dV_dr += r_ratio * (n + 1) * P[m, n] * C_S_term
                
                # Latitudinal derivative (gravity pushing North/South)
                # Note: dP from lpmn is wrt the argument (sin_phi). We need wrt phi.
                # dP_dphi = dP_d(sin_phi) * cos_phi
                dV_dphi += r_ratio * (dP[m, n] * cos_phi) * C_S_term
                
                # Longitudinal derivative (gravity pushing East/West)
                dV_dlam += r_ratio * m * P[m, n] * S_C_term

        # Finalize the partial spherical derivatives
        # Add the central point-mass term (-mu/r^2) to the radial component
        dV_dr = -(mu / r_norm**2) * (1.0 + dV_dr)
        dV_dphi = (mu / r_norm) * dV_dphi
        dV_dlam = (mu / r_norm) * dV_dlam

        # 4. Convert Spherical Gradient back to Cartesian Acceleration
        # Chain rule mapping from spherical unit vectors to Cartesian X, Y, Z
        ax = (dV_dr * cos_phi * np.cos(lam) - 
             (dV_dphi * sin_phi * np.cos(lam) / r_norm) - 
             (dV_dlam * np.sin(lam) / (r_norm * cos_phi)))
             
        ay = (dV_dr * cos_phi * np.sin(lam) - 
             (dV_dphi * sin_phi * np.sin(lam) / r_norm) + 
             (dV_dlam * np.cos(lam) / (r_norm * cos_phi)))
             
        az = (dV_dr * sin_phi + 
             (dV_dphi * cos_phi / r_norm))

        return np.array([ax, ay, az], dtype=np.float64)