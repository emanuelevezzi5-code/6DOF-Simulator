# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 22:11:13 2026

@author: Emanuele
"""
import numpy as np

class NavigationSystem:
    """
    Navigation module with an Exponential Moving Average (EMA) low-pass filter
    to prevent control chatter from high-frequency sensor noise.
    """
    def __init__(self, attitude_noise_std=1e-4, rate_noise_std=1e-5, alpha=0.05):
        self.att_std = attitude_noise_std
        self.rate_std = rate_noise_std
        
        # EMA Filter parameter (0 < alpha <= 1)
        # Lower alpha = stronger filtering but more signal delay
        self.alpha = alpha
        
        # Internal states for the filter
        self.is_first_step = True
        self.q_filtered = np.zeros(4)
        self.w_filtered = np.zeros(3)

    def estimate_attitude(self, true_state):
        q_true = true_state[6:10]
        w_true = true_state[10:13]

        # 1. Simulate Raw Sensor Noise
        w_noisy = w_true + np.random.normal(0, self.rate_std, 3)
        q_noisy = q_true + np.random.normal(0, self.att_std, 4)
        q_noisy = q_noisy / np.linalg.norm(q_noisy)

        # 2. Initialization on first run
        if self.is_first_step:
            self.q_filtered = q_noisy
            self.w_filtered = w_noisy
            self.is_first_step = False
            return self.q_filtered, self.w_filtered

        # 3. Apply Low-Pass Filter (EMA)
        # Filter angular velocities directly
        self.w_filtered = self.alpha * w_noisy + (1.0 - self.alpha) * self.w_filtered
        
        # Filter quaternions (NLERP - Normalized Linear Interpolation)
        # Computationally cheaper than SLERP and effective for small high-frequency noise
        q_interp = self.alpha * q_noisy + (1.0 - self.alpha) * self.q_filtered
        self.q_filtered = q_interp / np.linalg.norm(q_interp)

        return self.q_filtered, self.w_filtered