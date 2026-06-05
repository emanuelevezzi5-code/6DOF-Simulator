# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 22:43:23 2026

@author: Emanuele
"""

import numpy as np
from scipy.integrate import solve_ivp

def euler_step(spacecraft, dt):
    """
    Executes a single 1st-order Euler integration step.
    Fastest, but lowest precision.
    """
    original_state = spacecraft.state.copy()
    
    # K1: Derivative evaluated at the beginning of the interval
    k1 = spacecraft.compute_derivatives()
    
    # Calculate the final state
    new_state = original_state + dt * k1
    
    # Restore the spacecraft's internal state
    spacecraft.state = original_state
    
    return new_state

def rk2_step(spacecraft, dt):
    """
    Executes a single 2nd-order Runge-Kutta integration step (Midpoint method).
    """
    original_state = spacecraft.state.copy()
    
    # K1: Derivative evaluated at the beginning of the interval
    k1 = spacecraft.compute_derivatives()
    
    # K2: Derivative evaluated at the midpoint
    spacecraft.state = original_state + 0.5 * dt * k1
    k2 = spacecraft.compute_derivatives()
    
    # Calculate the final state
    new_state = original_state + dt * k2
    
    # Restore the spacecraft's internal state
    spacecraft.state = original_state
    
    return new_state

def rk4_step(spacecraft, dt):
    """
    Executes a single 4th-order Runge-Kutta (RK4) integration step.
    """
    # 1. Save the original state to avoid corrupting it during intermediate calculations
    original_state = spacecraft.state.copy()
    
    # K1: Derivative evaluated at the beginning of the interval
    k1 = spacecraft.compute_derivatives()
    
    # K2: Derivative evaluated at the midpoint of the interval, using k1
    spacecraft.state = original_state + 0.5 * dt * k1
    k2 = spacecraft.compute_derivatives()
    
    # K3: Derivative evaluated at the midpoint of the interval, using k2
    spacecraft.state = original_state + 0.5 * dt * k2
    k3 = spacecraft.compute_derivatives()
    
    # K4: Derivative evaluated at the end of the interval, using k3
    spacecraft.state = original_state + dt * k3
    k4 = spacecraft.compute_derivatives()
    
    # 2. Calculate the final state using the RK4 weighted average
    new_state = original_state + (dt / 6.0) * (k1 + 2.0*k2 + 2.0*k3 + k4)
    
    # 3. Restore the spacecraft's internal state (it will be updated in the main loop)
    spacecraft.state = original_state
    
    return new_state

def rk45_step(spacecraft, dt):
    """
    Executes an adaptive step using the Dormand-Prince RK45 method via SciPy.
    The integrator will dynamically sub-step within the GNC dt window if the 
    dynamics require higher precision.
    """
    original_state = spacecraft.state.copy()

    # Define the ODE function compatible with scipy solve_ivp: fun(t, y)
    def state_derivative(t, y):
        spacecraft.state = y
        return spacecraft.compute_derivatives()

    # Run the adaptive RK45 integrator over the [0, dt] window.
    # We assume forces/torques are held constant (Zero-Order Hold) by the GNC.
    # rtol and atol control the precision. 1e-6 and 1e-9 are standard aerospace tolerances.
    result = solve_ivp(
        fun=state_derivative,
        t_span=(0.0, dt),
        y0=original_state,
        method='RK45',
        rtol=1e-6,
        atol=1e-9
    )

    # Restore the internal state object to avoid side effects
    spacecraft.state = original_state

    # solve_ivp returns all intermediate sub-steps it took. We only want the final state.
    new_state = result.y[:, -1]

    return new_state

def step_integrator(spacecraft, dt, method='rk4'):
    """
    Router function to select and execute the numerical integration scheme.
    Defaulted to rk45 for high fidelity.
    """
    if method == 'rk45':
        return rk45_step(spacecraft, dt)
    elif method == 'rk4':
        return rk4_step(spacecraft, dt)
    elif method == 'rk2':
        return rk2_step(spacecraft, dt)
    elif method == 'euler':
        return euler_step(spacecraft, dt)
    else:
        raise ValueError(f"Unknown integration method: {method}")