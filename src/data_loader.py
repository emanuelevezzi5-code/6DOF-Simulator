# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 15:06:08 2026

@author: Emanuele
"""

# File: src/data_loader.py
import pandas as pd
import numpy as np

def load_spacecraft_config(excel_path, spacecraft_name):
    """
    Reads the Excel configuration file and extracts the inertial and 
    SRP (Solar Radiation Pressure) properties for a specific spacecraft.
    
    Parameters:
    excel_path (str): Path to the .xlsx file.
    spacecraft_name (str): Name of the spacecraft (e.g., 'Orbiter' or 'CubeSat').
                           Must match the entry in the Excel sheet.
                           
    Returns:
    mass (float): Mass in kg.
    inertia_tensor (numpy.ndarray): 3x3 Inertia matrix.
    srp_surfaces (list of dicts): Geometrical and optical data for SRP calculation.
    """
    
    # 1. Load Inertial Properties
    # Read the 'Inertia' sheet
    df_inertia = pd.read_excel(excel_path, sheet_name='Inertia')
    
    # Filter the row corresponding to our spacecraft
    row = df_inertia[df_inertia['Spacecraft'] == spacecraft_name]
    if row.empty:
        raise ValueError(f"Spacecraft '{spacecraft_name}' not found in the Inertia sheet.")
    
    row = row.iloc[0] # Get the first matched row as a Series
    mass = float(row['Mass_kg'])
    
    # Reconstruct the symmetric 3x3 inertia tensor
    inertia_tensor = np.array([
        [row['Ixx'], row['Ixy'], row['Ixz']],
        [row['Ixy'], row['Iyy'], row['Iyz']],
        [row['Ixz'], row['Iyz'], row['Izz']]
    ], dtype=np.float64)
    
    # 2. Load SRP Properties
    # Read the specific SRP sheet for this spacecraft
    srp_sheet_name = f'SRP_{spacecraft_name}'
    try:
        df_srp = pd.read_excel(excel_path, sheet_name=srp_sheet_name)
    except ValueError:
        raise ValueError(f"Sheet '{srp_sheet_name}' not found in {excel_path}.")
        
    srp_surfaces = []
    
    # Iterate through the table rows and build the list of dictionaries
    for index, s_row in df_srp.iterrows():
        surface_dict = {
            "name": str(s_row['Surface_Name']),
            "area": float(s_row['Area_m2']),
            "n_hat": np.array([s_row['nx'], s_row['ny'], s_row['nz']], dtype=np.float64),
            "r_q": np.array([s_row['rq_x'], s_row['rq_y'], s_row['rq_z']], dtype=np.float64),
            "rho_a": float(s_row['rho_a']),
            "rho_s": float(s_row['rho_s']),
            "rho_d": float(s_row['rho_d'])
        }
        
        # Normalize the n_hat vector to avoid mathematical errors in SRP if user inputs e.g., [1, 1, 0]
        norm = np.linalg.norm(surface_dict["n_hat"])
        if norm > 0:
            surface_dict["n_hat"] = surface_dict["n_hat"] / norm
            
        srp_surfaces.append(surface_dict)
        
    return mass, inertia_tensor, srp_surfaces

def load_initial_state(excel_path, spacecraft_name):
    """
    Reads the initial state (position, velocity, quaternions, angular velocity)
    from the 'Initial_State' sheet in the configuration file.
    """
    df_state = pd.read_excel(excel_path, sheet_name='Initial_State')
    
    sc_data = df_state[df_state['Spacecraft'] == spacecraft_name]
    
    if sc_data.empty:
        raise ValueError(f"Initial state for '{spacecraft_name}' not found in the Excel file.")
        
    state_values = sc_data.iloc[0, 1:].values.astype(np.float64)
    
    return state_values

def load_sensor_config(excel_path, spacecraft_name):
    """
    Reads the standard deviations for sensor noise (IMU and Star Tracker)
    from the 'Sensors' sheet in the configuration file.
    """
    df_sensors = pd.read_excel(excel_path, sheet_name='Sensors')
    sc_data = df_sensors[df_sensors['Spacecraft'] == spacecraft_name]
    
    if sc_data.empty:
        raise ValueError(f"Sensor configuration for '{spacecraft_name}' not found.")
        
    att_std = float(sc_data['star_tracker_std'].iloc[0])
    rate_std = float(sc_data['gyro_std'].iloc[0])
    
    return att_std, rate_std

def load_actuator_config(excel_path, spacecraft_name):
    """
    Reads actuator limits, Isp, electrical power properties, propellant fraction, MIB,
    and the new Dual-Stage RCS configuration for the Orbiter.
    """
    df_actuators = pd.read_excel(excel_path, sheet_name='Actuators')
    sc_data = df_actuators[df_actuators['Spacecraft'] == spacecraft_name]
    
    if sc_data.empty:
        raise ValueError(f"Actuator configuration for '{spacecraft_name}' not found in the 'Actuators' sheet.")
        
    rw_max_mom = float(sc_data['rw_max_momentum'].iloc[0])
    max_thrust_limit = float(sc_data['max_thrust'].iloc[0])
    isp = float(sc_data['isp'].iloc[0])
    
    try:
        rw_idle_W = float(sc_data['rw_idle_power_W'].iloc[0])
        rw_pow_k = float(sc_data['rw_power_k'].iloc[0])
        main_v_W = float(sc_data['main_valve_W'].iloc[0])
        rcs_v_W = float(sc_data['rcs_valve_W'].iloc[0])
        prop_pct = float(sc_data['prop_pct'].iloc[0])
        mib_N = float(sc_data['min_impulse_bit_N'].iloc[0])
        
    except KeyError:
        print(f"WARNING: Power, prop_pct, or MIB columns missing for {spacecraft_name}. Using defaults.")
        rw_idle_W, rw_pow_k, main_v_W, rcs_v_W, prop_pct = 1.5, 300.0, 15.0, 10.0, 0.4
        mib_N = 0.0

    # --- NEW: Read Dual-Stage RCS Hardware limits ---
    # We use .get() so it defaults to the standard limits if the columns don't exist (e.g., for CubeSat)
    # Note: We extract the first row (.iloc[0]) as a Series so .get() works correctly on the column names.
    sc_row = sc_data.iloc[0]
    
    rcs_config_dict = {
        'coarse_thrust': float(sc_row.get('RCS_Coarse_Thrust_N', max_thrust_limit)), 
        'fine_thrust': float(sc_row.get('RCS_Fine_Thrust_N', max_thrust_limit)),
        'coarse_mib': float(sc_row.get('RCS_Coarse_MIB_Ns', mib_N)),
        'fine_mib': float(sc_row.get('RCS_Fine_MIB_Ns', mib_N))
    }
    
    # Return 10 variables instead of 9
    return rw_max_mom, max_thrust_limit, isp, rw_idle_W, rw_pow_k, main_v_W, rcs_v_W, prop_pct, mib_N, rcs_config_dict

def load_geometry_config(excel_path, spacecraft_name):
    """
    Reads the structural offsets and misalignments from the 'Geometry' sheet.
    """
    df_geom = pd.read_excel(excel_path, sheet_name='Geometry')
    sc_data = df_geom[df_geom['Spacecraft'] == spacecraft_name]
    
    if sc_data.empty:
        raise ValueError(f"Geometry configuration for '{spacecraft_name}' not found in the 'Geometry' sheet.")
        
    main_offset = np.array([
        float(sc_data['main_off_x'].iloc[0]), 
        float(sc_data['main_off_y'].iloc[0]), 
        float(sc_data['main_off_z'].iloc[0])
    ], dtype=np.float64)
    
    rcs_imbalance = np.array([
        float(sc_data['rcs_imb_x'].iloc[0]), 
        float(sc_data['rcs_imb_y'].iloc[0]), 
        float(sc_data['rcs_imb_z'].iloc[0])
    ], dtype=np.float64)
    
    rcs_arm = float(sc_data['rcs_arm'].iloc[0])
    
    return main_offset, rcs_imbalance, rcs_arm