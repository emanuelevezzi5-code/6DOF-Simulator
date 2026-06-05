# -*- coding: utf-8 -*-
"""
Emergency script to regenerate the Mission Summary starting from a telemetry CSV.
"""
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime, timedelta
from src.data_loader import load_actuator_config, load_geometry_config

def main():
    parser = argparse.ArgumentParser(description="Recover Mission Summary from CSV")
    parser.add_argument('--csv', type=str, required=True, help="Path to the sim_data.csv file (e.g., results/test_01/sim_data.csv)")
    parser.add_argument('--sc', type=str, default='CubeSat', help="Spacecraft used")
    parser.add_argument('--profile', type=str, default='body_hovering')
    parser.add_argument('--cameraside', type=str, default='+Y')
    parser.add_argument('--hx', type=float, default=725.0)
    parser.add_argument('--hy', type=float, default=0.0)
    parser.add_argument('--hz', type=float, default=0.0)
    parser.add_argument('--utcstart', type=str, default="2038-06-01T12:00:00", help="Start date in UTC: YYYY-MM-DDTHH:MM:SS")
    args = parser.parse_args()

    # 1. Data Loading
    print(f"Reading telemetry from: {args.csv}...")
    df = pd.read_csv(args.csv)
    
    # Extract the run directory name from the CSV path
    run_dir = os.path.basename(os.path.dirname(args.csv))
    if not run_dir or run_dir == "results":
        run_dir = "recovered_run"
    
    config_file = "data/spacecraft_config.xlsx"
    rw_max_mom, max_thrust_limit, thruster_isp, rw_idle_power_W, torque_to_power_k, main_valve_power_W, rcs_valve_power_W, prop_fraction, mib_N = load_actuator_config(config_file, args.sc)
    main_off, rcs_imb, rcs_arm = load_geometry_config(config_file, args.sc)

    # 2. Global Variables Reconstruction
    t = df['time'].iloc[-1]
    dt = df['time'].iloc[1] - df['time'].iloc[0]
    initial_wet_mass = df['Total_Mass'].iloc[0]
    prop_mass_capacity = initial_wet_mass * prop_fraction
    
    total_dv = df['Total_DV'].iloc[-1]
    consumed_prop = df['Consumed_Prop'].iloc[-1]
    final_r = np.linalg.norm(df[['rx', 'ry', 'rz']].iloc[-1].values)
    final_v = np.linalg.norm(df[['vx', 'vy', 'vz']].iloc[-1].values)

    # --- START OF ORIGINAL MISSION SUMMARY BLOCK ---
    summary_file = "results/mission_summary.xlsx"
    safety_margin = 1.5 
    sim_days = t / 86400.0
    total_rcs_dumps = df['rcs_flag'].sum() 
    
    # Eclipse
    eclipse_steps = np.sum(df['eclipse_factor'] == 0.0)
    total_eclipse_time_min = (eclipse_steps * dt) / 60.0
    
    # Power
    rw_power = rw_idle_power_W + (df['Tx_cmd'].abs() + df['Ty_cmd'].abs() + df['Tz_cmd'].abs()) * torque_to_power_k
    main_power = (df['F_mag'] > 1e-5).astype(float) * main_valve_power_W
    rcs_power = df['rcs_flag'].astype(float) * rcs_valve_power_W
    avg_actuator_power_W = (rw_power + main_power + rcs_power).mean()
    
    # Hardware Limits
    f_max = df['F_mag'].max()
    t_max = df[['Tx_cmd', 'Ty_cmd', 'Tz_cmd']].abs().max().max()
    h_max = np.max(np.linalg.norm(df[['hx_rw', 'hy_rw', 'hz_rw']].values, axis=1))
    
    saturation_mask = df['F_mag'] >= (max_thrust_limit * 0.98)
    valve_saturation_pct = (np.sum(saturation_mask) / len(df)) * 100.0
    
    # Steady State Analysis
    steady_state_idx = int(len(df) * 0.1)
    df_steady = df.iloc[steady_state_idx:] if len(df) > 10 else df
    hover_mask = (df_steady['F_mag'] > 1e-5) & (df_steady['F_mag'] < (f_max * 0.95))
    f_hover = df_steady.loc[hover_mask, 'F_mag']
    f_hover_mean = f_hover.mean() if not f_hover.empty else 0.0
    f_hover_min = f_hover.min() if not f_hover.empty else 0.0
    
    # Valve Cycles
    is_firing = df['F_mag'] > 1e-5
    valve_cycles = (is_firing != is_firing.shift(1)) & is_firing
    total_valve_cycles = int(valve_cycles.sum())
    
    # Pointing Error
    cam_vecs = {'+X': [1,0,0], '-X': [-1,0,0], '+Y': [0,1,0], '-Y': [0,-1,0], '+Z': [0,0,1], '-Z': [0,0,-1]}
    v_cam_body = np.array(cam_vecs[args.cameraside])
    max_pointing_err_deg = 0.0
    pointing_errors = []
    
    if len(df_steady) > 0:
        q_vals = df_steady[['q0', 'q1', 'q2', 'q3']].values
        r_vals = df_steady[['rx', 'ry', 'rz']].values
        for q, r in zip(q_vals, r_vals):
            r_norm = np.linalg.norm(r)
            if r_norm < 1e-6: continue
            nadir_aci = -r / r_norm
            q0, q_vec = q[0], q[1:4]
            t_vec = 2.0 * np.cross(q_vec, v_cam_body)
            cam_aci = v_cam_body + q0 * t_vec + np.cross(q_vec, t_vec)
            cos_theta = np.clip(np.dot(cam_aci, nadir_aci), -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cos_theta))
            pointing_errors.append(angle_deg)
            if angle_deg > max_pointing_err_deg: max_pointing_err_deg = angle_deg
                
    mean_pointing_err_deg = np.mean(pointing_errors) if pointing_errors else 0.0
    
    # RCS Desat
    rcs_events = df[df['rcs_flag'] == 1].index
    h_dump_max = 0.0
    if len(rcs_events) > 0:
        h_dumps = [np.linalg.norm(df.loc[idx-1, ['hx_rw', 'hy_rw', 'hz_rw']]) for idx in rcs_events if idx > 0]
        if h_dumps: h_dump_max = max(h_dumps)
            
    rcs_thrust_req = (h_dump_max / 2.0) / rcs_arm if (h_dump_max > 0 and rcs_arm > 0) else 0.0
    fuel_used_pct = (consumed_prop / prop_mass_capacity) * 100.0 if prop_mass_capacity > 0 else 0.0
    
    # --- Calculate Mission End UTC ---
    time_format = "%Y-%m-%dT%H:%M:%S"
    start_dt = datetime.strptime(args.utcstart, time_format)
    end_dt = start_dt + timedelta(seconds=t)
    sim_end_utc = end_dt.strftime(time_format)
    
    mission_data = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " (RECOVERED)",
        "Run_Directory": run_dir,
        "Sim_Start_UTC": args.utcstart,
        "Sim_End_UTC": sim_end_utc,
        "Spacecraft": args.sc,
        "Profile": args.profile,
        "Target_Face": args.cameraside,
        "Sim_Duration_s": round(t, 2),
        "Sim_Days": round(sim_days, 4),
        "Target_X_m": args.hx, 
        "Target_Y_m": args.hy, 
        "Target_Z_m": args.hz,
        "Final_Dist_ACI_m": round(final_r, 2),
        "Final_Vel_ACI_m_s": round(final_v, 5),
        "Sim_Total_DV_m_s": round(total_dv, 5),
        "Sim_Propellant_kg": round(consumed_prop, 6),
        "Sim_RCS_Desats": int(total_rcs_dumps),
        "Total_Eclipse_min": round(total_eclipse_time_min, 2),
        "Avg_Actuator_Power_W": round(avg_actuator_power_W, 2),
        "Fuel_Consumed_pct": round(fuel_used_pct, 2),
        "Initial_Prop_Mass_kg": round(prop_mass_capacity, 2),
        "Valve_Saturation_pct": round(valve_saturation_pct, 2),
        "Max_Pointing_Err_deg": round(max_pointing_err_deg, 4),
        "Mean_Pointing_Err_deg": round(mean_pointing_err_deg, 4),
        "Total_Valve_Cycles": total_valve_cycles,
        "Max_Thrust_Required_N": f_max * safety_margin,
        "Max_RW_Torque_Nm": t_max * safety_margin,
        "Max_RW_Momentum_Nms": h_max * safety_margin,
        "Mean_Hover_Thrust_mN": f_hover_mean * 1000.0,
        "Min_Hover_Thrust_mN": f_hover_min * 1000.0,
        "Min_Impulse_Bit_mNs": (f_hover_min * dt) * 1000.0,
        "Max_Dump_Momentum_Nms": h_dump_max,
        "Required_RCS_Thrust_mN": rcs_thrust_req * 1000.0
    }
    
    summary_df = pd.DataFrame([mission_data])
    
    try:
        if os.path.exists(summary_file):
            existing_df = pd.read_excel(summary_file)
            combined_df = pd.concat([existing_df, summary_df], ignore_index=True)
            final_cols = list(mission_data.keys()) + [c for c in existing_df.columns if c not in mission_data.keys()]
            combined_df = combined_df[final_cols]
        else:
            combined_df = summary_df
            
        with pd.ExcelWriter(summary_file, engine='openpyxl') as writer:
            combined_df.to_excel(writer, index=False, sheet_name='Mission_Data')
            worksheet = writer.sheets['Mission_Data']
            for i, col in enumerate(combined_df.columns):
                max_len = max(combined_df[col].astype(str).map(len).max(), len(str(col)))
                col_letter = worksheet.cell(row=1, column=i+1).column_letter
                worksheet.column_dimensions[col_letter].width = max_len + 2

        print(f"\n[SUCCESS] Data successfully recovered and saved in {summary_file}")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Is the Excel file closed? Details: {e}")

if __name__ == "__main__":
    main()