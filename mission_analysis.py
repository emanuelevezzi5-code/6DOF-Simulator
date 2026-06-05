# -*- coding: utf-8 -*-
"""
Mission extrapolation and hardware sizing script.
Includes detailed propulsion system requirements for real hardware selection.
"""
import pandas as pd
import numpy as np
import argparse
import os

def analyze_and_predict(csv_file, target_days, safety_margin, outdir):
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"[ERROR] File {csv_file} not found. Run the simulation first.")
        return

    # 1. Simulated Time Analysis
    t_simulated_sec = df['time'].iloc[-1]
    t_simulated_hours = t_simulated_sec / 3600.0
    t_simulated_days = t_simulated_hours / 24.0
    target_sec = target_days * 86400.0
    
    warning_msg = ""
    if t_simulated_hours < 3.725:
        warning_msg = (
            "\n[WARNING] Simulated time is less than one asteroid rotation (3.725 h).\n"
            "Extrapolation might miss periodic environmental perturbations!\n"
        )
        print(warning_msg)
        
    # 2. Ground Truth Data Extraction (from simulation)
    f_max = df['F_mag'].max()
    t_max = df[['Tx_cmd', 'Ty_cmd', 'Tz_cmd']].abs().max().max()
    h_max = np.max(np.linalg.norm(df[['hx_rw', 'hy_rw', 'hz_rw']].values, axis=1))
    
    sim_dv = df['Total_DV'].iloc[-1]
    sim_prop = df['Consumed_Prop'].iloc[-1]
    sim_desats = df['rcs_flag'].sum()

    # 3. Linear Extrapolation (discarding the first 10% transient)
    steady_state_idx = int(len(df) * 0.1)
    df_steady = df.iloc[steady_state_idx:]
    
    if len(df_steady) < 2:
        print("[ERROR] Not enough data to compute steady-state extrapolation.")
        return
        
    dt_steady = df_steady['time'].iloc[-1] - df_steady['time'].iloc[0]
    
    # Check to prevent division by zero if simulation is too short
    if dt_steady <= 0:
        dt_steady = 1.0 

    dv_rate = (df_steady['Total_DV'].iloc[-1] - df_steady['Total_DV'].iloc[0]) / dt_steady
    prop_rate = (df_steady['Consumed_Prop'].iloc[-1] - df_steady['Consumed_Prop'].iloc[0]) / dt_steady
    desat_rate = sim_desats / t_simulated_sec

    pred_dv = dv_rate * target_sec
    pred_prop = prop_rate * target_sec
    pred_desats = int(desat_rate * target_sec)

    # 4. PROPULSION SIZING LOGIC (Hardware Specs Extraction)
    # 4a. Hovering / Translational continuous thrust limits
    # Exclude zero-thrust gaps and max saturation peaks to find the true modulation requirement
    hover_mask = (df_steady['F_mag'] > 1e-5) & (df_steady['F_mag'] < (f_max * 0.95))
    f_hover = df_steady.loc[hover_mask, 'F_mag']
    
    f_hover_mean = f_hover.mean() if not f_hover.empty else 0.0
    f_hover_min = f_hover.min() if not f_hover.empty else 0.0
    
    # 4b. RCS Desaturation Thruster Specs
    rcs_events = df[df['rcs_flag'] == 1].index
    h_dump_max = 0.0
    h_dump_avg = 0.0
    
    if len(rcs_events) > 0:
        h_dumps = []
        for idx in rcs_events:
            # Get the exact momentum stored right before the RCS fired
            if idx > 0:
                h_val = np.linalg.norm([df.loc[idx-1, 'hx_rw'], 
                                        df.loc[idx-1, 'hy_rw'], 
                                        df.loc[idx-1, 'hz_rw']])
                h_dumps.append(h_val)
        
        if h_dumps:
            h_dump_max = max(h_dumps)
            h_dump_avg = np.mean(h_dumps)

    # Standard hardware assumptions for a 12U CubeSat
    L_arm = 0.15 # [m] Lever arm for RCS thrusters from CoM
    t_dump = 2.0 # [s] Target burn time to desaturate wheels
    rcs_thrust_req = (h_dump_max / t_dump) / L_arm if h_dump_max > 0 else 0.0

    # 5. Report Generation
    report = []
    if warning_msg:
        report.append(warning_msg)
        
    report.append("="*65)
    report.append(" MISSION GNC & PROPULSION REPORT ")
    report.append("="*65)
    
    report.append(f"\n--- 1. HARDWARE PEAK AUTHORITY (Includes Margin: x{safety_margin}) ---")
    report.append("    (Peak values do not scale with mission duration)")
    report.append(f" -> Max Thruster Output Required : {f_max * safety_margin:.5e} N")
    report.append(f" -> Max Reaction Wheel Torque    : {t_max * safety_margin:.5e} Nm")
    report.append(f" -> Max Momentum Storage Req.    : {h_max * safety_margin:.5e} Nms")

    report.append(f"\n--- 2. SIMULATION GROUND TRUTH ({t_simulated_days:.2f} Days Simulated) ---")
    report.append(f" -> Actual Delta-V Consumed      : {sim_dv:.5f} m/s")
    report.append(f" -> Actual Propellant Burned     : {sim_prop:.5f} kg")
    report.append(f" -> Actual RCS Desat Events      : {sim_desats} times")

    report.append(f"\n--- 3. MISSION EXTRAPOLATION ({target_days} Days Target) ---")
    report.append("    (Secular projection based on steady-state rates)")
    report.append(f" -> Estimated Total Delta-V      : {pred_dv:.3f} m/s")
    report.append(f" -> Estimated Total Propellant   : {pred_prop:.3f} kg")
    report.append(f" -> Estimated RCS Desat Events   : {pred_desats} times")
    
    report.append("\n--- 4. PROPULSION SIZING (HARDWARE SPECIFICATIONS) ---")
    report.append("    (Data extracted for actual thruster procurement)")
    if f_hover_mean > 0:
        report.append(" [MAIN ENGINE - TRANSLATION & HOVERING]")
        report.append(f" -> Steady-State Avg Thrust    : {f_hover_mean*1000:.2f} mN")
        report.append(f" -> Min Throttle Resolution    : {f_hover_min*1000:.2f} mN  (If Electric/Proportional)")
        report.append(f" -> Min Impulse Bit (MIB)      : {f_hover_min * 0.1 * 1000:.4f} mN*s (If Pulsed, assuming 10Hz/0.1s valve)")
    else:
        report.append(" [MAIN ENGINE] No stable continuous thrust phase detected (Bang-Bang or Ballistic).")

    report.append("\n [RCS - REACTION WHEEL DESATURATION]")
    if h_dump_max > 0:
        report.append(f" -> Max Momentum to Dump       : {h_dump_max:.5f} Nms")
        report.append(f" -> Torque Required ({t_dump}s burn): {h_dump_max / t_dump:.5f} Nm")
        report.append(f" -> Min RCS Thrust Required    : {rcs_thrust_req*1000:.2f} mN  (Assuming {L_arm}m lever arm)")
    else:
        report.append(" -> No desaturation events triggered during this simulation.")
        
    report.append("="*65)

    # Join the report lines and print to console
    full_report_text = "\n".join(report)
    print(full_report_text)

    # 6. File Export
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        out_file = os.path.join(outdir, "mission_report.txt")
        with open(out_file, "w") as f:
            f.write(full_report_text)
        print(f"\n[INFO] Report saved to {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze simulation data and extrapolate mission requirements.")
    parser.add_argument('--file', type=str, default="results/sim_data.csv", help="Path to the simulation CSV file")
    parser.add_argument('--days', type=float, default=180, help="Number of days to extrapolate the mission")
    parser.add_argument('--margin', type=float, default=1.5, help="Safety margin for peak hardware sizing")
    parser.add_argument('--outdir', type=str, default="results", help="Directory to save the text report")
    
    args = parser.parse_args()
    
    analyze_and_predict(
        csv_file=args.file, 
        target_days=args.days, 
        safety_margin=args.margin, 
        outdir=args.outdir
    )