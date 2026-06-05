# -*- coding: utf-8 -*-
"""
Monte Carlo Dispersion Analysis for GNC Validation.
Executes multiple simulation runs injecting Gaussian noise into 
the target conditions to stress-test the translational controller.
"""
import subprocess
import pandas as pd
import numpy as np
import os
import time

def run_montecarlo(num_runs=50):
    print(f"Starting Monte Carlo analysis with {num_runs} runs...")
    
    # Data storage for statistical analysis
    results = []
    
    for i in range(num_runs):
        # 1. Inject dispersion
        # Perturbing the target hovering position with a standard deviation of 15 meters
        # to simulate injection errors or ephemeris uncertainty.
        hx_target = np.random.normal(725.0, 15.0)
        hy_target = np.random.normal(0.0, 15.0)
        hz_target = np.random.normal(0.0, 15.0)
        
        # 2. Command execution
        output_file = f"results/mc_run_{i}.csv"
        cmd = [
            "python", "main.py",
            "--sc", "CubeSat",
            "--profile", "body_hovering",   # Force the GNC hovering profile
            "--hx", str(hx_target),         # Pass target X to Guidance
            "--hy", str(hy_target),         # Pass target Y to Guidance
            "--hz", str(hz_target),         # Pass target Z to Guidance
            "--end_x", str(hx_target),      # Pass target X for Termination check
            "--end_y", str(hy_target),      # Pass target Y for Termination check
            "--end_z", str(hz_target),      # Pass target Z for Termination check
            "--end_tol", "2.0",
            "--duration", "86400",          # 1 day timeout failsafe
            "--output", output_file
        ]
        
        # 3. Analyze the output of the single run
        try:
            df = pd.read_csv(output_file)
            final_dv = df['Total_DV'].iloc[-1]
            final_prop = df['Consumed_Prop'].iloc[-1]
            
            target_vec = np.array([hx_target, hy_target, hz_target])
            final_pos = df[['rx', 'ry', 'rz']].iloc[-1].values
            dist_error = np.linalg.norm(final_pos - target_vec)
            
            # Mission is a success if the spacecraft settles within 2.5 meters of the moving target
            success = 1 if dist_error <= 2.5 else 0
            
            results.append({
                'Run': i+1,
                'Target_X': hx_target,
                'Final_DV': final_dv,
                'Consumed_Prop': final_prop,
                'Distance_Error': dist_error,
                'Success': success
            })
            
            status = "SUCCESS" if success else "FAILED"
            print(f"Run {i+1:02d} | {status} | Error: {dist_error:.2f} m | DV: {final_dv:.3f} m/s")
            
            # Clean up heavy CSV files to save disk space
            os.remove(output_file)
            
        except Exception as e:
            print(f"Run {i+1} failed to process: {e}")
            
    # 4. Statistical Summary
    if not results:
        print("Analysis failed. No valid runs completed.")
        return
        
    df_res = pd.DataFrame(results)
    df_res.to_csv("results/montecarlo_summary.csv", index=False)
    
    success_rate = (df_res['Success'].sum() / len(results)) * 100
    mean_dv = df_res['Final_DV'].mean()
    p99_dv = np.percentile(df_res['Final_DV'], 99)
    worst_prop = df_res['Consumed_Prop'].max()
    
    print("\n" + "="*45)
    print(" MONTE CARLO GNC ANALYSIS COMPLETE")
    print("="*45)
    print(f"Total Runs:              {len(results)}")
    print(f"Controller Success Rate: {success_rate:.1f}%")
    print(f"Mean Delta-V:            {mean_dv:.3f} m/s")
    print(f"99th Percentile Delta-V: {p99_dv:.3f} m/s")
    print(f"Worst Case Propellant:   {worst_prop:.3f} kg")
    print("="*45)

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    # Start with 50 runs. Increase to 500 for final validation.
    run_montecarlo(num_runs=50)