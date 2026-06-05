# -*- coding: utf-8 -*-
"""
Data visualization script for the 2008 EV5 spacecraft simulation.
Includes 3D/Planar trajectory, Position/Distance analysis, Velocity analysis, 
Quaternions, Angular Rates, GNC actuator effort, Propulsion Delta-V analysis, 
and Keplerian Orbital Elements.
Comments and labels are strictly in English.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import os
import argparse

# Force globally dotted grid lines for all plots
plt.rcParams['grid.linestyle'] = ':'

# Import the Keplerian conversion math
from src.math_utils import cartesian_to_keplerian

def plot_simulation_results(csv_file="results/sim_data.csv", outdir=None, mu=6.67):
    """
    Reads the telemetry, processes the GNC/Orbital data and generates the diagnostic figures.
    mu is set to 6.67 by default (Asteroid 2008 EV5 gravitational parameter).
    """
    # 1. Load data
    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"Error: Could not find {csv_file}. Run the simulation first.")
        return
    
    cameraside = "Unknown"
    summary_file = "results/mission_summary.xlsx"
    if os.path.exists(summary_file):
        try:
            summary_df = pd.read_excel(summary_file)
            cameraside = summary_df['Target_Face'].iloc[-1]
        except Exception:
            pass

    # Convert time from seconds to days for readability
    time_days = df['time'] / 86400.0
    
    # Pre-extract coordinate arrays for trajectory plots
    x, y, z = df['rx'].values, df['ry'].values, df['rz'].values

    # Calculate the distance magnitude |r| over time
    df['r_norm'] = np.linalg.norm(df[['rx', 'ry', 'rz']].values, axis=1)
    
    # Calculate the velocity magnitude |v| over time
    df['v_norm'] = np.linalg.norm(df[['vx', 'vy', 'vz']].values, axis=1)

    # 2. Compute Keplerian Orbital Elements over time
    a_arr, e_arr, i_arr, raan_arr, argp_arr, nu_arr = [], [], [], [], [], []
    
    for idx in range(len(df)):
        r_vec = np.array([df['rx'].iloc[idx], df['ry'].iloc[idx], df['rz'].iloc[idx]])
        v_vec = np.array([df['vx'].iloc[idx], df['vy'].iloc[idx], df['vz'].iloc[idx]])
        
        a, e, idx_i, RAAN, arg_p, nu = cartesian_to_keplerian(r_vec, v_vec, mu)
        
        a_arr.append(a)
        e_arr.append(e)
        i_arr.append(np.degrees(idx_i))       # Convert rad to deg
        raan_arr.append(np.degrees(RAAN))     # Convert rad to deg
        argp_arr.append(np.degrees(arg_p))    # Convert rad to deg
        nu_arr.append(np.degrees(nu))         # Convert rad to deg
        
    df['a'] = a_arr
    df['e'] = e_arr
    df['i'] = i_arr
    df['RAAN'] = raan_arr
    df['arg_p'] = argp_arr
    df['nu'] = nu_arr

    # --- FIGURE 1: Advanced Orbital Mechanics & Attitude Analysis ---
    fig = plt.figure(figsize=(18, 16)) 
    
    try:
        r0 = np.array([df['rx'].iloc[0], df['ry'].iloc[0], df['rz'].iloc[0]])
        v0 = np.array([df['vx'].iloc[0], df['vy'].iloc[0], df['vz'].iloc[0]]) 
        
        r0_norm = np.linalg.norm(r0)
        v0_norm = np.linalg.norm(v0)
        v_esc = np.sqrt(2 * mu / r0_norm)
        
        info_text = (f" TELEMETRY DATA "
                     f"Target Face: {cameraside} | "
                     f"Initial Dist: {r0_norm:.1f} m | "
                     f"Initial Vel: {v0_norm:.5f} m/s | "
                     f"Escape Vel: {v_esc:.5f} m/s ") 
        
        fig.text(0.5, 1, info_text, ha='right', va='bottom', fontsize=12, 
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'), color='black', weight='bold')
        
        fig.subplots_adjust(top=0.92)
    except KeyError:
        pass

    # --- Plot 1: 3D Trajectory (ACI Frame) ---
    ax1 = fig.add_subplot(4, 2, 1, projection='3d')
    ax1.xaxis._axinfo["grid"]['linestyle'] = ':'
    ax1.yaxis._axinfo["grid"]['linestyle'] = ':'
    ax1.zaxis._axinfo["grid"]['linestyle'] = ':'
    
    ax1.plot(x, y, z, label='Spacecraft Orbit', color='b')
    ax1.scatter(0, 0, 0, color='r', marker='o', s=100, label='2008 EV5 (Center)')
    ax1.scatter(x[-1], y[-1], z[-1], color='red', marker='x', s=100, label='End Position')
    
    mid = len(df) // 2
    dx, dy, dz = x[mid+1] - x[mid], y[mid+1] - y[mid], z[mid+1] - z[mid]
    norm_val = (dx**2 + dy**2 + dz**2)**0.5
    ax1.quiver(x[mid], y[mid], z[mid], dx/norm_val, dy/norm_val, dz/norm_val, 
               length=150.0, color='black', arrow_length_ratio=0.4, normalize=False)

    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    ax1.set_zlabel('Z [m]')
    ax1.set_title('3D Orbital Trajectory (ACI Frame)')
    
    min_x, max_x = min(x.min(), 0), max(x.max(), 0)
    min_y, max_y = min(y.min(), 0), max(y.max(), 0)
    min_z, max_z = min(z.min(), 0), max(z.max(), 0)
    max_range = np.array([max_x - min_x, max_y - min_y, max_z - min_z]).max() / 2.0
    mid_x, mid_y, mid_z = (max_x + min_x) * 0.5, (max_y + min_y) * 0.5, (max_z + min_z) * 0.5
    
    ax1.set_xlim(mid_x - max_range, mid_x + max_range)
    ax1.set_ylim(mid_y - max_range, mid_y + max_range)
    ax1.set_zlim(mid_z - max_range, mid_z + max_range)
    ax1.legend()

    # --- Plot 2: Planetary Trajectory (XY Path with Z-color) ---
    ax2 = fig.add_subplot(4, 2, 2)
    sc = ax2.scatter(x, y, c=z, cmap='plasma', s=2, edgecolor='none')
    circle = plt.Circle((0, 0), 10.0, color='red', fill=True, alpha=0.5)
    ax2.add_artist(circle)
    cbar = plt.colorbar(sc, ax=ax2)
    cbar.set_label('Altitude (Z) [m]')
    ax2.set_xlabel('X [m]')
    ax2.set_ylabel('Y [m]')
    ax2.set_title('Planar Ground Track (Colored by Altitude)')
    ax2.grid(True)
    ax2.set_aspect('equal')
    ax2.scatter(x[0], y[0], color='green', marker='o', s=50, label='Start')
    ax2.scatter(x[-1], y[-1], color='red', marker='x', s=50, label='End')
    ax2.legend(fontsize='small')

    # --- Plot 3: Inertial Position Coordinates AND Distance vs Time ---
    ax3 = fig.add_subplot(4, 2, 3)
    ax3.plot(time_days, df['rx'], label='rx', color='b', alpha=0.7)
    ax3.plot(time_days, df['ry'], label='ry', color='g', linestyle='--', alpha=0.7)
    ax3.plot(time_days, df['rz'], label='rz', color='r', linestyle=':', alpha=0.7)
    ax3.plot(time_days, df['r_norm'], label='Distance |r|', color='black', linewidth=2)
    ax3.set_xlabel('Time [days]')
    ax3.set_ylabel('Inertial Position & Distance [m]')
    ax3.set_title('Orbital Coordinates and Distance over Time')
    ax3.grid(True)
    ax3.legend(loc='upper right', fontsize='small')

    # --- Plot 4: Inertial Velocity Components AND Speed vs Time ---
    ax4 = fig.add_subplot(4, 2, 4)
    ax4.plot(time_days, df['vx'], label='vx', color='b', alpha=0.7)
    ax4.plot(time_days, df['vy'], label='vy', color='g', linestyle='--', alpha=0.7)
    ax4.plot(time_days, df['vz'], label='vz', color='r', linestyle=':', alpha=0.7)
    ax4.plot(time_days, df['v_norm'], label='Speed |v|', color='black', linewidth=2)
    ax4.set_xlabel('Time [days]')
    ax4.set_ylabel('Velocity [m/s]')
    ax4.set_title('Orbital Velocity Components over Time')
    ax4.grid(True)
    ax4.legend(loc='upper right', fontsize='small')

    # --- Plot 5: Quaternions (Attitude Evolution) ---
    ax5 = fig.add_subplot(4, 2, 5)
    ax5.plot(time_days, df['q0'], label='q0 (scalar)')
    ax5.plot(time_days, df['q1'], label='q1')
    ax5.plot(time_days, df['q2'], label='q2')
    ax5.plot(time_days, df['q3'], label='q3')
    ax5.set_xlabel('Time [days]')
    ax5.set_ylabel('Quaternion Components')
    ax5.set_title('Attitude Evolution (Quaternion Components)')
    ax5.grid(True)
    ax5.legend(loc='upper right', fontsize='small')

    # --- Plot 6: Body Angular Velocities (Spin) ---
    ax6 = fig.add_subplot(4, 2, 6)
    ax6.plot(time_days, df['wx'], label='wx')
    ax6.plot(time_days, df['wy'], label='wy')
    ax6.plot(time_days, df['wz'], label='wz')
    ax6.set_xlabel('Time [days]')
    ax6.set_ylabel('Angular Velocity [rad/s]')
    ax6.set_title('Spacecraft Spin Axis & Angular Rates')
    ax6.grid(True)
    ax6.legend(loc='upper right', fontsize='small')
    
    # --- Plot 7: Final Attitude Visualization (Final State) ---
    # Collocato nella colonna di sinistra (slot 7)
    ax7 = fig.add_subplot(4, 2, 7, projection='3d')
    ax7.xaxis._axinfo["grid"]['linestyle'] = ':'
    ax7.yaxis._axinfo["grid"]['linestyle'] = ':'
    ax7.zaxis._axinfo["grid"]['linestyle'] = ':'
    
    q_final = df[['q1', 'q2', 'q3', 'q0']].iloc[-1].values
    w_final = df[['wx', 'wy', 'wz']].iloc[-1].values
    rot = R.from_quat(q_final)
    x_b = rot.apply([1, 0, 0])
    y_b = rot.apply([0, 1, 0])
    z_b = rot.apply([0, 0, 1])
    O = [0, 0, 0]
    
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    r_body = 0.15
    x_sph = r_body * np.cos(u) * np.sin(v)
    y_sph = r_body * np.sin(u) * np.sin(v)
    z_sph = r_body * np.cos(v)
    ax7.plot_surface(x_sph, y_sph, z_sph, color='gray', alpha=0.3, edgecolor='none')

    ax7.quiver(*O, *x_b, color='red', length=1.0, normalize=True, linewidth=3, arrow_length_ratio=0.15, label='X_Body')
    ax7.quiver(*O, *y_b, color='green', length=1.0, normalize=True, linewidth=3, arrow_length_ratio=0.15, label='Y_Body')
    ax7.quiver(*O, *z_b, color='blue', length=1.0, normalize=True, linewidth=3, arrow_length_ratio=0.15, label='Z_Body')
    
    w_norm_final = np.linalg.norm(w_final)
    if w_norm_final > 1e-9:
        w_dir = w_final / w_norm_final
        ax7.quiver(*O, *w_dir, color='magenta', length=1.3, linewidth=2, arrow_length_ratio=0.2, label=r'$\omega$ vector')

    ax7.view_init(elev=30, azim=45)
    ax7.set_xlim([-1.2, 1.2])
    ax7.set_ylim([-1.2, 1.2])
    ax7.set_zlim([-1.2, 1.2])
    ax7.set_xlabel('Inertial X')
    ax7.set_ylabel('Inertial Y')
    ax7.set_zlabel('Inertial Z')
    ax7.set_title('Final Spacecraft Orientation')
    ax7.legend(loc='center left', bbox_to_anchor=(1.05, 0.5), fontsize='small')

    # --- Plot 8: Final State Numerical Summary ---
    # Located in the right column (slot 8)
    ax8 = fig.add_subplot(4, 2, 8)
    ax8.axis('off')  # Hide axes to leave only the text
    
    # Extract final position
    r_final = df[['rx', 'ry', 'rz']].iloc[-1].values
    r_norm_final = np.linalg.norm(r_final)
    
    # Extract final velocity
    v_final = df[['vx', 'vy', 'vz']].iloc[-1].values
    v_norm_final = np.linalg.norm(v_final)
    
    info_text_final = (
        f"FINAL STATE SUMMARY \n"
        f"------------------------\n"
        f"Position (ACI): \n"
        f" rx:  {r_final[0]:.2f} m\n"
        f" ry:  {r_final[1]:.2f} m\n"
        f" rz:  {r_final[2]:.2f} m\n"
        f" |r|: {r_norm_final:.2f} m\n\n"
        f"Velocity (ACI): \n"
        f" vx:  {v_final[0]:.6f} m/s\n"
        f" vy:  {v_final[1]:.6f} m/s\n"
        f" vz:  {v_final[2]:.6f} m/s\n"
        f" |v|: {v_norm_final:.6f} m/s\n\n"
        f"Angular Vel (Body):\n"
        f" wx:  {w_final[0]:.6f} rad/s\n"
        f" wy:  {w_final[1]:.6f} rad/s\n"
        f" wz:  {w_final[2]:.6f} rad/s\n"
        f" |w|: {w_norm_final:.6f} rad/s"
    )
    
    # Adjust y-position slightly to accommodate the extra lines of text
    ax8.text(0.1, 0.45, info_text_final, transform=ax8.transAxes, fontsize=12,
               verticalalignment='center', fontfamily='monospace',
               bbox=dict(boxstyle='round,pad=0.8', facecolor='white', alpha=0.85, edgecolor='gray'))

    fig.tight_layout()

    fig2 = None
    fig3 = None

    # --- FIGURE 2: Actuator Analysis (GNC hardware performance) ---
    if 'Tx_cmd' in df.columns:
        fig2 = plt.figure(figsize=(12, 6))
        
        ax_tx = fig2.add_subplot(1, 2, 1)
        ax_tx.plot(time_days, df['Tx_cmd'], label='Tx (Roll)')
        ax_tx.plot(time_days, df['Ty_cmd'], label='Ty (Pitch)')
        ax_tx.plot(time_days, df['Tz_cmd'], label='Tz (Yaw)')
        ax_tx.set_xlabel('Time [days]')
        ax_tx.set_ylabel('Control Torque [Nm]')
        ax_tx.set_title('Commanded GNC Control Torques (PD Controller)')
        ax_tx.grid(True)
        ax_tx.legend(loc='upper right', fontsize='small')

        ax_rw = fig2.add_subplot(1, 2, 2)
        ax_rw.plot(time_days, df['hx_rw'], label='hx RW')
        ax_rw.plot(time_days, df['hy_rw'], label='hy RW')
        ax_rw.plot(time_days, df['hz_rw'], label='hz RW')
        
        rcs_events = df[df['rcs_flag'] == 1]
        if not rcs_events.empty:
            ax_rw.scatter(rcs_events['time'] / 86400.0, rcs_events['hx_rw'], color='red', marker='x', s=100, label='RCS Dump Event')
            
        ax_rw.set_xlabel('Time [days]')
        ax_rw.set_ylabel('Stored Momentum [Nms]')
        ax_rw.set_title('RW Momentum Accumulation (SRP Disturbance Absorption)')
        ax_rw.grid(True)
        ax_rw.legend(loc='upper left', fontsize='small')
        fig2.tight_layout()

    # --- FIGURE 3: Propulsion & Delta-V Analysis ---
    if 'Total_DV' in df.columns:
        fig3 = plt.figure(figsize=(14, 12))
        
        # Plot Thrust Command Magnitude
        ax9 = fig3.add_subplot(4, 1, 1)
        ax9.plot(time_days, df['F_mag'], color='red', linewidth=2, label='Total Thrust Magnitude |F|')
        ax9.set_ylabel('Thrust [N]')
        ax9.set_title('Translational Control Effort (Thruster Output Magnitude)')
        ax9.grid(True)
        ax9.legend(loc='upper right')

        # Plot 3D Thrust Components in BODY Frame
        q_array = df[['q1', 'q2', 'q3', 'q0']].values
        rotations = R.from_quat(q_array)
        f_aci_array = df[['Fx_cmd', 'Fy_cmd', 'Fz_cmd']].values
        # Apply inverse rotation to transform from Inertial (ACI) to Body Frame
        f_body_array = rotations.inv().apply(f_aci_array) 

        ax_fcomp = fig3.add_subplot(4, 1, 2)
        ax_fcomp.plot(time_days, f_body_array[:, 0], label='Fx (Body Face)')
        ax_fcomp.plot(time_days, f_body_array[:, 1], label='Fy (Body Face)')
        ax_fcomp.plot(time_days, f_body_array[:, 2], label='Fz (Body Face)')
        ax_fcomp.set_ylabel('Force [N]')
        ax_fcomp.set_title('Commanded Force Components (Spacecraft BODY Frame)')
        ax_fcomp.grid(True)
        ax_fcomp.legend(loc='upper right')

        # Plot Cumulative Delta-V
        ax10 = fig3.add_subplot(4, 1, 3)
        ax10.plot(time_days, df['Total_DV'], color='blue', linewidth=2, label=r'Cumulative $\Delta V$')
        ax10.set_ylabel(r'$\Delta V$ [m/s]')
        ax10.set_title('Mission Delta-V Budget Tracking')
        ax10.grid(True)
        ax10.legend(loc='lower right')

        # Plot Spacecraft Mass Depletion
        ax11 = fig3.add_subplot(4, 1, 4)
        ax11.plot(time_days, df['Total_Mass'], color='black', linewidth=2, label='Total Spacecraft Mass')
        ax11.set_xlabel('Time [days]')
        ax11.set_ylabel('Total Mass [kg]', color='black')
        
        ax11_sec = ax11.twinx()
        ax11_sec.plot(time_days, df['Consumed_Prop'], color='green', linewidth=2, label='Propellant Consumed')
        ax11_sec.set_ylabel('Propellant [kg]', color='green')
        ax11.set_title('Spacecraft Mass Depletion')
        ax11.grid(True)
        
        lines, labels = ax11.get_legend_handles_labels()
        lines2, labels2 = ax11_sec.get_legend_handles_labels()
        ax11_sec.legend(lines + lines2, labels + labels2, loc='center right')
        fig3.tight_layout()

    # --- FIGURE 4: Keplerian Orbital Elements ---
    fig4 = plt.figure(figsize=(16, 10))
    
    ax_a = fig4.add_subplot(3, 2, 1)
    valid_a = df['a'].replace([np.inf, -np.inf], np.nan)
    ax_a.plot(time_days, valid_a, color='b', linewidth=2)
    ax_a.set_xlabel('Time [days]')
    ax_a.set_ylabel('Semi-major Axis, a [m]')
    ax_a.set_title('Evolution of Semi-major Axis')
    ax_a.grid(True)

    ax_e = fig4.add_subplot(3, 2, 2)
    ax_e.plot(time_days, df['e'], color='g', linewidth=2)
    ax_e.set_xlabel('Time [days]')
    ax_e.set_ylabel('Eccentricity, e [-]')
    ax_e.set_title('Evolution of Eccentricity')
    ax_e.grid(True)

    ax_i = fig4.add_subplot(3, 2, 3)
    ax_i.plot(time_days, df['i'], color='r', linewidth=2)
    ax_i.set_xlabel('Time [days]')
    ax_i.set_ylabel('Inclination, i [deg]')
    ax_i.set_title('Evolution of Inclination')
    ax_i.grid(True)

    ax_raan = fig4.add_subplot(3, 2, 4)
    ax_raan.plot(time_days, df['RAAN'], color='purple', linewidth=2)
    ax_raan.set_xlabel('Time [days]')
    ax_raan.set_ylabel(r'RAAN, $\Omega$ [deg]')
    ax_raan.set_title('Evolution of RAAN')
    ax_raan.grid(True)

    ax_argp = fig4.add_subplot(3, 2, 5)
    ax_argp.plot(time_days, df['arg_p'], color='orange', linewidth=2)
    ax_argp.set_xlabel('Time [days]')
    ax_argp.set_ylabel(r'Arg. of Periapsis, $\omega$ [deg]')
    ax_argp.set_title('Evolution of Argument of Periapsis')
    ax_argp.grid(True)

    ax_nu = fig4.add_subplot(3, 2, 6)
    ax_nu.plot(time_days, df['nu'], color='brown', linewidth=2)
    ax_nu.set_xlabel('Time [days]')
    ax_nu.set_ylabel(r'True Anomaly, $\nu$ [deg]')
    ax_nu.set_title('Evolution of True Anomaly')
    ax_nu.grid(True)

    fig4.tight_layout()

    # --- Output & Save Logic ---
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        fig.savefig(os.path.join(outdir, "dashboard_telemetry.png"), dpi=300, bbox_inches='tight')
        if fig2:
            fig2.savefig(os.path.join(outdir, "actuator_analysis.png"), dpi=300, bbox_inches='tight')
        if fig3:
            fig3.savefig(os.path.join(outdir, "propulsion_analysis.png"), dpi=300, bbox_inches='tight')
        if fig4:
            fig4.savefig(os.path.join(outdir, "orbital_elements_evolution.png"), dpi=300, bbox_inches='tight')
        
        print(f"Saved all telemetry plots to {outdir}")
        plt.close('all') 
    else:
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Spacecraft Telemetry")
    parser.add_argument('--input', type=str, default="results/sim_data.csv", help="Input telemetry file")
    parser.add_argument('--outdir', type=str, default=None, help="Directory to save the plots (e.g., results/plots)")
    args = parser.parse_args()
    
    plot_simulation_results(csv_file=args.input, outdir=args.outdir)