# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh
import os
import argparse

# Force globally dotted grid lines for all plots
plt.rcParams['grid.linestyle'] = ':'

def load_sensors_fov(excel_path="data/spacecraft_config.xlsx", sc_name="CubeSat", requested_sensors=None):
    """
    Extracts FOVs from the Sensors sheet ONLY for the requested sensors.
    Returns a dictionary: {'camera': (fov_x, fov_y), 'thermal': (fov_x, fov_y)}
    """
    if requested_sensors is None:
        requested_sensors = []
        
    sensors = {}
    try:
        df = pd.read_excel(excel_path, sheet_name='Sensors')
        sc_data = df[df['Spacecraft'] == sc_name]
        
        if not sc_data.empty:
            # 1. Optical Camera
            if 'camera' in requested_sensors:
                if 'camera_fov_deg_x' in sc_data.columns and 'camera_fov_deg_y' in sc_data.columns:
                    fov_x = float(sc_data['camera_fov_deg_x'].iloc[0])
                    fov_y = float(sc_data['camera_fov_deg_y'].iloc[0])
                    if fov_x > 0 and fov_y > 0:
                        sensors['camera'] = (fov_x, fov_y)
            
            # 2. Thermal Camera
            if 'thermal' in requested_sensors:
                if 'thermal_fov_deg_x' in sc_data.columns and 'thermal_fov_deg_y' in sc_data.columns:
                    fov_x_t = float(sc_data['thermal_fov_deg_x'].iloc[0])
                    fov_y_t = float(sc_data['thermal_fov_deg_y'].iloc[0])
                    if fov_x_t > 0 and fov_y_t > 0:
                        sensors['thermal'] = (fov_x_t, fov_y_t)
                    
    except Exception as e:
        print(f"Warning: Could not load FOVs from Excel ({e}).")
    return sensors

def calculate_revolutions(file_path="results/sim_data.csv"):
    """
    Calculates the number of revolutions by integrating the angle swept by the position vector.
    It is robust against inclination changes and high eccentricity.
    Returns a dictionary of metrics for plotting, including eclipse times.
    """
    try:
        df = pd.read_csv(file_path).dropna(subset=['rx', 'ry', 'rz'])
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return None

    # Extract the N x 3 position matrix and time
    r = df[['rx', 'ry', 'rz']].values
    
    if len(r) < 2:
        return None

    # Extract Mission Time
    try:
        time_seconds = df['time'].iloc[-1]
        time_days = time_seconds / 86400.0
    except KeyError:
        time_days = 0.0
        time_seconds = 0.0

    # Calculate Total Mission Eclipse Time (Sums all timesteps in shadow)
    eclipse_time_sec = 0.0
    if 'eclipse_factor' in df.columns:
        times = df['time'].values
        if len(times) > 1:
            # Dynamically compute dt to avoid hardcoding
            dt = np.median(np.diff(times))
            # Sum steps where factor is 0.0 (Total Umbra)
            eclipse_steps = np.sum(df['eclipse_factor'] == 0.0) 
            eclipse_time_sec = eclipse_steps * dt

    # Calculate all absolute distances from the center (origin)
    distances = np.linalg.norm(r, axis=1)
    
    # Vectors at step i and step i+1
    r_i = r[:-1]
    r_next = r[1:]
    
    # Dot product and vector magnitudes for the current and next steps
    dot_products = np.sum(r_i * r_next, axis=1)
    mags_i = distances[:-1]
    mags_next = distances[1:]
    
    # Angle calculation (with clipping to avoid numerical issues outside [-1, 1])
    cos_theta = np.clip(dot_products / (mags_i * mags_next), -1.0, 1.0)
    d_theta = np.arccos(cos_theta)
    
    # Total sum of swept angles
    total_angle = np.sum(d_theta)
    revolutions = total_angle / (2.0 * np.pi)
    
    # Extract true orbital metrics (Periapside and Apoapside)
    periapside = np.min(distances)
    apoapside = np.max(distances)
    
    return {
        'duration': time_days,
        'eclipse_total_min': eclipse_time_sec / 60.0,
        'init': distances[0],
        'final': distances[-1],
        'peri': periapside,
        'apo': apoapside,
        'angle': np.degrees(total_angle),
        'revs': revolutions
    }

def rotate_body_to_aci(v_body, q0, q_vec):
    """
    Rotates a vector from the Body frame to the Inertial (ACI) frame
    using the spacecraft's attitude quaternion.
    """
    t_vec = 2.0 * np.cross(q_vec, v_body)
    return v_body + q0 * t_vec + np.cross(q_vec, t_vec)

def plot_trajectory_3d(file_path="results/sim_data.csv", obj_path="data/2008_EV5.obj", outdir=None, cameraside='+Z', num_frames=8, ast_scale=1.0, sc_name="Orbiter", requested_sensors=None, theme='dark'):
    """
    Reads telemetry and plots 3D trajectory with Asteroid geometry.
    Renders the true scale of 2008 EV5 (approx 230m radius).
    Saves the plot if an output directory is provided.
    """
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file {file_path} does not exist.")
        return

    df = df.dropna(subset=['rx', 'ry', 'rz'])
    rx, ry, rz = df['rx'].values, df['ry'].values, df['rz'].values
    
    if len(rx) == 0:
        print("Error: No valid position data.")
        return

    # Load ONLY the requested sensors
    if requested_sensors is None:
        requested_sensors = []
    sensors_dict = load_sensors_fov(sc_name=sc_name, requested_sensors=requested_sensors)

    # Increased figure width to accommodate the larger legend
    fig = plt.figure(figsize=(12, 10))
    
    # --- THEME CONFIGURATION ---
    if theme == 'dark':
        fig.patch.set_facecolor('#070712')
        ax = fig.add_subplot(111, projection='3d', facecolor='#070712')
        
        # Color the axes panes
        ax.xaxis.set_pane_color((0.03, 0.03, 0.08, 1.0))
        ax.yaxis.set_pane_color((0.03, 0.03, 0.08, 1.0))
        ax.zaxis.set_pane_color((0.03, 0.03, 0.08, 1.0))
        
        # Grid and axes lines
        ax.xaxis._axinfo["grid"]['color'] = '#38385a'
        ax.yaxis._axinfo["grid"]['color'] = '#38385a'
        ax.zaxis._axinfo["grid"]['color'] = '#38385a'
        
        ax.xaxis.line.set_color('#ffffff')
        ax.yaxis.line.set_color('#ffffff')
        ax.zaxis.line.set_color('#ffffff')
        
        ax.tick_params(axis='x', colors='white')
        ax.tick_params(axis='y', colors='white')
        ax.tick_params(axis='z', colors='white')
        
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.zaxis.label.set_color('white')
        
        title_color = 'white'
        ast_color = '#7e5a40'
        traj_color = 'cyan'
        text_bg_color = '#14141e'
        text_fg_color = 'cyan'
        legend_bg = '#14141e'
        legend_fg = 'white'
    else:
        fig.patch.set_facecolor('white')
        ax = fig.add_subplot(111, projection='3d', facecolor='white')
        title_color = 'black'
        ast_color = '#4b3621'
        traj_color = 'blue'
        text_bg_color = 'white'
        text_fg_color = 'black'
        legend_bg = 'white'
        legend_fg = 'black'

    # Force dotted grid for 3D trajectory plot
    ax.xaxis._axinfo["grid"]['linestyle'] = ':'
    ax.yaxis._axinfo["grid"]['linestyle'] = ':'
    ax.zaxis._axinfo["grid"]['linestyle'] = ':'
    
    # 1. Plot Trajectory
    ax.plot(rx, ry, rz, label='Spacecraft Trajectory', color=traj_color, linewidth=1.5, zorder=3)
    
    # Force markers to render on top of the translucent mesh using high zorder
    ax.scatter(rx[0], ry[0], rz[0], color='green', marker='o', s=50, label='Start', zorder=10)
    ax.scatter(rx[-1], ry[-1], rz[-1], color='red', marker='x', s=50, label='End', zorder=10)
    
    # 2. Render Asteroid geometry (Darker and more opaque)
    R_ast = 225.0 * ast_scale # Physical radius in meters
    has_mesh = False
    
    ast_opacity = 0.85 if theme == 'dark' else 0.65
    
    if os.path.exists(obj_path):
        try:
            mesh = trimesh.load(obj_path)
            # HARD FIX: If the model is in km (radius < 10), scale it to meters (x1000)
            if mesh.bounding_box.extents.max() < 10.0:
                print("Info: .obj file seems to be in km. Scaling to meters (x1000)...")
                mesh.apply_scale(1000.0)
                
            # Apply visual magnification
            if ast_scale != 1.0:
                mesh.apply_scale(ast_scale)
                
            mesh_label = f'2008 EV5 Mesh (x{ast_scale})' if ast_scale != 1.0 else '2008 EV5 Mesh'
                
            poly3d = Poly3DCollection(mesh.vertices[mesh.faces], alpha=ast_opacity, 
                                      facecolors=ast_color, edgecolors='black', linewidths=0.1, zorder=1)
            ax.add_collection3d(poly3d)
            
            # Dummy scatter for legend
            ax.scatter(0, 0, 0, color=ast_color, marker='s', s=0, label=mesh_label)
            has_mesh = True
        except Exception as e:
            print(f"Error rendering mesh: {e}")
            
    if not has_mesh:
        # 3. Parametric sphere fallback (true 230m radius) if OBJ is missing/fails
        print("Info: Using parametric sphere fallback for asteroid.")
        u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
        x_sph = R_ast * np.cos(u) * np.sin(v)
        y_sph = R_ast * np.sin(u) * np.sin(v)
        z_sph = R_ast * np.cos(v)
        
        ax.plot_surface(x_sph, y_sph, z_sph, color=ast_color, alpha=ast_opacity, 
                        linewidth=0, antialiased=False, zorder=1)
        
        # Dummy scatter for legend
        sphere_label = f'2008 EV5 Sphere (x{ast_scale})' if ast_scale != 1.0 else '2008 EV5 Sphere'
        ax.scatter(0, 0, 0, color=ast_color, marker='o', s=0, label=sphere_label)

    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('3D Orbital Trajectory around 2008 EV5', color=title_color)
    
    # ---------------------------------------------------------
    # SMART AUTO-ZOOM LOGIC (Perfect for Hovering)
    # ---------------------------------------------------------
    mid_x, mid_y, mid_z = (rx.max()+rx.min())*0.5, (ry.max()+ry.min())*0.5, (rz.max()+rz.min())*0.5
    range_x, range_y, range_z = rx.max()-rx.min(), ry.max()-ry.min(), rz.max()-rz.min()
    
    max_orbit_range = np.array([range_x, range_y, range_z]).max() / 2.0
    view_padding = 50.0 
    max_range = max_orbit_range + view_padding
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    # ---------------------------------------------------------
    
    try: 
        ax.set_box_aspect([1, 1, 1])
    except AttributeError: 
        pass 

    # --- ADD BODY FRAMES AND POINTING ERROR ANNOTATIONS ---
    if all(col in df.columns for col in ['q0', 'q1', 'q2', 'q3']) and num_frames > 0:
        q0 = df['q0'].values
        q1 = df['q1'].values
        q2 = df['q2'].values
        q3 = df['q3'].values
        
        total_steps = len(df)
        
        if num_frames == 1:
            indices_to_plot = [0]
        elif num_frames == 2:
            indices_to_plot = [0, total_steps - 1]
        else:
            indices_to_plot = np.linspace(0, total_steps - 1, num_frames, dtype=int).tolist()
            
        indices_to_plot = sorted(list(set(indices_to_plot)))
            
        arrow_len = max_range * 0.15 
        
        cam_vecs = {'+X': [1,0,0], '-X': [-1,0,0], '+Y': [0,1,0], '-Y': [0,-1,0], '+Z': [0,0,1], '-Z': [0,0,-1]}
        if cameraside not in cam_vecs:
            cameraside = '+Z'
        v_cam_body = np.array(cam_vecs[cameraside])
        
        x_body = np.array([1, 0, 0])
        y_body = np.array([0, 1, 0])
        z_body = np.array([0, 0, 1])

        ax.plot([], [], [], color='red', label='Body X')
        ax.plot([], [], [], color='green', label='Body Y')
        ax.plot([], [], [], color='blue', label='Body Z')
        
        # Add legend entries ONLY for requested and active FOVs
        if 'camera' in sensors_dict:
            ax.plot([], [], [], color='deepskyblue', linestyle='dotted', label='Camera FOV')
        if 'thermal' in sensors_dict:
            ax.plot([], [], [], color='red', linestyle='dotted', label='Thermal FOV')

        for i in indices_to_plot:
            r_vec = np.array([rx[i], ry[i], rz[i]])
            r_norm = np.linalg.norm(r_vec)
            
            if r_norm < 1e-6:
                continue
                
            nadir_aci = -r_vec / r_norm
            qs = q0[i]
            qv = np.array([q1[i], q2[i], q3[i]])
            
            x_aci = rotate_body_to_aci(x_body, qs, qv)
            y_aci = rotate_body_to_aci(y_body, qs, qv)
            z_aci = rotate_body_to_aci(z_body, qs, qv)
            
            ax.quiver(rx[i], ry[i], rz[i], x_aci[0], x_aci[1], x_aci[2], length=arrow_len, color='red', normalize=True, linewidth=1.5, zorder=5)
            ax.quiver(rx[i], ry[i], rz[i], y_aci[0], y_aci[1], y_aci[2], length=arrow_len, color='green', normalize=True, linewidth=1.5, zorder=5)
            ax.quiver(rx[i], ry[i], rz[i], z_aci[0], z_aci[1], z_aci[2], length=arrow_len, color='blue', normalize=True, linewidth=1.5, zorder=5)
            
            cam_aci = rotate_body_to_aci(v_cam_body, qs, qv)
            cos_theta = np.clip(np.dot(cam_aci, nadir_aci), -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cos_theta))
            
            text_offset = arrow_len * 1.3
            ax.text(rx[i] + cam_aci[0]*text_offset, 
                    ry[i] + cam_aci[1]*text_offset, 
                    rz[i] + cam_aci[2]*text_offset, 
                    f"{angle_deg:.1f}°", color=text_fg_color, fontsize=9, fontweight='bold', zorder=6,
                    bbox=dict(facecolor=text_bg_color, alpha=0.6, edgecolor='none', pad=1))

            # --- MULTIPLE SENSOR FOV VISUALIZATION (MATPLOTLIB) ---
            if sensors_dict:
                # Orthogonal basis for the camera face
                tmp_up = np.array([0,0,1]) if abs(v_cam_body[2]) < 0.9 else np.array([1,0,0])
                cam_right = np.cross(tmp_up, v_cam_body)
                cam_right = cam_right / np.linalg.norm(cam_right)
                cam_up = np.cross(v_cam_body, cam_right)
                cam_up = cam_up / np.linalg.norm(cam_up)

                sensor_colors = {'camera': 'deepskyblue', 'thermal': 'red'}

                # Render each active sensor requested
                for sensor_name, (fov_x_deg, fov_y_deg) in sensors_dict.items():
                    color = sensor_colors.get(sensor_name, 'cyan')
                    
                    tan_half_fov_x = np.tan(np.radians(fov_x_deg / 2.0))
                    tan_half_fov_y = np.tan(np.radians(fov_y_deg / 2.0))
                    
                    c1_body = v_cam_body + tan_half_fov_x * cam_right + tan_half_fov_y * cam_up
                    c2_body = v_cam_body - tan_half_fov_x * cam_right + tan_half_fov_y * cam_up
                    c3_body = v_cam_body - tan_half_fov_x * cam_right - tan_half_fov_y * cam_up
                    c4_body = v_cam_body + tan_half_fov_x * cam_right - tan_half_fov_y * cam_up

                    c1_aci = rotate_body_to_aci(c1_body / np.linalg.norm(c1_body), qs, qv)
                    c2_aci = rotate_body_to_aci(c2_body / np.linalg.norm(c2_body), qs, qv)
                    c3_aci = rotate_body_to_aci(c3_body / np.linalg.norm(c3_body), qs, qv)
                    c4_aci = rotate_body_to_aci(c4_body / np.linalg.norm(c4_body), qs, qv)

                    fov_len = r_norm 
                    pt1 = r_vec + c1_aci * fov_len
                    pt2 = r_vec + c2_aci * fov_len
                    pt3 = r_vec + c3_aci * fov_len
                    pt4 = r_vec + c4_aci * fov_len
                    
                    faces = [
                        [r_vec, pt1, pt2],
                        [r_vec, pt2, pt3],
                        [r_vec, pt3, pt4],
                        [r_vec, pt4, pt1]
                    ]
                    
                    fov_poly = Poly3DCollection(faces, alpha=0.15, facecolors=color, edgecolors=color, linewidths=0.5, linestyles='dotted', zorder=2)
                    ax.add_collection3d(fov_poly)

    # --- ADD SUN VECTOR AND ECLIPSE ANNOTATIONS ---
    if all(col in df.columns for col in ['sun_x', 'sun_y', 'sun_z']):
        sun_vec = np.array([df['sun_x'].iloc[0], df['sun_y'].iloc[0], df['sun_z'].iloc[0]])
        sun_norm = np.linalg.norm(sun_vec)
        
        if sun_norm > 0:
            sun_dir = sun_vec / sun_norm
            base_offset = max_range * 1.15 
            indicator_arrow_len = R_ast * 0.5 
            start_x, start_y, start_z = sun_dir * base_offset
            
            ax.quiver(start_x, start_y, start_z, 
                      -sun_dir[0], -sun_dir[1], -sun_dir[2], 
                      length=indicator_arrow_len, color='peru', linewidth=1, 
                      arrow_length_ratio=0.3, pivot='tail',
                      label='Incoming Sunlight', zorder=5)
                      
    if 'eclipse_factor' in df.columns:
        eclipse_mask = df['eclipse_factor'] == 0.0
        if eclipse_mask.any():
            eclipse_color = 'gray' if theme == 'dark' else 'black'
            ax.scatter(rx[eclipse_mask], ry[eclipse_mask], rz[eclipse_mask], 
                       color=eclipse_color, s=15, alpha=0.7, label='In Total Shadow', zorder=4)

    # --- ADD TELEMETRY TEXT BOX ---
    metrics = calculate_revolutions(file_path)
    if metrics:
        info_text = (f" TRAJECTORY ANALYSIS \n"
                     f"Duration:         {metrics['duration']:.3f} days\n"
                     f"Total Shadow Time:{metrics['eclipse_total_min']:.2f} min\n" 
                     f"Initial distance: {metrics['init']:.2f} m\n"
                     f"Final distance:   {metrics['final']:.2f} m\n"
                     f"Periapside:       {metrics['peri']:.2f} m\n"
                     f"Apoapside:        {metrics['apo']:.2f} m\n"
                     f"Swept angle:      {metrics['angle']:.1f}°\n"
                     f"Revolutions:      {metrics['revs']:.2f}")
                     
        if sensors_dict:
            info_text += f"\n\nACTIVE SENSORS ({sc_name}):"
            if 'camera' in sensors_dict:
                info_text += f"\n - Camera:  {sensors_dict['camera'][0]}x{sensors_dict['camera'][1]}°"
            if 'thermal' in sensors_dict:
                info_text += f"\n - Thermal: {sensors_dict['thermal'][0]}x{sensors_dict['thermal'][1]}°"
                     
        ax.text2D(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
                  verticalalignment='top', color=text_fg_color,
                  bbox=dict(boxstyle='round,pad=0.5', facecolor=text_bg_color, alpha=0.85, edgecolor=text_fg_color))
        
    legend = ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.0), facecolor=legend_bg, edgecolor=legend_fg)
    for text in legend.get_texts():
        text.set_color(legend_fg)
        
    plt.tight_layout()

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, "trajectory_3d.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Saved 3D trajectory plot to {save_path}")

    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot 3D Trajectory")
    parser.add_argument('--input', type=str, default="results/sim_data.csv", help="Input telemetry file")
    parser.add_argument('--outdir', type=str, default=None, help="Directory to save the plots")
    parser.add_argument('--cameraside', type=str, default='+Z', choices=['+X', '-X', '+Y', '-Y', '+Z', '-Z'], help="Face pointing to Nadir")
    parser.add_argument('--num_frames', type=int, default=8, help="Total number of attitude frames to display (includes first and last)")
    parser.add_argument('--ast_scale', type=float, default=1.0, help="Visual magnification factor for the asteroid geometry")
    
    # Multiple Sensors Argument
    parser.add_argument('--sensors', type=str, nargs='+', choices=['camera', 'thermal'], help="List of sensors to visualize (e.g., --sensors camera thermal)")
    parser.add_argument('--sc', type=str, default='Orbiter', choices=['Orbiter', 'CubeSat'], help="Spacecraft profile to load FOVs from Excel")
    
    # Theme
    parser.add_argument('--theme', type=str, default='dark', choices=['dark', 'light'], help="Select the UI theme (dark or light)")
    
    args = parser.parse_args()

    plot_trajectory_3d(
        file_path=args.input, 
        outdir=args.outdir, 
        cameraside=args.cameraside, 
        num_frames=args.num_frames,
        ast_scale=args.ast_scale,
        requested_sensors=args.sensors,
        sc_name=args.sc,
        theme=args.theme
    )