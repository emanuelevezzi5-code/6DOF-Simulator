# -*- coding: utf-8 -*-
"""
Created on Sat Apr 11 15:57:25 2026

@author: Emanuele
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import trimesh
import os
import argparse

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
    try:
        df = pd.read_csv(file_path).dropna(subset=['rx', 'ry', 'rz'])
    except FileNotFoundError:
        print(f"Error: File {file_path} not found.")
        return None

    r = df[['rx', 'ry', 'rz']].values
    if len(r) < 2: return None

    try:
        time_seconds = df['time'].iloc[-1]
        time_days = time_seconds / 86400.0
    except KeyError:
        time_days, time_seconds = 0.0, 0.0

    eclipse_time_sec = 0.0
    if 'eclipse_factor' in df.columns:
        times = df['time'].values
        if len(times) > 1:
            dt = np.median(np.diff(times))
            eclipse_steps = np.sum(df['eclipse_factor'] == 0.0) 
            eclipse_time_sec = eclipse_steps * dt

    distances = np.linalg.norm(r, axis=1)
    r_i, r_next = r[:-1], r[1:]
    dot_products = np.sum(r_i * r_next, axis=1)
    mags_i, mags_next = distances[:-1], distances[1:]
    
    cos_theta = np.clip(dot_products / (mags_i * mags_next), -1.0, 1.0)
    d_theta = np.arccos(cos_theta)
    
    total_angle = np.sum(d_theta)
    revolutions = total_angle / (2.0 * np.pi)
    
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
    t_vec = 2.0 * np.cross(q_vec, v_body)
    return v_body + q0 * t_vec + np.cross(q_vec, t_vec)

def plot_trajectory_plotly(file_path="results/sim_data.csv", obj_path="data/2008_EV5.obj", outdir=None, cameraside='+Z', num_frames=8, ast_scale=1.0, sc_name="Orbiter", requested_sensors=None):
    try:
        df = pd.read_csv(file_path).dropna(subset=['rx', 'ry', 'rz'])
    except FileNotFoundError:
        print(f"Error: The file {file_path} does not exist.")
        return

    rx, ry, rz = df['rx'].values, df['ry'].values, df['rz'].values
    if len(rx) == 0: return
    
    fig = go.Figure()

    # Load ONLY requested sensors
    if requested_sensors is None:
        requested_sensors = []
    sensors_dict = load_sensors_fov(sc_name=sc_name, requested_sensors=requested_sensors)

    # 1. Plot Trajectory
    hover_texts = [f"Time: {t:.2f}s<br>X: {x:.1f}<br>Y: {y:.1f}<br>Z: {z:.1f}" for t, x, y, z in zip(df['time'], rx, ry, rz)]
    fig.add_trace(go.Scatter3d(x=rx, y=ry, z=rz, mode='lines', line=dict(color='blue', width=4), name='Trajectory', text=hover_texts, hoverinfo='text'))
    fig.add_trace(go.Scatter3d(x=[rx[0]], y=[ry[0]], z=[rz[0]], mode='markers', marker=dict(color='green', size=6), name='Start'))
    fig.add_trace(go.Scatter3d(x=[rx[-1]], y=[ry[-1]], z=[rz[-1]], mode='markers', marker=dict(color='red', size=6, symbol='x'), name='End'))

    # 2. Render Asteroid geometry (Darker and more opaque)
    R_ast = 225.0 * ast_scale
    has_mesh = False
    
    ast_color = '#4b3621'  # Marrone roccia scuro
    ast_opacity = 0.65     # Più opaco e solido
    
    if os.path.exists(obj_path):
        try:
            mesh = trimesh.load(obj_path)
            if mesh.bounding_box.extents.max() < 10.0:
                mesh.apply_scale(1000.0)
            
            if ast_scale != 1.0:
                mesh.apply_scale(ast_scale)
                
            mesh_name = f'2008 EV5 Mesh (x{ast_scale})' if ast_scale != 1.0 else '2008 EV5 Mesh'
            
            fig.add_trace(go.Mesh3d(
                x=mesh.vertices[:, 0], y=mesh.vertices[:, 1], z=mesh.vertices[:, 2],
                i=mesh.faces[:, 0], j=mesh.faces[:, 1], k=mesh.faces[:, 2],
                color=ast_color, opacity=ast_opacity, name=mesh_name, hoverinfo='skip'
            ))
            has_mesh = True
        except Exception as e:
            print(f"Error rendering mesh: {e}")
            
    if not has_mesh:
        u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
        x_sph = R_ast * np.cos(u) * np.sin(v)
        y_sph = R_ast * np.sin(u) * np.sin(v)
        z_sph = R_ast * np.cos(v)
        
        sphere_name = f'2008 EV5 Sphere (x{ast_scale})' if ast_scale != 1.0 else '2008 EV5 Sphere'
        fig.add_trace(go.Surface(
            x=x_sph, y=y_sph, z=z_sph, 
            colorscale=[[0, ast_color], [1, ast_color]], 
            opacity=ast_opacity, showscale=False, hoverinfo='skip', name=sphere_name
        ))

    max_range = np.max([np.abs(rx).max(), np.abs(ry).max(), np.abs(rz).max()])

    # 3. Add Body Frames and Pointing Annotations
    if all(col in df.columns for col in ['q0', 'q1', 'q2', 'q3']) and num_frames > 0:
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
        v_cam_body = np.array(cam_vecs.get(cameraside, [0,0,1]))
        
        x_body, y_body, z_body = np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])

        for i in indices_to_plot:
            r_vec = np.array([rx[i], ry[i], rz[i]])
            r_norm = np.linalg.norm(r_vec)
            if r_norm < 1e-6: continue
                
            nadir_aci = -r_vec / r_norm
            qs, qv = df['q0'].iloc[i], np.array([df['q1'].iloc[i], df['q2'].iloc[i], df['q3'].iloc[i]])
            
            x_aci = rotate_body_to_aci(x_body, qs, qv) * arrow_len + r_vec
            y_aci = rotate_body_to_aci(y_body, qs, qv) * arrow_len + r_vec
            z_aci = rotate_body_to_aci(z_body, qs, qv) * arrow_len + r_vec
            
            fig.add_trace(go.Scatter3d(x=[r_vec[0], x_aci[0]], y=[r_vec[1], x_aci[1]], z=[r_vec[2], x_aci[2]], mode='lines', line=dict(color='red', width=3), showlegend=False, hoverinfo='skip'))
            fig.add_trace(go.Scatter3d(x=[r_vec[0], y_aci[0]], y=[r_vec[1], y_aci[1]], z=[r_vec[2], y_aci[2]], mode='lines', line=dict(color='green', width=3), showlegend=False, hoverinfo='skip'))
            fig.add_trace(go.Scatter3d(x=[r_vec[0], z_aci[0]], y=[r_vec[1], z_aci[1]], z=[r_vec[2], z_aci[2]], mode='lines', line=dict(color='blue', width=3), showlegend=False, hoverinfo='skip'))
            
            cam_aci = rotate_body_to_aci(v_cam_body, qs, qv)
            cos_theta = np.clip(np.dot(cam_aci, nadir_aci), -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cos_theta))
            
            text_pos = r_vec + cam_aci * (arrow_len * 1.3)
            fig.add_trace(go.Scatter3d(
                x=[text_pos[0]], y=[text_pos[1]], z=[text_pos[2]],
                mode='text', text=[f"{angle_deg:.1f}°"],
                textfont=dict(color='black', size=12, family='Arial Black'),
                showlegend=False, hoverinfo='skip'
            ))

            # --- MULTIPLE SENSOR FOV CONE VISUALIZATION ---
            if sensors_dict:
                tmp_up = np.array([0,0,1]) if abs(v_cam_body[2]) < 0.9 else np.array([1,0,0])
                cam_right = np.cross(tmp_up, v_cam_body)
                cam_right = cam_right / np.linalg.norm(cam_right)
                cam_up = np.cross(v_cam_body, cam_right)
                cam_up = cam_up / np.linalg.norm(cam_up)

                sensor_colors = {'camera': 'gold', 'thermal': 'orange'}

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
                    
                    x_cone = [r_vec[0], pt1[0], pt2[0], pt3[0], pt4[0]]
                    y_cone = [r_vec[1], pt1[1], pt2[1], pt3[1], pt4[1]]
                    z_cone = [r_vec[2], pt1[2], pt2[2], pt3[2], pt4[2]]
                    
                    fig.add_trace(go.Mesh3d(
                        x=x_cone, y=y_cone, z=z_cone,
                        i=[0, 0, 0, 0], j=[1, 2, 3, 4], k=[2, 3, 4, 1],
                        color=color, opacity=0.15, showlegend=False, hoverinfo='skip'
                    ))
                    
                    # Wireframe Edges
                    for pt in [pt1, pt2, pt3, pt4]:
                        fig.add_trace(go.Scatter3d(
                            x=[r_vec[0], pt[0]], y=[r_vec[1], pt[1]], z=[r_vec[2], pt[2]],
                            mode='lines', line=dict(color=color, width=1, dash='dot'), showlegend=False, hoverinfo='skip'
                        ))
                    
                    # Base of the pyramid
                    fig.add_trace(go.Scatter3d(
                        x=[pt1[0], pt2[0], pt3[0], pt4[0], pt1[0]],
                        y=[pt1[1], pt2[1], pt3[1], pt4[1], pt1[1]],
                        z=[pt1[2], pt2[2], pt3[2], pt4[2], pt1[2]],
                        mode='lines', line=dict(color=color, width=1, dash='dot'), showlegend=False, hoverinfo='skip'
                    ))

    # 4. Sun Vector and Eclipse Annotations
    if all(col in df.columns for col in ['sun_x', 'sun_y', 'sun_z']):
        sun_vec = np.array([df['sun_x'].iloc[0], df['sun_y'].iloc[0], df['sun_z'].iloc[0]])
        sun_norm = np.linalg.norm(sun_vec)
        if sun_norm > 0:
            sun_dir = sun_vec / sun_norm
            start_pos = sun_dir * (max_range * 1.15)
            end_pos = start_pos - (sun_dir * R_ast * 0.5)
            fig.add_trace(go.Scatter3d(x=[start_pos[0], end_pos[0]], y=[start_pos[1], end_pos[1]], z=[start_pos[2], end_pos[2]], mode='lines', line=dict(color='peru', width=5), name='Incoming Sunlight'))
                      
    if 'eclipse_factor' in df.columns:
        mask = df['eclipse_factor'] == 0.0
        if mask.any():
            fig.add_trace(go.Scatter3d(x=rx[mask], y=ry[mask], z=rz[mask], mode='markers', marker=dict(color='black', size=4, opacity=0.7), name='Total Shadow'))

    # 5. Telemetry Text Box (HTML Annotation)
    metrics = calculate_revolutions(file_path)
    if metrics:
        info_html = (
            f"<b>TRAJECTORY ANALYSIS</b><br>"
            f"Duration: {metrics['duration']:.3f} days<br>"
            f"Shadow Time: {metrics['eclipse_total_min']:.2f} min<br>"
            f"Init Dist: {metrics['init']:.2f} m<br>"
            f"Final Dist: {metrics['final']:.2f} m<br>"
            f"Periapside: {metrics['peri']:.2f} m<br>"
            f"Apoapside: {metrics['apo']:.2f} m<br>"
            f"Revolutions: {metrics['revs']:.2f}"
        )
        if sensors_dict:
            info_html += f"<br><br><b>ACTIVE SENSORS ({sc_name}):</b>"
            if 'camera' in sensors_dict:
                info_html += f"<br> - Camera: {sensors_dict['camera'][0]}x{sensors_dict['camera'][1]}°"
            if 'thermal' in sensors_dict:
                info_html += f"<br> - Thermal: {sensors_dict['thermal'][0]}x{sensors_dict['thermal'][1]}°"
            
        fig.add_annotation(
            text=info_html, align='left', showarrow=False,
            xref='paper', yref='paper', x=0.01, y=0.98,
            bgcolor='rgba(255,255,255,0.85)', bordercolor='gray', borderwidth=1,
            font=dict(size=12, family="monospace")
        )

    # Final Layout Adjustments
    axis_limits = dict(range=[-max_range*1.1, max_range*1.1])
    fig.update_layout(
        title="Interactive 3D Orbital Trajectory",
        scene=dict(
            xaxis=dict(title='X [m]', **axis_limits), 
            yaxis=dict(title='Y [m]', **axis_limits), 
            zaxis=dict(title='Z [m]', **axis_limits), 
            aspectmode='cube'
        ),
        legend=dict(x=0.85, y=0.9), margin=dict(l=0, r=0, b=0, t=40)
    )

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, "interactive_trajectory.html")
        fig.write_html(save_path)
        print(f"Saved interactive 3D plot to {save_path}")

    fig.show(renderer='browser')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Interactive 3D Trajectory")
    parser.add_argument('--input', type=str, default="results/sim_data.csv", help="Input telemetry file")
    parser.add_argument('--outdir', type=str, default=None, help="Directory to save the HTML plot")
    parser.add_argument('--cameraside', type=str, default='+Z', choices=['+X', '-X', '+Y', '-Y', '+Z', '-Z'])
    parser.add_argument('--num_frames', type=int, default=8, help="Number of attitude frames to display (0 = none)")
    parser.add_argument('--ast_scale', type=float, default=1.0, help="Visual magnification factor for the asteroid geometry")
    
    # NEW: Multiple Sensors Argument
    parser.add_argument('--sensors', type=str, nargs='+', choices=['camera', 'thermal'], help="List of sensors to visualize (e.g., --sensors camera thermal)")
    parser.add_argument('--sc', type=str, default='Orbiter', choices=['Orbiter', 'CubeSat'], help="Spacecraft profile to load FOVs from Excel")
    
    args = parser.parse_args()
    
    plot_trajectory_plotly(
        file_path=args.input, 
        outdir=args.outdir, 
        cameraside=args.cameraside, 
        num_frames=args.num_frames, 
        ast_scale=args.ast_scale,
        requested_sensors=args.sensors,
        sc_name=args.sc
    )