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

def get_asteroid_dcm(t, spin_rate_rad_s=1.0416666666666666e-04):
    angle = spin_rate_rad_s * t
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    
    dcm = np.array([
        [cos_a, -sin_a, 0.0],
        [sin_a,  cos_a, 0.0],
        [0.0,    0.0,   1.0]
    ])
    return dcm

def tilt_camera_vector(v_cam_nominal, tilt_deg):
    """
    Applies an off-nadir tilt to the camera vector (Yaw/Left-Right).
    Automatically selects a deterministic orthogonal axis to yaw around 
    based on which spacecraft face the camera is mounted on.
    """
    if tilt_deg == 0.0:
        return v_cam_nominal
        
    tilt_rad = np.radians(tilt_deg)
    
    # "Face-Aware" Axis Selection for YAW (Left/Right)
    if abs(v_cam_nominal[2]) > 0.9:   # Face is +Z or -Z -> Yaw around X
        axis = np.array([1.0, 0.0, 0.0])
    elif abs(v_cam_nominal[1]) > 0.9: # Face is +Y or -Y -> Yaw around Z
        axis = np.array([0.0, 0.0, 1.0])
    else:                             # Face is +X or -X -> Yaw around Y
        axis = np.array([0.0, 1.0, 0.0])
        
    # Rodrigues' rotation formula
    v_tilt = v_cam_nominal * np.cos(tilt_rad) + np.cross(axis, v_cam_nominal) * np.sin(tilt_rad) + axis * np.dot(axis, v_cam_nominal) * (1 - np.cos(tilt_rad))
    return v_tilt / np.linalg.norm(v_tilt)

def plot_motion(file_path="results/sim_data.csv", obj_path="data/2008_EV5.obj", outdir=None, cameraside='+Z', ast_scale=1.0, sc_name="CubeSat", requested_sensors=None, cam_tilt=0.0, theme='dark'):
    try:
        df = pd.read_csv(file_path).dropna(subset=['rx', 'ry', 'rz', 'time'])
    except FileNotFoundError:
        print(f"Error: The file {file_path} does not exist.")
        return

    rx, ry, rz = df['rx'].values, df['ry'].values, df['rz'].values
    times = df['time'].values
    if len(rx) == 0: return
    
    fig = go.Figure()

    if requested_sensors is None:
        requested_sensors = []
    sensors_dict = load_sensors_fov(sc_name=sc_name, requested_sensors=requested_sensors)

    # Theme Configuration
    if theme == 'dark':
        ast_color = '#7e5a40'
        bg_color = '#070712'
        grid_color = '#38385a'
        text_color = '#ffffff'
        annot_bg = 'rgba(20, 20, 30, 0.85)'
        annot_border = 'cyan'
        annot_text = 'cyan'
        ast_lighting = dict(ambient=0.6, diffuse=0.8, roughness=0.8, specular=0.2, fresnel=0.1) # Brighter ambient
    else:
        ast_color = '#4b3621'
        bg_color = '#ffffff'
        grid_color = '#e5e5e5'
        text_color = '#000000'
        annot_bg = 'rgba(255, 255, 255, 0.85)'
        annot_border = 'gray'
        annot_text = 'black'
        ast_lighting = dict(ambient=0.4, diffuse=0.8, roughness=0.8, specular=0.1, fresnel=0.1)

    # 1. Load Asteroid Mesh
    R_ast = 225.0 * ast_scale
    mesh_vertices = None
    mesh_faces = None
    
    if os.path.exists(obj_path):
        try:
            mesh = trimesh.load(obj_path)
            if mesh.bounding_box.extents.max() < 10.0:
                mesh.apply_scale(1000.0)
            if ast_scale != 1.0:
                mesh.apply_scale(ast_scale)
            
            mesh_vertices = mesh.vertices
            mesh_faces = mesh.faces
        except Exception as e:
            print(f"Error loading mesh: {e}")
            
    if mesh_vertices is None:
        print("Using spherical fallback for asteroid.")
        u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
        x_sph = (R_ast * np.cos(u) * np.sin(v)).flatten()
        y_sph = (R_ast * np.sin(u) * np.sin(v)).flatten()
        z_sph = (R_ast * np.cos(v)).flatten()
        mesh_vertices = np.column_stack((x_sph, y_sph, z_sph))
        is_sphere = True
    else:
        is_sphere = False

    # 1.B Load Spacecraft Mesh (.STL)
    sc_obj_path = f"data/{sc_name.lower()}.stl" 
    sc_vertices = None
    sc_faces = None
    if os.path.exists(sc_obj_path):
        try:
            sc_mesh = trimesh.load(sc_obj_path)
            sc_mesh.vertices -= sc_mesh.centroid
            max_range = np.max([np.abs(rx).max(), np.abs(ry).max(), np.abs(rz).max()])
            arrow_len = max_range * 0.15 
            max_cad_extent = sc_mesh.bounding_box.extents.max()
            target_cad_size = arrow_len * 2 
            scale_factor = target_cad_size / max_cad_extent
            sc_mesh.apply_scale(scale_factor)
            sc_vertices = sc_mesh.vertices
            sc_faces = sc_mesh.faces
        except Exception as e:
            print(f"Error loading spacecraft mesh: {e}")

    max_range = np.max([np.abs(rx).max(), np.abs(ry).max(), np.abs(rz).max()])
    arrow_len = max_range * 0.15 
    
    cam_vecs = {'+X': [1,0,0], '-X': [-1,0,0], '+Y': [0,1,0], '-Y': [0,-1,0], '+Z': [0,0,1], '-Z': [0,0,-1]}
    
    # Apply Face-Aware Tilt Logic
    v_cam_nominal = np.array(cam_vecs.get(cameraside, [0,0,1]))
    v_cam_body = tilt_camera_vector(v_cam_nominal, cam_tilt)
    
    x_body, y_body, z_body = np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])

    # Decimate data for smooth animation (~150 frames)
    total_steps = len(df)
    step_size = max(1, total_steps // 150)
    anim_indices = list(range(0, total_steps, step_size))
    if anim_indices[-1] != total_steps - 1:
        anim_indices.append(total_steps - 1)

    print("Building animation frames...")

    def get_frame_data(i):
        t = times[i]
        r_vec = np.array([rx[i], ry[i], rz[i]])
        qs, qv = df['q0'].iloc[i], np.array([df['q1'].iloc[i], df['q2'].iloc[i], df['q3'].iloc[i]])
        
        x_aci = rotate_body_to_aci(x_body, qs, qv) * arrow_len + r_vec
        y_aci = rotate_body_to_aci(y_body, qs, qv) * arrow_len + r_vec
        z_aci = rotate_body_to_aci(z_body, qs, qv) * arrow_len + r_vec
        
        # Camera ray natively points to the tilted direction
        cam_aci = rotate_body_to_aci(v_cam_body, qs, qv) * (arrow_len * 1.5) + r_vec

        dcm = get_asteroid_dcm(t)
        rotated_vertices = np.dot(mesh_vertices, dcm.T)

        traces = []
        
        if is_sphere:
            traces.append(go.Scatter3d(x=rotated_vertices[:,0], y=rotated_vertices[:,1], z=rotated_vertices[:,2], mode='markers', marker=dict(color=ast_color, size=2), showlegend=False))
        else:
            traces.append(go.Mesh3d(
                x=rotated_vertices[:, 0], y=rotated_vertices[:, 1], z=rotated_vertices[:, 2],
                i=mesh_faces[:, 0], j=mesh_faces[:, 1], k=mesh_faces[:, 2],
                color=ast_color, opacity=1.0, lighting=ast_lighting, showlegend=False, hoverinfo='skip' 
            ))

        if sc_vertices is not None:
            sc_rotated_verts = np.zeros_like(sc_vertices)
            for v_idx, v in enumerate(sc_vertices):
                sc_rotated_verts[v_idx] = rotate_body_to_aci(v, qs, qv)
            
            sc_translated_verts = sc_rotated_verts + r_vec
            
            traces.append(go.Mesh3d(
                x=sc_translated_verts[:, 0], y=sc_translated_verts[:, 1], z=sc_translated_verts[:, 2],
                i=sc_faces[:, 0], j=sc_faces[:, 1], k=sc_faces[:, 2],
                color='silver', opacity=1.0, flatshading=True, showlegend=False, hoverinfo='skip', name=sc_name
            ))
        else:
            traces.append(go.Scatter3d(x=[r_vec[0]], y=[r_vec[1]], z=[r_vec[2]], mode='markers', marker=dict(color='yellow', size=8), showlegend=False, name=sc_name))

        traces.extend([
            go.Scatter3d(x=[r_vec[0], x_aci[0]], y=[r_vec[1], x_aci[1]], z=[r_vec[2], x_aci[2]], mode='lines', line=dict(color='red', width=4), showlegend=False),
            go.Scatter3d(x=[r_vec[0], y_aci[0]], y=[r_vec[1], y_aci[1]], z=[r_vec[2], y_aci[2]], mode='lines', line=dict(color='green', width=4), showlegend=False),
            go.Scatter3d(x=[r_vec[0], z_aci[0]], y=[r_vec[1], z_aci[1]], z=[r_vec[2], z_aci[2]], mode='lines', line=dict(color='blue', width=4), showlegend=False),
            go.Scatter3d(x=[r_vec[0], cam_aci[0]], y=[r_vec[1], cam_aci[1]], z=[r_vec[2], cam_aci[2]], mode='lines', line=dict(color='magenta', width=5, dash='dot'), showlegend=False, name='Camera')
        ])

        if sensors_dict:
            # Reconstruct orthogonal basis perfectly aligned with the tilted camera vector
            tmp_up = np.array([0,0,1]) if abs(v_cam_body[2]) < 0.9 else np.array([1,0,0])
            cam_right = np.cross(tmp_up, v_cam_body)
            cam_right = cam_right / np.linalg.norm(cam_right)
            cam_up = np.cross(v_cam_body, cam_right)
            cam_up = cam_up / np.linalg.norm(cam_up)

            sensor_colors = {'camera': 'deepskyblue', 'thermal': 'crimson'}

            for sensor_name, (fov_x_deg, fov_y_deg) in sensors_dict.items():
                color = sensor_colors.get(sensor_name, 'cyan')
                
                tan_half_fov_x = np.tan(np.radians(fov_x_deg / 2.0))
                tan_half_fov_y = np.tan(np.radians(fov_y_deg / 2.0))

                # Build the tilted rectangular cone
                c1_body = v_cam_body + tan_half_fov_x * cam_right + tan_half_fov_y * cam_up
                c2_body = v_cam_body - tan_half_fov_x * cam_right + tan_half_fov_y * cam_up
                c3_body = v_cam_body - tan_half_fov_x * cam_right - tan_half_fov_y * cam_up
                c4_body = v_cam_body + tan_half_fov_x * cam_right - tan_half_fov_y * cam_up

                c1_aci = rotate_body_to_aci(c1_body / np.linalg.norm(c1_body), qs, qv)
                c2_aci = rotate_body_to_aci(c2_body / np.linalg.norm(c2_body), qs, qv)
                c3_aci = rotate_body_to_aci(c3_body / np.linalg.norm(c3_body), qs, qv)
                c4_aci = rotate_body_to_aci(c4_body / np.linalg.norm(c4_body), qs, qv)

                r_norm = np.linalg.norm(r_vec)
                pt1 = r_vec + c1_aci * r_norm
                pt2 = r_vec + c2_aci * r_norm
                pt3 = r_vec + c3_aci * r_norm
                pt4 = r_vec + c4_aci * r_norm
                
                x_cone = [r_vec[0], pt1[0], pt2[0], pt3[0], pt4[0]]
                y_cone = [r_vec[1], pt1[1], pt2[1], pt3[1], pt4[1]]
                z_cone = [r_vec[2], pt1[2], pt2[2], pt3[2], pt4[2]]
                
                traces.append(go.Mesh3d(
                    x=x_cone, y=y_cone, z=z_cone,
                    i=[0, 0, 0, 0], j=[1, 2, 3, 4], k=[2, 3, 4, 1],
                    color=color, opacity=0.15, showlegend=False, hoverinfo='skip'
                ))
            
        return traces

    initial_traces = get_frame_data(0)
    for trace in initial_traces:
        fig.add_trace(trace)

    traj_color = 'rgba(150, 150, 150, 0.4)' if theme == 'dark' else 'rgba(100, 100, 100, 0.6)'
    fig.add_trace(go.Scatter3d(x=rx, y=ry, z=rz, mode='lines', line=dict(color=traj_color, width=1, dash='dot'), showlegend=False, hoverinfo='skip'))

    frames = []
    trace_indices = list(range(len(initial_traces)))
    
    for k in anim_indices:
        frame_traces = get_frame_data(k)
        frames.append(go.Frame(data=frame_traces, name=str(k), traces=trace_indices))

    fig.frames = frames

    axis_limits = dict(range=[-max_range*1.1, max_range*1.1])
    
    info_html = (
        f"<b>INERTIAL HOVERING</b><br>"
        f"Spacecraft: {sc_name}<br>"
    )
    if cam_tilt != 0.0:
        info_html += f"<b>Camera Yaw Tilt: {cam_tilt}°</b><br>"
        
    if sensors_dict:
        info_html += "<br><b>Active Sensors:</b>"
        if 'camera' in sensors_dict:
            info_html += f"<br> - Optic: {sensors_dict['camera'][0]}x{sensors_dict['camera'][1]}°"
        if 'thermal' in sensors_dict:
            info_html += f"<br> - Thermal: {sensors_dict['thermal'][0]}x{sensors_dict['thermal'][1]}°"
            
    fig.add_annotation(
        text=info_html, align='left', showarrow=False,
        xref='paper', yref='paper', x=0.01, y=0.98,
        bgcolor=annot_bg, bordercolor=annot_border, borderwidth=1,
        font=dict(size=12, family="monospace", color=annot_text)
    )
    
    # FIXED: Replaced 'titlefont=...' with 'title=dict(text=..., font=dict(...))'
    fig.update_layout(
        title=dict(text="Deep Space Navigation (ACI Frame)", font=dict(color=text_color)),
        paper_bgcolor=bg_color,
        plot_bgcolor=bg_color,
        scene=dict(
            xaxis=dict(title=dict(text='X [m]', font=dict(color=text_color)), **axis_limits, backgroundcolor=bg_color, gridcolor=grid_color, showbackground=True, zerolinecolor=grid_color, tickfont=dict(color=text_color)), 
            yaxis=dict(title=dict(text='Y [m]', font=dict(color=text_color)), **axis_limits, backgroundcolor=bg_color, gridcolor=grid_color, showbackground=True, zerolinecolor=grid_color, tickfont=dict(color=text_color)), 
            zaxis=dict(title=dict(text='Z [m]', font=dict(color=text_color)), **axis_limits, backgroundcolor=bg_color, gridcolor=grid_color, showbackground=True, zerolinecolor=grid_color, tickfont=dict(color=text_color)), 
            aspectmode='cube'
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            y=1.0,
            x=0.05,
            xanchor="left",
            yanchor="top",
            pad=dict(t=0, r=10),
            buttons=[
                dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=50, redraw=True), fromcurrent=True, mode="immediate")]),
                dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
            ],
            font=dict(color='black')
        )],
        margin=dict(l=0, r=0, b=0, t=40)
    )

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, "inertial_hovering_anim.html")
        fig.write_html(save_path)
        print(f"Saved animation to {save_path}")

    fig.show(renderer='browser')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot Interactive 3D Trajectory")
    parser.add_argument('--input', type=str, default="results/sim_data.csv", help="Input telemetry file")
    parser.add_argument('--outdir', type=str, default=None, help="Directory to save the HTML plot")
    parser.add_argument('--cameraside', type=str, default='-Z', choices=['+X', '-X', '+Y', '-Y', '+Z', '-Z'])
    parser.add_argument('--ast_scale', type=float, default=1.0, help="Visual magnification factor for the asteroid geometry")
    parser.add_argument('--sensors', type=str, nargs='+', choices=['camera', 'thermal'], help="List of sensors to visualize")
    parser.add_argument('--sc', type=str, default='CubeSat', choices=['Orbiter', 'CubeSat'], help="Spacecraft profile")
    parser.add_argument('--cam_tilt', type=float, default=0.0, help="Yaw tilt angle of the camera beam in degrees relative to the nominal face.")
    
    # NEW ARGUMENT FOR THEME
    parser.add_argument('--theme', type=str, default='dark', choices=['dark', 'light'], help="Select the UI theme (dark or light)")
    
    args = parser.parse_args()
    
    plot_motion(
        file_path=args.input, 
        outdir=args.outdir, 
        cameraside=args.cameraside, 
        ast_scale=args.ast_scale,
        requested_sensors=args.sensors,
        sc_name=args.sc,
        cam_tilt=args.cam_tilt,
        theme=args.theme
    )