# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 15:44:39 2026

@author: Emanuele
"""

import pandas as pd
import argparse
import time
import sys
import numpy as np  
import trimesh # NEW: Imported for topographic GNC
import os # Added for path operations

from src.environment import Environment
from models.orbiter import Orbiter
from models.cubesat import CubeSat
from src.integrator import step_integrator
from src.math_utils import inertial_to_body
from src.data_loader import load_initial_state, load_sensor_config, load_actuator_config, load_geometry_config
from gnc.navigation import NavigationSystem
from gnc.guidance import GuidanceEngine
from gnc.control import ControlSystem, TranslationalController
from tqdm import tqdm
from datetime import datetime
from datetime import timedelta 

def main():
    # 1. Parse command line arguments for execution flexibility
    parser = argparse.ArgumentParser(description="6-DOF Simulation of Spacecraft around 2008 EV5")
    parser.add_argument('--outdir', type=str, required=True, help="Mandatory folder name to save the telemetry CSV")
    parser.add_argument('--dt', type=float, default=0.1, help="Integration time step in seconds")
    parser.add_argument('--duration', type=float, default=3600.0, help="Simulation duration in seconds (Acts as Timeout if target is set)")
    parser.add_argument('--days', type=float, default=0.0, help="Simulation duration in days (converted to seconds)")
    parser.add_argument('--output', type=str, default="results/sim_data.csv", help="Output telemetry file")
    parser.add_argument('--sc', type=str, default='Orbiter', choices=['Orbiter', 'CubeSat'], 
                        help="Select the spacecraft to simulate: Orbiter or CubeSat")
    parser.add_argument('--utcstart', type=str, default="NaN", help="Start date in UTC: YYYY-MM-DDTHH:MM:SS")
    parser.add_argument('--utcend', type=str, default="NaN", help="End date in UTC: YYYY-MM-DDTHH:MM:SS")
    parser.add_argument('--profile', type=str, default='orbit_tracking', 
                        choices=['inertial_fixed', 'nadir_pointing', 'orbit_tracking', 'body_hovering', 'inertial_hovering',
                                 'topographic_hovering', 'controlled_descent', 'landing', 'ascent', 'safe_orbit', 'transfer', 'terminator_orbit', 'loose_orbit', 'touch_and_go'], 
                        help="Select the mission GNC profile")
    parser.add_argument('--cameraside', type=str, default='-Z', 
                        choices=['+X', '-X', '+Y', '-Y', '+Z', '-Z', 'None'], 
                        help="Select body face to point towards Nadir. Use 'None' to disable active pointing.")
    # New Flag for hardware override
    parser.add_argument('--enable_bidirectional', action='store_true', 
                        help="Override CubeSat hardware to allow bidirectional thrust (+Z and -Z) without slew maneuvers.")
    parser.add_argument('--hx', type=float, default=2000.0, help="Hovering target X coordinate in Asteroid Body frame (m)")
    parser.add_argument('--hy', type=float, default=0.0, help="Hovering target Y coordinate in Asteroid Body frame (m)")
    parser.add_argument('--hz', type=float, default=0.0, help="Hovering target Z coordinate in Asteroid Body frame (m)")
    
    # Target-based termination arguments
    parser.add_argument('--end_x', type=float, default=None, help="End-of-mission target X coordinate (m)")
    parser.add_argument('--end_y', type=float, default=None, help="End-of-mission target Y coordinate (m)")
    parser.add_argument('--end_z', type=float, default=None, help="End-of-mission target Z coordinate (m)")
    parser.add_argument('--end_tol', type=float, default=5.0, help="Distance tolerance to trigger mission end (m)")
    parser.add_argument('--v_app', type=float, default=0.15, help="Max approach/descent velocity limit (m/s)")

    # Toggle for GMAT Benchmark
    parser.add_argument('--gmat_validation', action='store_true', help="Enable Cannonball SRP model and disable GNC for GMAT validation")
    parser.add_argument('--integrator', type=str, default='rk4', 
                        choices=['euler', 'rk2', 'rk4'], 
                        help="Select the numerical integration scheme")
    
    # Decimation factor for telemetry logging
    parser.add_argument('--log_step', type=int, default=10, 
                        help="Save telemetry every N integration steps")
    # Auto-Circularize argument
    parser.add_argument('--circularize', action='store_true', 
                        help="Auto-calculate and inject Keplerian circular velocity based on initial position")
    
    args = parser.parse_args()
    
    # --- Create output directory hierarchy ---
    output_folder = os.path.join("results", args.outdir)
    os.makedirs(output_folder, exist_ok=True)
    
    print(f"Telemetry will be saved to: {output_folder}")

    dt = args.dt
    
    # Calculate the total requested duration from both --days and --duration
    requested_duration = args.duration + (args.days * 86400.0)
    
    if args.utcstart == "NaN" and args.utcend == "NaN":
        utc_start = "2038-06-01T12:00:00"
        t_final = requested_duration
    if args.utcstart != "NaN" and args.utcend == "NaN":
        utc_start = args.utcstart
        t_final = requested_duration
    if args.utcstart == "NaN" and args.utcend != "NaN":
        utc_start = "2038-06-01T12:00:00"
        
        formato = "%Y-%m-%dT%H:%M:%S"
        try:
            t1 = datetime.strptime(utc_start, formato)
            t2 = datetime.strptime(args.utcend, formato)
            t_final = (t2 - t1).total_seconds()
            
            if t_final <= 0:
                print("Error: The end date (utcend) must be next to the start date (utcstart).")
                sys.exit(1)
        except ValueError:
            print(f"Error in date format. Use {formato}")
            sys.exit(1)
        
    if args.utcstart != "NaN" and args.utcend != "NaN":
        utc_start = args.utcstart
    
        formato = "%Y-%m-%dT%H:%M:%S"
        try:
            t1 = datetime.strptime(args.utcstart, formato)
            t2 = datetime.strptime(args.utcend, formato)
            t_final = (t2 - t1).total_seconds()
            
            if t_final <= 0:
                print("Error: The end date (utcend) must be next to the start date (utcstart).")
                sys.exit(1)
        except ValueError:
            print(f"Error in date format. Use {formato}")
            sys.exit(1)

    # Check if target-based termination is requested
    target_termination = False
    if args.end_x is not None and args.end_y is not None and args.end_z is not None:
        target_termination = True
        end_target = np.array([args.end_x, args.end_y, args.end_z])
        end_tol = args.end_tol

    print(f"Starting simulation. Default start date: {utc_start}, dt={dt}s")
    if target_termination:
        print(f"Mission End Condition: Reach target {end_target}m with tolerance {end_tol}m")
        print(f"Failsafe Timeout: {t_final}s")
    else:
        print(f"Mission End Condition: Time limit {t_final}s")
        
    print(f"GNC Profile: {args.profile} | Target Side: {args.cameraside}")
    if args.gmat_validation:
        print("WARNING: GMAT Validation Mode is ACTIVE. SRP is spherical. GNC is DISABLED.")

    # 2. Initialize Environment (Loads SPICE kernels and Harmonics)
    env = Environment(kernel_dir="data/kernels/")
    
    # Set the absolute start time for ephemerides
    et_start = env.get_ephemeris_time(utc_start)
    
    # 3. Initialize Spacecraft based on command line argument
    config_file = "data/spacecraft_config.xlsx"
    
    # Loading dynamic initial state
    initial_state = load_initial_state(config_file, args.sc)
    
    # --- AUTO-CIRCULARIZE LOGIC ---
    if args.circularize:
        r_vec = initial_state[0:3]
        r_norm = np.linalg.norm(r_vec)
        mu_ast = env.get_mu()
        
        # Calculate circular velocity magnitude: v = sqrt(mu/r)
        v_mag = np.sqrt(mu_ast / r_norm)
        
        # Determine velocity direction (perpendicular to position and Z-axis)
        z_axis = np.array([0.0, 0.0, 1.0])
        v_dir = np.cross(z_axis, r_vec)
        
        # Fallback if spacecraft is exactly over the poles (Z-axis singularity)
        if np.linalg.norm(v_dir) < 1e-6:
            v_dir = np.array([0.0, 1.0, 0.0]) # Force an orbit over the X-axis
        else:
            v_dir = v_dir / np.linalg.norm(v_dir)
            
        # Inject the calculated velocity into the initial state
        initial_state[3:6] = v_dir * v_mag
        print(f"[*] Circularize ACTIVE: Injected ideal orbital velocity {initial_state[3:6]} m/s (|v|={v_mag:.5f} m/s)")
    
    if args.sc == 'Orbiter':
        spacecraft = Orbiter(initial_state, config_file="data/spacecraft_config.xlsx")
        print("Initialized: Orbiter")
    elif args.sc == 'CubeSat':
        spacecraft = CubeSat(initial_state, config_file="data/spacecraft_config.xlsx")
        print("Initialized: CubeSat")

    # Save initial inertia for dynamic gain scheduling
    initial_state_inertia_tensor = spacecraft.I.copy()

    # 4. Initialize GNC Subsystems
    att_std, rate_std = load_sensor_config(config_file, args.sc)
    
    # Dynamic loading of actuator limits, Isp, Electrical Power, Propellant Fraction, and MIB from Excel
    rw_max_mom, max_thrust_limit, thruster_isp, rw_idle_power_W, torque_to_power_k, main_valve_power_W, rcs_valve_power_W, prop_fraction, mib_N, rcs_config_dict = load_actuator_config(config_file, args.sc)
    
    # Dynamic Dry Mass Calculation
    initial_wet_mass = spacecraft.mass
    prop_mass_capacity = initial_wet_mass * prop_fraction
    dry_mass = initial_wet_mass - prop_mass_capacity

    # Load structural geometry and inject it into the spacecraft object
    main_off, rcs_imb, rcs_arm = load_geometry_config(config_file, args.sc)
    spacecraft.set_geometry(main_off, rcs_imb, rcs_arm)
    
    nav = NavigationSystem(attitude_noise_std=att_std, rate_noise_std=rate_std)
    gui = GuidanceEngine()
    
    # --- AUTO-TUNE ATTITUDE CONTROLLER ---
    ctrl = ControlSystem(rw_max_momentum=rw_max_mom)
    
    if args.sc == 'Orbiter':
        # Massive Orbiter (1600kg+). Requires gentle gains to avoid saturating reaction wheels
        # due to parasitic torques from powerful main engines.
        att_wn = 0.005
    elif args.sc == 'CubeSat':
        # Agile CubeSat (20kg). Requires tight control due to low inertia and weak thrusters.
        att_wn = 0.03
    else:
        # Fallback
        att_wn = 0.01 
        
    ctrl.tune_gains_from_inertia(spacecraft.I, wn=att_wn, zeta=1.0) 

    # Translational Control (with dynamic MIB limit)
    ctrl_trans = TranslationalController(
        mass=spacecraft.mass, 
        max_thrust=max_thrust_limit, 
        max_approach_v=args.v_app,
        mib_N=mib_N
    )
    ctrl_trans.tune_gains(wn=0.02, zeta=1.0)

    # GNC operational variables
    mission_profile = args.profile
    camera_side = args.cameraside
    
    # Fake a valid side for the mathematical GNC block to prevent string errors.
    # The result will be ignored later if the mode is 'None'.
    camera_side = '+Z' if args.cameraside == 'None' else args.cameraside

    # Setup Translational GNC - Pre-loop
    mu_asteroid = env.get_mu() 
    r_ref_ideal = initial_state[0:3].copy()
    v_ref_ideal = initial_state[3:6].copy()
    r_hover_target = np.array([args.hx, args.hy, args.hz])
    
    g0 = 9.80665
    total_dv = 0.0
    consumed_prop = 0.0
    
    # --- TOPOGRAPHIC GNC SETUP ---
    if mission_profile == 'topographic_hovering':
        print("Loading 2008 EV5 mesh for Topographic Pointing...")
        try:
            asteroid_mesh = trimesh.load("data/2008_EV5.obj")
            # Ensure the mesh is scaled to meters, not km
            if asteroid_mesh.bounding_box.extents.max() < 10.0:
                asteroid_mesh.apply_scale(1000.0)
        except Exception as e:
            print(f"CRITICAL: Failed to load topographic mesh: {e}")
            sys.exit(1)
            
        # Variables for topographic update rate limiting (avoids CPU freezing)
        last_normal_update_t = -999.0
        cached_target_vec_aci = np.array([0.0, 0.0, -1.0])

    # 4.1. Telemetry Logging Setup
    telemetry = []

    # 5. Main Simulation Loop
    num_steps = int(t_final / dt)
    t = 0.0
    start_time_cpu = time.time()
    
    step_counter = 0
    last_tuned_mass = spacecraft.mass
    
    tag_start_time = -1.0
    ascent_printed = False

    with tqdm(total=num_steps if not target_termination else None, desc="Simulating", unit="step") as pbar:
        while True:
            # 5.0. Termination Conditions
            if target_termination:
                dist_to_target = np.linalg.norm(spacecraft.state[0:3] - end_target)
                if dist_to_target <= end_tol:
                    print(f"\n[SUCCESS] Target reached! Distance: {dist_to_target:.2f}m at t={t:.2f}s")
                    break
            
            # Failsafe / Standard Time limit
            if t >= t_final:
                if target_termination:
                    print(f"\n[FAILSAFE] Target not reached within the timeout of {t_final}s. Terminating.")
                break

            # 5a. Update absolute time
            current_et = et_start + t
        
            # 5b. Reset forces and torques from previous step
            spacecraft.clear_accumulator()

            # 5c. Environmental Perturbations
            r_aci = spacecraft.state[0:3]
            v_aci = spacecraft.state[3:6] 
            
            # --- Gravity ---
            g_aci = env.get_gravity_aci(r_aci, t)
            f_gravity = g_aci * spacecraft.mass
            spacecraft.apply_force(f_gravity)
        
            # --- Solar Radiation Pressure (SRP) with Eclipse Model ---
            r_sun_aci = env.get_sun_vector_aci(current_et)
            q_current = spacecraft.state[6:10]
            
            eclipse_factor = env.get_eclipse_factor(r_aci, r_sun_aci)
            
            if eclipse_factor > 0.0:
                r_sun_body = inertial_to_body(r_sun_aci, q_current)
                
                f_srp_body, t_srp_body = spacecraft.compute_srp_dynamics(
                    r_sun_body, 
                    gmat_validation=args.gmat_validation, 
                    Cr_gmat=0.0 # <-- Adjust as needed
                )
                
                f_srp_body = f_srp_body * eclipse_factor
                t_srp_body = t_srp_body * eclipse_factor
                
                q_conj = np.array([q_current[0], -q_current[1], -q_current[2], -q_current[3]])
                f_srp_aci = inertial_to_body(f_srp_body, q_conj)
                
                spacecraft.apply_force(f_srp_aci)
                spacecraft.apply_torque(t_srp_body)

            # 5d. GNC / Control Block
            if args.gmat_validation:
                torque_cmd = np.zeros(3)
                force_cmd = np.zeros(3)
                rw_mom = np.zeros(3)
                rcs_flag = 0
                f_mag = 0.0
            else:
                q_est, w_est = nav.estimate_attitude(spacecraft.state)
                r_est = spacecraft.state[0:3]
                v_est = spacecraft.state[3:6]
                
                r_ref_ideal, v_ref_ideal = gui.step_ideal_orbit_reference(r_ref_ideal, v_ref_ideal, mu_asteroid, dt)

                match mission_profile:
                    case 'inertial_fixed':
                        q_target = np.array([0.0, 0.0, 0.0, 1.0])
                        w_target = np.zeros(3)
                        force_cmd = np.zeros(3)
                        
                    case 'nadir_pointing':
                        q_target, w_target = gui.get_generalized_nadir_target(
                            r_est, v_est, target_side=camera_side
                        )
                        force_cmd = np.zeros(3)
                        
                    case 'orbit_tracking':
                        q_target, w_target = gui.get_generalized_nadir_target(
                            r_est, v_est, target_side=camera_side
                        )
                        
                        r_norm_ref = np.linalg.norm(r_ref_ideal)
                        a_target = -(mu_asteroid / (r_norm_ref**3)) * r_ref_ideal
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        # Orbit maintenance allows a loose tolerance (e.g., 10m)
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_ref_ideal, v_ref_ideal, feedforward_accel=a_ff, db_r=10.0, db_v=0.02
                        )
                        
                    case 'safe_orbit':
                        # --- 1. ATTITUDE MAINTENANCE (SCIENCE MODE - ZERO PROPELLANT COST) ---
                        # The camera remains locked to the asteroid surface using reaction wheels.
                        q_target, w_target = gui.get_generalized_nadir_target(
                            r_est, v_est, target_side=camera_side
                        )
                        
                        # --- 2. BASELINE ORBITAL DYNAMICS ---
                        r_norm_ref = np.linalg.norm(r_ref_ideal)
                        a_target = -(mu_asteroid / (r_norm_ref**3)) * r_ref_ideal
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        # --- 3. RELAXED TRANSLATIONAL CONTROL (TERMINATOR ORBIT) ---
                        # db_r at 500 meters: the spacecraft is free to drift and deform its orbit
                        # under the influence of natural gravitational harmonics. The engine fires
                        # only to prevent surface collision or orbital escape.
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_ref_ideal, v_ref_ideal, feedforward_accel=a_ff, 
                            db_r=200.0, db_v=0.002
                        )

                    case 'terminator_orbit':
                        # --- 1. ATTITUDE MANAGEMENT ---
                        if camera_side == 'None':
                            q_target = q_est.copy()
                            w_target = np.zeros(3)
                        else:
                            q_target, w_target = gui.get_generalized_nadir_target(
                                r_est, v_est, target_side=camera_side
                            )
                        
                        # --- 2. DYNAMIC TERMINATOR ORBIT GENERATION ---
                        r_sun_aci = env.get_sun_vector_aci(current_et)
                        sun_dir = r_sun_aci / np.linalg.norm(r_sun_aci)
                        
                        # Lock the target radius to the initial injection altitude
                        target_radius = np.linalg.norm(initial_state[0:3]) 
                        
                        # Project current position onto the shadow plane
                        out_of_plane_dist = np.dot(r_est, sun_dir)
                        r_proj = r_est - (out_of_plane_dist * sun_dir)
                        
                        # Handle singularity if starting exactly on the Earth-Sun axis
                        if np.linalg.norm(r_proj) < 1e-6:
                            tmp_axis = np.array([1.0, 0.0, 0.0]) if abs(sun_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                            r_proj = np.cross(sun_dir, tmp_axis)
                            
                        # Scale the projected point to maintain orbital altitude
                        r_target = (r_proj / np.linalg.norm(r_proj)) * target_radius
                        
                        # Target velocity must be the ideal circular velocity on the terminator plane
                        v_dir = np.cross(sun_dir, r_target)
                        v_dir = v_dir / np.linalg.norm(v_dir)
                        v_circ = np.sqrt(mu_asteroid / target_radius)
                        v_target = v_dir * v_circ
                        
                        # --- 3. DYNAMIC MANEUVER MANAGEMENT ---
                        # Feedforward is the centripetal acceleration minus actual gravity
                        a_target = -(mu_asteroid / (target_radius**3)) * r_target
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        abs_oop_dist = abs(out_of_plane_dist)
                        
                        if abs_oop_dist > 50.0:
                            # PHASE 1: ACTIVE INJECTION (Orbital Plane Change)
                            # Tight tolerances to force the engine to execute the transfer
                            force_cmd = ctrl_trans.compute_control_force(
                                r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                                v_limit=0.1, db_r=10.0, db_v=0.01
                            )
                        else:
                            # PHASE 2: PASSIVE STATION KEEPING (Hibernation Mode)
                            # db_r at 30.0: The satellite reacts if it loses 30m of altitude (keeps it safe > 650m)
                            # db_v at 0.02: 2 cm/s tolerance. Filters natural noise but prevents free-fall
                            force_cmd = ctrl_trans.compute_control_force(
                                r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                                v_limit=0.1, db_r=150.0, db_v=0.01
                            )
                            
                    case 'loose_orbit':
                        # --- 1. COASTING ATTITUDE ---
                        # Disable active pointing to prevent RW saturation during long passive coasts
                        if camera_side == 'None':
                            q_target = q_est.copy()
                            w_target = np.zeros(3)
                        else:
                            q_target, w_target = gui.get_generalized_nadir_target(
                                r_est, v_est, target_side=camera_side
                            )

                        # --- 2. PURE RADIAL WATCHDOG ---
                        # Calculate absolute distance from the asteroid center
                        dist_center = np.linalg.norm(r_est)
                        
                        if dist_center < 20000.0 or dist_center > 40000.0:
                            # CRITICAL ZONE: Altitude breached.
                            # Set target purely along the current radial vector at the nominal 825m altitude.
                            # This prevents the GNC from altering the orbital plane (e.g., polar remains polar).
                            r_target = (r_est / dist_center) * 825.0
                            
                            # Copy current velocity to velocity target.
                            # This tricks the controller into thinking tangential speed is perfectly fine,
                            # forcing it to output ONLY radial corrective thrust.
                            v_target = v_est.copy() 
                            
                            force_cmd = ctrl_trans.compute_control_force(
                                r_est, v_est, r_target, v_target, feedforward_accel=np.zeros(3), 
                                v_limit=0.1, db_r=10.0, db_v=10.0  # Massive db_v to ignore tangential wobble
                            )
                        else:
                            # SAFE ZONE (425m to 1225m)
                            # Spacecraft is in pure free-fall. Engine valves are forced closed.
                            force_cmd = np.zeros(3)
                    
                    case 'transfer':
                        # Configuration constants for the transfer maneuver
                        TRANSFER_TOLERANCE_M = 20.0
                        
                        dcm_ast_to_aci = env.get_asteroid_dcm(current_et)
                        omega_ast_aci = env.get_asteroid_omega(current_et)
                        
                        r_target_body = np.array([args.hx, args.hy, args.hz])
                        r_target, v_target = gui.get_hovering_target(r_target_body, dcm_ast_to_aci, omega_ast_aci)
                        
                        # Attitude Maintenance (Camera Pointing)
                        q_target, w_target = gui.get_generalized_nadir_target(
                            r_est, v_est, target_side=camera_side
                        )
                        
                        dist_to_target = np.linalg.norm(r_target - r_est)
                        
                        if dist_to_target > TRANSFER_TOLERANCE_M:
                            # --- PHASES 1 & 2: INJECTION AND COAST ---
                            time_to_go = max(t_final - t, 1.0)
                            v_req_avg = (r_target - r_est) / time_to_go
                            
                            # THE FIX: We use a massive velocity deadband (db_v).
                            # The engine will fire hard ONCE to reach the general v_req_avg.
                            # Once reached, the engine shuts off. As gravity slowly pulls on the craft,
                            # the velocity will deviate. But because db_v is so large (e.g., 0.1 m/s),
                            # the controller will IGNORE this drift and let the spacecraft coast passively.
                            force_cmd = ctrl_trans.compute_control_force(
                                r_est, v_est, r_target, v_req_avg, feedforward_accel=np.zeros(3), 
                                v_limit=args.v_app, db_r=10000.0, db_v=0.1 # <-- MASSIVE VELOCITY DEADBAND
                            )
                        else:
                            # --- PHASE 2: TERMINAL APPROACH & ENGINE CUT-OFF ---
                            if dist_to_target > 15.0:
                                # Final alignment and deceleration at 50 meters
                                a_target = np.cross(omega_ast_aci, np.cross(omega_ast_aci, r_target))
                                g_actual = env.get_gravity_aci(r_est, t)
                                a_ff = a_target - g_actual
                                
                                force_cmd = ctrl_trans.compute_control_force(
                                    r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                                    v_limit=0.05, db_r=2.0, db_v=0.02 
                                )
                            else:
                                # BALLISTIC TOUCHDOWN (< 15m)
                                # Rigid protocol: Thrust forced to zero. No correction attempts.
                                # The satellite coasts purely on inertia towards the surface.
                                force_cmd = np.zeros(3)
                    
                    case 'body_hovering':
                        # 1. Calcolo del bersaglio rotante
                        dcm_ast_to_aci = env.get_asteroid_dcm(current_et)
                        omega_ast_aci = env.get_asteroid_omega(current_et)
                        
                        r_target_body = np.array([args.hx, args.hy, args.hz])
                        r_target, v_target = gui.get_hovering_target(r_target_body, dcm_ast_to_aci, omega_ast_aci)
                        
                        # 2. Assetto (Il 'None' viene gestito a monte in automatico)
                        q_target, w_target = gui.get_generalized_nadir_target(
                            r_est, v_est, target_side=camera_side
                        )
                        
                        # --- LA CURA PER IL VACCO: DEADBAND DINAMICA ---
                        dist_to_target = np.linalg.norm(r_target - r_est)
                        
                        if dist_to_target > 20.0:
                            # FASE TRASFERIMENTO: Tolleranza enorme sulla velocità.
                            # Evita le frenate microscopiche e i conseguenti capovolgimenti.
                            current_db_r = 5.0
                            current_db_v = 0.05 # 5 cm/s di "gioco" prima di frenare
                        else:
                            # FASE CAPTURE: Siamo vicini, il drone diventa preciso.
                            current_db_r = 0.5
                            current_db_v = 0.005 # 0.5 cm/s di precisione per il parcheggio
                            
                        # 3. Dinamica di Volo
                        a_target = np.cross(omega_ast_aci, np.cross(omega_ast_aci, r_target))
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                            v_limit=args.v_app, db_r=current_db_r, db_v=current_db_v
                        )
                        
                    case 'inertial_hovering':
                        
                        # Target is fixed in absolute Inertial space (ACI)
                        r_target = np.array([args.hx, args.hy, args.hz])
                        v_target = np.zeros(3) # Velocity is strictly zero
                        
                        # Generate a dummy velocity to define the LVLH frame roll orientation 
                        # (prevents cross-product divide-by-zero in nadir guidance when v=0)
                        v_dummy = np.cross(np.array([0.0, 0.0, 1.0]), r_target)
                        if np.linalg.norm(v_dummy) < 1e-6:
                            v_dummy = np.array([1.0, 0.0, 0.0])
                            
                        # PRENDIAMO SOLO IL QUATERNIONE (q_target). 
                        # SCARTIAMO IL w_target CALCOLATO (usando _)
                        q_target, _ = gui.get_generalized_nadir_target(r_target, v_dummy, target_side=camera_side)
                        
                        # FORZIAMO LA VELOCITÀ ANGOLARE A ZERO ASSOLUTO
                        w_target = np.zeros(3)
                        
                        # Feedforward acceleration: thrust exactly opposite to local gravity
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = -g_actual
                        
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                            v_limit=args.v_app, db_r=1.0, db_v=0.005
                        )
                        
                    case 'topographic_hovering':
                        dcm_ast_to_aci = env.get_asteroid_dcm(current_et)
                        omega_ast_aci = env.get_asteroid_omega(current_et)
                        
                        r_target, v_target = gui.get_hovering_target(r_hover_target, dcm_ast_to_aci, omega_ast_aci)
                        a_target = np.cross(omega_ast_aci, np.cross(omega_ast_aci, r_target))
                        
                        # --- TOPOGRAPHIC NORMAL CALCULATION (THROTTLED AT 1 HZ) ---
                        if (t - last_normal_update_t) >= 1.0:
                            # 1. Transform the target hovering position into the Asteroid Body Frame (ABF)
                            r_target_body = np.dot(dcm_ast_to_aci.T, r_target)
                            
                            # 2. Raycast to find the closest face on the 3D mesh
                            _, _, triangle_id = asteroid_mesh.nearest.on_surface([r_target_body])
                            
                            # 3. Extract the outward-facing normal of that specific triangle
                            surface_normal_body = asteroid_mesh.face_normals[triangle_id[0]]
                            
                            # 4. Rotate the normal back to the Inertial Frame (ACI) and invert it
                            # (The camera must look INWARD towards the surface, opposite to the outward normal)
                            cached_target_vec_aci = np.dot(dcm_ast_to_aci, -surface_normal_body)
                            last_normal_update_t = t
                            
                        # 5. Lock the roll axis with a dummy velocity
                        v_dummy = np.cross(np.array([0.0, 0.0, 1.0]), cached_target_vec_aci)
                        if np.linalg.norm(v_dummy) < 1e-6:
                            v_dummy = np.array([1.0, 0.0, 0.0])
                            
                        # 6. Pass the inverted vector as a fake position to trick the Nadir function
                        # into aligning the chosen camera side exactly with the local ground slope
                        q_target, _ = gui.get_generalized_nadir_target(-cached_target_vec_aci, v_dummy, target_side=camera_side)
                        
                        # Match the asteroid's rotation rate to stay firmly locked on the topography
                        w_target = omega_ast_aci 
                        
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                            v_limit=args.v_app, db_r=5.0, db_v=0.005
                        )
                            
                    case 'landing':
                        dcm_ast_to_aci = env.get_asteroid_dcm(current_et)
                        omega_ast_aci = env.get_asteroid_omega(current_et)
                        
                        r_est_body = np.dot(dcm_ast_to_aci.T, r_est)
                        r_landing_body = np.array([args.hx, args.hy, args.hz])
                        
                        horizontal_error = np.linalg.norm(r_est_body[0:2] - r_landing_body[0:2])
                        safe_altitude = max(r_est_body[2], 350.0) 
                        
                        if horizontal_error > 15.0:
                            current_target_body = np.array([args.hx, args.hy, safe_altitude])
                            active_v_limit = args.v_app  
                            active_db_r = 5.0  # Relaxed tolerance during flyover
                            active_db_v = 0.02
                        else:
                            current_target_body = r_landing_body
                            active_v_limit = 0.05 
                            active_db_r = 0.2  # Tight tolerance for landing precision
                            active_db_v = 0.005
                            
                        r_target, v_target = gui.get_hovering_target(current_target_body, dcm_ast_to_aci, omega_ast_aci)
                        a_target = np.cross(omega_ast_aci, np.cross(omega_ast_aci, r_target))
                        
                        q_target, w_target = gui.get_generalized_nadir_target(r_target, v_target, target_side=camera_side)
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                            v_limit=active_v_limit, db_r=active_db_r, db_v=active_db_v
                        )
                        
                    case 'ascent':
                        dcm_ast_to_aci = env.get_asteroid_dcm(current_et)
                        omega_ast_aci = env.get_asteroid_omega(current_et)
                        
                        r_est_body = np.dot(dcm_ast_to_aci.T, r_est)
                        r_target_body = np.array([args.hx, args.hy, args.hz])
                        vertical_distance_to_go = args.hz - r_est_body[2]
                        
                        if vertical_distance_to_go > 15.0:
                            current_target_body = np.array([r_est_body[0], r_est_body[1], args.hz])
                            active_v_limit = 0.05 
                            active_db_r = 0.2  # Tight vertical rail tracking
                            active_db_v = 0.005
                        else:
                            current_target_body = r_target_body
                            active_v_limit = args.v_app
                            active_db_r = 5.0  # Relaxed flyover transfer
                            active_db_v = 0.02
                            
                        r_target, v_target = gui.get_hovering_target(current_target_body, dcm_ast_to_aci, omega_ast_aci)
                        a_target = np.cross(omega_ast_aci, np.cross(omega_ast_aci, r_target))
                        
                        q_target, w_target = gui.get_generalized_nadir_target(r_target, v_target, target_side=camera_side)
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                            v_limit=active_v_limit, db_r=active_db_r, db_v=active_db_v
                        )
                        
                    case 'controlled_descent':
                        # --- MULTI-PHASE DESCENT STATE MACHINE ---
                        dcm_ast_to_aci = env.get_asteroid_dcm(current_et)
                        omega_ast_aci = env.get_asteroid_omega(current_et)
                        
                        r_est_body = np.dot(dcm_ast_to_aci.T, r_est)
                        true_altitude = r_est_body[2] - args.hz
                        
                        landing_x, landing_y = args.hx, args.hy
                        
                        if true_altitude > 125.0:
                            # PHASE 1: Fast descent to 125m ABOVE ground
                            current_target_body = np.array([landing_x, landing_y, args.hz + 125.0])
                            active_v_limit = 0.4  
                            active_db_r = 5.0
                            active_db_v = 0.05
                            
                        elif true_altitude > 60.0:
                            # PHASE 2: Approach to 60m ABOVE ground
                            current_target_body = np.array([landing_x, landing_y, args.hz + 60.0])
                            active_v_limit = 0.4  
                            active_db_r = 2.0
                            active_db_v = 0.02
                            
                        else:
                            # PHASE 3: TAG Terminal Approach (Descent Corridor Logic)
                            # The target is slightly BELOW the surface to force a continuous downward vector,
                            # preventing the controller from "braking" upwards and causing bouncing.
                            current_target_body = np.array([landing_x, landing_y, args.hz - 5.0]) 
                            active_v_limit = 0.1  
                            
                            # Widen the spatial deadband (radius of the descent tube) to 1.5 meters.
                            # As long as the spacecraft is within this 1.5m cylinder above the target, 
                            # it won't fire X/Y thrusters unnecessarily.
                            active_db_r = 1.5 
                            
                            # Widen velocity deadband to prevent micro-chattering along the way down
                            active_db_v = 0.015 
                            
                        # Calculate inertial hovering target
                        r_target, v_target = gui.get_hovering_target(current_target_body, dcm_ast_to_aci, omega_ast_aci)
                        
                        # --- STABLE TAG ATTITUDE LOCK ---
                        if true_altitude <= 60.0:
                            # In Phase 3, we force a stable dummy velocity vector derived from the asteroid's rotation pole.
                            # This locks the roll axis firmly relative to the asteroid surface, preventing the attitude controller
                            # from chasing microscopic numerical noise in the relative velocity vector.
                            pole_vector = np.dot(dcm_ast_to_aci, np.array([0.0, 0.0, 1.0]))
                            v_dummy_stable = np.cross(pole_vector, r_target)
                            if np.linalg.norm(v_dummy_stable) < 1e-6:
                                v_dummy_stable = np.array([1.0, 0.0, 0.0])
                            q_target, w_target = gui.get_generalized_nadir_target(r_target, v_dummy_stable, target_side=camera_side)
                            
                            # Crucial for TAG: Override w_target to perfectly match asteroid rotation, eliminating drift
                            w_target = omega_ast_aci
                        else:
                            # Standard nadir pointing for higher altitudes
                            q_target, w_target = gui.get_generalized_nadir_target(r_target, v_target, target_side=camera_side)
                        
                        # Feedforward acceleration
                        a_target = np.cross(omega_ast_aci, np.cross(omega_ast_aci, r_target))
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        # Compute force
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                            v_limit=active_v_limit, db_r=active_db_r, db_v=active_db_v
                        )
                        
                        # --- ONE-WAY THRUST OVERRIDE FOR TAG ---
                        if true_altitude <= 60.0:
                            # In the terminal TAG phase, we forbid the thrusters from pushing the spacecraft UPWARDS 
                            # (away from the asteroid). It can only brake against gravity or push laterally to stay in the tube.
                            # This completely eliminates the bouncing effect.
                            q_current_conj = np.array([spacecraft.state[6], -spacecraft.state[7], -spacecraft.state[8], -spacecraft.state[9]])
                            force_cmd_body = inertial_to_body(force_cmd, q_current_conj)
                            
                            # If the command is trying to pull us up (assuming +Z points to the asteroid), zero it out
                            if force_cmd_body[2] < 0: 
                                force_cmd_body[2] = 0.0
                                
                            force_cmd = inertial_to_body(force_cmd_body, spacecraft.state[6:10])
                            
                    case 'touch_and_go':
                        # --- THE ULTIMATE TAG STATE MACHINE (OSIRIS-REx STYLE) ---
                        dcm_ast_to_aci = env.get_asteroid_dcm(current_et)
                        omega_ast_aci = env.get_asteroid_omega(current_et)
                        
                        r_est_body = np.dot(dcm_ast_to_aci.T, r_est)
                        true_altitude = r_est_body[2] - args.hz
                        landing_x, landing_y = args.hx, args.hy
                        
                        tag_duration_s = 120.0 # 2 Minuti di permanenza al suolo
                        
                        # --- 1. STATE LOGIC ---
                        if tag_start_time < 0.0:
                            # --- WE ARE DESCENDING ---
                            if true_altitude > 125.0:
                                # Phase 1: Fast Approach
                                current_target_body = np.array([landing_x, landing_y, args.hz + 125.0])
                                active_v_limit, active_db_r, active_db_v = 0.4, 5.0, 0.05
                            elif true_altitude > 0.5:
                                # Phase 2: Terminal Tube (Target is underground to force continuous push)
                                current_target_body = np.array([landing_x, landing_y, args.hz - 2.0])
                                active_v_limit, active_db_r, active_db_v = 0.1, 1.5, 0.015
                            else:
                                # TOUCHDOWN TRIGGERED! (Altitude < 0.5m)
                                tag_start_time = t
                                print(f"\n[TAG EVENT] Touchdown confirmed at t={t:.1f}s! Initiating surface sampling for {tag_duration_s}s.")
                                current_target_body = np.array([landing_x, landing_y, args.hz - 0.5])
                                active_v_limit, active_db_r, active_db_v = 0.05, 0.5, 0.01
                        else:
                            # --- WE HAVE TOUCHED DOWN. CHECK TIMER ---
                            time_on_surface = t - tag_start_time
                            
                            if time_on_surface < tag_duration_s:
                                # Phase 3: Surface Hold (Keep pressing the sampling head against the rock)
                                current_target_body = np.array([landing_x, landing_y, args.hz - 0.5])
                                active_v_limit, active_db_r, active_db_v = 0.05, 0.5, 0.01
                            else:
                                # Phase 4: ASCENT!
                                if not ascent_printed:
                                    print(f"\n[ASCENT] Sampling complete at t={t:.1f}s. Main engines firing for polar return.")
                                    ascent_printed = True
                                    
                                if true_altitude < 6950.0:
                                    # Climb out at 0.5 m/s
                                    current_target_body = np.array([landing_x, landing_y, args.hz + 7000.0])
                                    active_v_limit, active_db_r, active_db_v = 0.5, 5.0, 0.05
                                else:
                                    # Safe orbit reached. Park the spacecraft.
                                    current_target_body = np.array([landing_x, landing_y, args.hz + 7000.0])
                                    active_v_limit, active_db_r, active_db_v = 0.1, 50.0, 0.02
                                    
                        # --- 2. KINEMATICS & ATTITUDE ---
                        r_target, v_target = gui.get_hovering_target(current_target_body, dcm_ast_to_aci, omega_ast_aci)
                        
                        # Lock rotation to the asteroid's pole to prevent spinning during the entire vertical maneuver
                        pole_vector = np.dot(dcm_ast_to_aci, np.array([0.0, 0.0, 1.0]))
                        v_dummy_stable = np.cross(pole_vector, r_target)
                        if np.linalg.norm(v_dummy_stable) < 1e-6:
                            v_dummy_stable = np.array([1.0, 0.0, 0.0])
                            
                        q_target, _ = gui.get_generalized_nadir_target(r_target, v_dummy_stable, target_side=camera_side)
                        w_target = omega_ast_aci # Always match rock rotation
                        
                        a_target = np.cross(omega_ast_aci, np.cross(omega_ast_aci, r_target))
                        g_actual = env.get_gravity_aci(r_est, t)
                        a_ff = a_target - g_actual
                        
                        force_cmd = ctrl_trans.compute_control_force(
                            r_est, v_est, r_target, v_target, feedforward_accel=a_ff, 
                            v_limit=active_v_limit, db_r=active_db_r, db_v=active_db_v
                        )
                        
                        # --- 3. THE "NO-BOUNCE" SAFETY VALVE ---
                        # Only forbid upward thrust during the terminal descent. 
                        # Obviously disabled during ascent!
                        if tag_start_time < 0.0 and true_altitude <= 60.0:
                            q_current_conj = np.array([spacecraft.state[6], -spacecraft.state[7], -spacecraft.state[8], -spacecraft.state[9]])
                            force_cmd_body = inertial_to_body(force_cmd, q_current_conj)
                            if force_cmd_body[2] < 0: 
                                force_cmd_body[2] = 0.0
                            force_cmd = inertial_to_body(force_cmd_body, spacecraft.state[6:10])    
                        
                    case _:
                        q_target = np.array([0.0, 0.0, 0.0, 1.0])
                        w_target = np.zeros(3)
                        force_cmd = np.zeros(3)
                        
                # ====================================================================
                # --- EARLY STOPPING / TOUCHDOWN LOGIC ---
                # ====================================================================
                if args.profile in ['transfer']:
                    # Calculate current errors relative to the target
                    dist_to_target = np.linalg.norm(r_target - r_est)
                    vel_error = np.linalg.norm(v_target - v_est)
            
                    # RIGID PROTOCOL: 5 meters is considered operational contact. Cut the simulation.
                    if dist_to_target < 5.0:
                        print(f"\n[MISSION CONTROL] Touchdown zone reached at t={t:.1f}s.")
                        print(f"Final distance: {dist_to_target:.2f} m. Impact velocity error: {vel_error:.3f} m/s.")
                        print("Terminating simulation. Data secured.")
                        break
                # ====================================================================

                # ====================================================================
                # --- GLOBAL MODE MANAGER: SCIENCE vs MANEUVER OVERRIDE ---
                # ====================================================================
                if args.sc == 'CubeSat':
                    # If bidirectional thrust is enabled via flag, we skip the slew maneuver logic entirely
                    if not args.enable_bidirectional:
                        # 1. Project the requested inertial force into the CURRENT body frame
                        q_current_conj = np.array([q_est[0], -q_est[1], -q_est[2], -q_est[3]])
                        force_cmd_body_current = inertial_to_body(force_cmd, q_current_conj)
                        
                        # 2. Check the hardware limitation: The VACCO cannot pull (-Z direction).
                        if force_cmd_body_current[2] < -mib_N:
                            # MANEUVER MODE: Flip the spacecraft to align the +Z nozzle with the force vector.
                            v_dummy = np.cross(np.array([0.0, 0.0, 1.0]), force_cmd)
                            if np.linalg.norm(v_dummy) < 1e-6:
                                v_dummy = np.array([1.0, 0.0, 0.0])
                                
                            # Override attitude to align +Z
                            q_target, w_target = gui.get_generalized_nadir_target(-force_cmd, v_dummy, target_side='+Z')
                            
                            # --- SAFETY INTERLOCK ---
                            # Don't fire while rotating
                            q0, q_vec = q_est[0], q_est[1:4]
                            v_z_body = np.array([0, 0, 1])
                            t_vec = 2.0 * np.cross(q_vec, v_z_body)
                            z_aci = v_z_body + q0 * t_vec + np.cross(q_vec, t_vec)
                            
                            f_mag_cmd = np.linalg.norm(force_cmd)
                            cos_theta = np.clip(np.dot(z_aci, force_cmd / f_mag_cmd), -1.0, 1.0)
                            
                            if np.degrees(np.arccos(cos_theta)) > 5.0:
                                force_cmd = np.zeros(3)
                                
                    # If we are coasting (no camera pointing required), hold inertial attitude
                    if camera_side == 'None':
                        # --- INERTIAL HOLD MODE (COASTING) ---
                        q_target = q_est.copy()
                        w_target = np.zeros(3)
                # ====================================================================
            
                torque_cmd, rw_mom, rcs_flag = ctrl.compute_control_torque(
                    q_est, w_est, q_target, w_target, dt, inertia_matrix=spacecraft.I
                )
                
                # --- Actuator Dynamics: Architecture-Specific Sizing ---
                q_current_conj = np.array([q_current[0], -q_current[1], -q_current[2], -q_current[3]])
                force_cmd_body = inertial_to_body(force_cmd, q_current_conj)
                f_mag = np.linalg.norm(force_cmd_body)
                
                # ====================================================================
                # --- NEW: RCS DUAL-STAGE LOGIC (ORBITER ONLY) ---
                # ====================================================================
                if args.sc == 'Orbiter':
                    fine_thrust_limit = rcs_config_dict['fine_thrust']
                    coarse_thrust_limit = rcs_config_dict['coarse_thrust']
                    fine_mib = rcs_config_dict['fine_mib']
                    coarse_mib = rcs_config_dict['coarse_mib']
                    
                    # 1. Select the Stage based on demanded magnitude
                    if f_mag > fine_thrust_limit:
                        active_thrust_limit = coarse_thrust_limit
                        active_mib = coarse_mib
                    else:
                        active_thrust_limit = fine_thrust_limit
                        active_mib = fine_mib
                        
                    # 2. Clip the force to the physical maximum of the active stage
                    if f_mag > active_thrust_limit:
                        force_cmd_body = (force_cmd_body / f_mag) * active_thrust_limit
                        f_mag = active_thrust_limit
                        
                    # 3. Apply Minimum Impulse Bit (MIB) cutoff (CORRECTED DIMENSIONS)
                    # f_mag is Force (N). active_mib is Impulse (Ns).
                    # We must compare Impulse to Impulse.
                    if f_mag > 0:
                        requested_impulse = f_mag * dt
                        if requested_impulse < active_mib:
                            force_cmd_body = np.zeros(3)
                            f_mag = 0.0

                # ====================================================================
                # --- UNIDIRECTIONAL THRUST LOGIC (CUBESAT ONLY) ---
                # ====================================================================
                elif args.sc == 'CubeSat':
                    if not args.enable_bidirectional:
                        # Main engine can only push positively along Z.
                        if force_cmd_body[2] < 0:
                            force_cmd_body[2] = 0.0
                            
                    f_mag = np.linalg.norm(force_cmd_body)
                    
                    if f_mag > max_thrust_limit:
                        force_cmd_body = (force_cmd_body / f_mag) * max_thrust_limit
                        f_mag = max_thrust_limit
                        
                    # 3. Apply Minimum Impulse Bit (MIB) cutoff (CORRECTED DIMENSIONS)
                    if f_mag > 0:
                        requested_impulse = f_mag * dt
                        if requested_impulse < mib_N:
                            force_cmd_body = np.zeros(3)
                            f_mag = 0.0
                # ====================================================================

                # 4. Convert physically realizable force back to Inertial (ACI)
                force_cmd = inertial_to_body(force_cmd_body, q_current)
                
                if f_mag > 0:
                    if spacecraft.mass <= dry_mass:
                        # Propellant depleted
                        f_mag = 0.0
                        force_cmd = np.zeros(3)
                        torque_cmd = np.zeros(3) 
                        rcs_flag = 0
                    else:
                        # 1. Propellant Consumption (Common)
                        dv_step = (f_mag / spacecraft.mass) * dt
                        total_dv += dv_step
                        dm = (f_mag * dt) / (thruster_isp * g0)
                        consumed_prop += dm
                        spacecraft.mass -= dm
                        
                        # 2. Parasitic Torques (Architecture dependent)
                        if args.sc == 'CubeSat':
                            # CubeSat VACCO: Z goes to Main Engine, X and Y go to RCS
                            f_main_engine_body = np.array([0.0, 0.0, force_cmd_body[2]])
                            f_rcs_transl_body = np.array([force_cmd_body[0], force_cmd_body[1], 0.0])
                            
                            if np.abs(force_cmd_body[2]) > 0:
                                torque_cmd += np.cross(spacecraft.main_engine_offset, f_main_engine_body)
                            if np.linalg.norm(f_rcs_transl_body) > 0:
                                torque_cmd += np.cross(spacecraft.rcs_imbalance, f_rcs_transl_body)
                                
                        elif args.sc == 'Orbiter':
                            # Orbiter Distributed Pods: Thrusters fire in full 3D
                            torque_cmd += np.cross(spacecraft.main_engine_offset, force_cmd_body)

                # --- 3. RCS Desaturation Kicks (Common to both) ---
                if rcs_flag == 1:
                    try:
                        h_dump = np.array(telemetry[-1][24:27]) # Extract hx_rw, hy_rw, hz_rw
                    except IndexError:
                        h_dump = np.zeros(3) # Failsafe for the first step
                        
                    if spacecraft.rcs_arm > 0:
                        # Calculate required force
                        f_req = np.abs(h_dump / dt) / spacecraft.rcs_arm
                        
                        # Clip the force to the physical limit of the RCS
                        f_actual = np.clip(f_req, 0.0, max_thrust_limit)
                        
                        parasitic_force_body = f_actual * spacecraft.rcs_imbalance
                        parasitic_force_aci = inertial_to_body(parasitic_force_body, q_current) 
                        force_cmd += parasitic_force_aci

            spacecraft.apply_torque(torque_cmd)
            spacecraft.apply_force(force_cmd)

            # ====================================================================
            # --- DYNAMIC GAIN SCHEDULING (LOW FREQUENCY UPDATE) ---
            # ====================================================================
            # Update physical parameters and re-tune GNC every 1000 steps, 
            # ONLY if mass has changed significantly (e.g., > 100 grams)
            if step_counter % 1000 == 0 and step_counter > 0:
                
                mass_diff = last_tuned_mass - spacecraft.mass
                
                if mass_diff >= 0.1: # Soglia di 0.1 kg
                    # 1. Update Translational Controller Mass
                    ctrl_trans.mass = spacecraft.mass
                    ctrl_trans.tune_gains(wn=0.02, zeta=1.0)
                    
                    # 2. Approximate dynamic Inertia Tensor
                    mass_ratio = spacecraft.mass / initial_wet_mass
                    spacecraft.I = np.array(initial_state_inertia_tensor) * mass_ratio
                    spacecraft.inv_I = np.linalg.inv(spacecraft.I)
                    
                    # 3. Re-tune Attitude Controller
                    ctrl.tune_gains_from_inertia(spacecraft.I, wn=att_wn, zeta=1.0)
                    
                    # Aggiorna la memoria per il prossimo ciclo
                    last_tuned_mass = spacecraft.mass
            # ====================================================================

            # 5e. Log current state (DECIMATED LOGGING)
            if step_counter % args.log_step == 0:
                log_entry = [t] + spacecraft.state.tolist() + torque_cmd.tolist() + force_cmd.tolist() + \
                            [f_mag, total_dv, consumed_prop, spacecraft.mass] + rw_mom.tolist() + \
                            [int(rcs_flag), eclipse_factor, r_sun_aci[0], r_sun_aci[1], r_sun_aci[2]]
                telemetry.append(log_entry)

            # 5f. Numerical Integration (RK4)
            spacecraft.state = step_integrator(spacecraft, dt, method=args.integrator)
        
            # 5g. Normalize quaternion
            spacecraft.normalize_quaternion()

            t += dt
            step_counter += 1
            pbar.update(1)

    # 6. Post-Processing and Data Export
    # Extended column headers for the high-frequency CSV
    columns = ["time", "rx", "ry", "rz", "vx", "vy", "vz", "q0", "q1", "q2", "q3",
               "wx", "wy", "wz", "Tx_cmd", "Ty_cmd", "Tz_cmd", "Fx_cmd", "Fy_cmd", "Fz_cmd",
               "F_mag", "Total_DV", "Consumed_Prop", "Total_Mass", "hx_rw", "hy_rw", "hz_rw", 
               "rcs_flag", "eclipse_factor", "sun_x", "sun_y", "sun_z"]
               
    df = pd.DataFrame(telemetry, columns=columns)
    
    # 1. Salva la copia isolata e protetta nella nuova cartella (--outdir)
    csv_path_isolated = os.path.join(output_folder, "sim_data.csv")
    df.to_csv(csv_path_isolated, index=False)
    
    # 2. Salva la copia "Latest Run" nel percorso di default (results/sim_data.csv)
    df.to_csv(args.output, index=False)
    
    print(f"Telemetry saved successfully to:\n -> {csv_path_isolated}\n -> {args.output}")

    # --- ULTIMATE MISSION SUMMARY EXPORT (All Hardware Sizing, No Extrapolation) ---
    summary_file = "results/mission_summary.xlsx"
    
    # Configuration for sizing 
    safety_margin = 1.5 
    
    # 1. Ground Truth Simulation Data
    sim_days = t / 86400.0
    final_r = np.linalg.norm(spacecraft.state[0:3])
    final_v = np.linalg.norm(spacecraft.state[3:6])
    total_rcs_dumps = df['rcs_flag'].sum() 
    
    # --- Total Eclipse Time Calculation ---
    total_eclipse_time_min = 0.0
    if len(df) > 1:
        # Sum all integration steps where the spacecraft is in total shadow (factor = 0.0)
        dt_sim = df['time'].iloc[1] - df['time'].iloc[0]
        eclipse_steps = np.sum(df['eclipse_factor'] == 0.0)
        total_eclipse_time_min = (eclipse_steps * dt_sim) / 60.0
    
    # --- Actuator Electrical Power Model ---
    rw_power = rw_idle_power_W + (df['Tx_cmd'].abs() + df['Ty_cmd'].abs() + df['Tz_cmd'].abs()) * torque_to_power_k
    main_power = (df['F_mag'] > 1e-5).astype(float) * main_valve_power_W
    rcs_power = df['rcs_flag'].astype(float) * rcs_valve_power_W
    
    total_power_array = rw_power + main_power + rcs_power
    avg_actuator_power_W = total_power_array.mean() if not total_power_array.empty else 0.0
    
    # 2. Hardware Peak Authority (Applying safety margin)
    f_max = df['F_mag'].max()
    t_max = df[['Tx_cmd', 'Ty_cmd', 'Tz_cmd']].abs().max().max()
    h_max = np.max(np.linalg.norm(df[['hx_rw', 'hy_rw', 'hz_rw']].values, axis=1))
    
    # We calculate how long (in %) the thruster remained saturated at the physical limit.
    # We use a 98% tolerance to capture the numerical limits.
    saturation_mask = df['F_mag'] >= (max_thrust_limit * 0.98)
    valve_saturation_pct = (np.sum(saturation_mask) / len(df)) * 100.0
    
    # 3. Steady-State Analysis (Discarding first 10% transient for accurate engine mapping)
    steady_state_idx = int(len(df) * 0.1)
    df_steady = df.iloc[steady_state_idx:] if len(df) > 10 else df
    
    # Filtering for actual hovering phases (ignoring idle zeroes and saturation peaks)
    hover_mask = (df_steady['F_mag'] > 1e-5) & (df_steady['F_mag'] < (f_max * 0.95))
    f_hover = df_steady.loc[hover_mask, 'F_mag']
    f_hover_mean = f_hover.mean() if not f_hover.empty else 0.0
    f_hover_min = f_hover.min() if not f_hover.empty else 0.0
    
    # --- Valve Cycles Count ---
    # Detect transitions from "off" (<1e-5) to "on" (>1e-5)
    is_firing = df['F_mag'] > 1e-5
    valve_cycles = (is_firing != is_firing.shift(1)) & is_firing
    total_valve_cycles = int(valve_cycles.sum())
    
    # --- Maximum and Mean Pointing Error Calculation ---
    max_pointing_err_deg = 0.0
    mean_pointing_err_deg = 0.0
    pointing_errors = []
    
    # Esegui il calcolo dell'errore SOLO se la telecamera è attiva
    if args.cameraside != 'None' and len(df_steady) > 0:
        # Map the camera face string to a unit vector in the BODY frame
        cam_vecs = {'+X': [1,0,0], '-X': [-1,0,0], '+Y': [0,1,0], '-Y': [0,-1,0], '+Z': [0,0,1], '-Z': [0,0,-1]}
        v_cam_body = np.array(cam_vecs[args.cameraside])
        
        # Vectorized calculation over the steady-state dataframe to find peak angular error
        q_vals = df_steady[['q0', 'q1', 'q2', 'q3']].values
        r_vals = df_steady[['rx', 'ry', 'rz']].values
        
        for q, r in zip(q_vals, r_vals):
            r_norm = np.linalg.norm(r)
            if r_norm < 1e-6: continue
            
            # The ideal Nadir vector in Inertial Frame
            nadir_aci = -r / r_norm
            
            # Rotate camera unit vector from BODY to ACI using quaternion
            q0 = q[0]
            q_vec = q[1:4]
            t_vec = 2.0 * np.cross(q_vec, v_cam_body)
            cam_aci = v_cam_body + q0 * t_vec + np.cross(q_vec, t_vec)
            
            # Compute angle between actual camera vector and ideal nadir vector
            cos_theta = np.clip(np.dot(cam_aci, nadir_aci), -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cos_theta))
            
            pointing_errors.append(angle_deg)
            
            if angle_deg > max_pointing_err_deg:
                max_pointing_err_deg = angle_deg
                
        mean_pointing_err_deg = np.mean(pointing_errors) if pointing_errors else 0.0
    
    # 4. RCS Desaturation Analysis
    rcs_events = df[df['rcs_flag'] == 1].index
    h_dump_max = 0.0
    if len(rcs_events) > 0:
        h_dumps = []
        for idx in rcs_events:
            if idx > 0:
                h_val = np.linalg.norm([df.loc[idx-1, 'hx_rw'], df.loc[idx-1, 'hy_rw'], df.loc[idx-1, 'hz_rw']])
                h_dumps.append(h_val)
        if h_dumps: h_dump_max = max(h_dumps)
            
    # RCS sizing: Force needed to dump max momentum in 2 seconds
    t_dump = 2.0 
    rcs_thrust_req = (h_dump_max / t_dump) / spacecraft.rcs_arm if (h_dump_max > 0 and spacecraft.rcs_arm > 0) else 0.0
    
    # --- Propellant Statistics ---
    fuel_used_pct = (consumed_prop / prop_mass_capacity) * 100.0 if prop_mass_capacity > 0 else 0.0
    
    # --- Calculate Mission End UTC ---
    time_format = "%Y-%m-%dT%H:%M:%S"
    start_dt = datetime.strptime(utc_start, time_format)
    end_dt = start_dt + timedelta(seconds=t)
    sim_end_utc = end_dt.strftime(time_format)
    
    # 5. Compile Results Dictionary 
    mission_data = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Run_Directory": args.outdir,
        "Sim_Start_UTC": utc_start,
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
        
        # Ground Truth Actuals
        "Sim_Total_DV_m_s": round(total_dv, 5),
        "Sim_Propellant_kg": round(consumed_prop, 6),
        "Sim_RCS_Desats": int(total_rcs_dumps),
        "Total_Eclipse_min": round(total_eclipse_time_min, 2),
        
        # Performance Metrics
        "Avg_Actuator_Power_W": round(avg_actuator_power_W, 2),
        "Fuel_Consumed_pct": round(fuel_used_pct, 2),
        "Initial_Prop_Mass_kg": round(prop_mass_capacity, 2),
        "Valve_Saturation_pct": round(valve_saturation_pct, 2),
        "Max_Pointing_Err_deg": round(max_pointing_err_deg, 4),
        "Mean_Pointing_Err_deg": round(mean_pointing_err_deg, 4),
        "Total_Valve_Cycles": total_valve_cycles,
        
        # Peak Authority (With Margin)
        "Max_Thrust_Required_N": f_max * safety_margin,
        "Max_RW_Torque_Nm": t_max * safety_margin,
        "Max_RW_Momentum_Nms": h_max * safety_margin,
        
        # Main Engine Sizing (Hovering/Translation)
        "Mean_Hover_Thrust_mN": f_hover_mean * 1000.0,
        "Min_Hover_Thrust_mN": f_hover_min * 1000.0,
        "Min_Impulse_Bit_mNs": (f_hover_min * dt) * 1000.0,
        
        # RCS Sizing
        "Max_Dump_Momentum_Nms": h_dump_max,
        "Required_RCS_Thrust_mN": rcs_thrust_req * 1000.0
    }
    
    summary_df = pd.DataFrame([mission_data])
    
    # 6. Smart Append (Aligns with existing Excel columns if they exist)
    try:
        if os.path.exists(summary_file):
            existing_df = pd.read_excel(summary_file)
            
            # Combine current execution with history, aligning missing columns automatically
            combined_df = pd.concat([existing_df, summary_df], ignore_index=True)
            
            # Reorder columns to prioritize the comprehensive dictionary structure
            final_cols = list(mission_data.keys()) + [c for c in existing_df.columns if c not in mission_data.keys()]
            combined_df = combined_df[final_cols]
        else:
            combined_df = summary_df
            
        # --- NEW: Salvataggio con Auto-Fit delle colonne ---
        with pd.ExcelWriter(summary_file, engine='openpyxl') as writer:
            combined_df.to_excel(writer, index=False, sheet_name='Mission_Data')
            worksheet = writer.sheets['Mission_Data']
            
            # Itera su tutte le colonne per impostare la larghezza dinamica
            for i, col in enumerate(combined_df.columns):
                # Trova la stringa più lunga tra l'intestazione della colonna e i dati al suo interno
                max_len = max(combined_df[col].astype(str).map(len).max(), len(str(col)))
                
                # Aggiunge 2 caratteri di "respiro" e imposta la larghezza
                col_letter = worksheet.cell(row=1, column=i+1).column_letter
                worksheet.column_dimensions[col_letter].width = max_len + 2

        print(f"\nMission summary saved and formatted correctly to {summary_file}")

    except Exception as e:
        print(f"\nError saving mission summary: {e}")

if __name__ == "__main__":
    main()