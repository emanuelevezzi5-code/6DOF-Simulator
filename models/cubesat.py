# -*- coding: utf-8 -*-
# File: models/cubesat.py

import numpy as np
from models.spacecraft import Spacecraft, _compute_total_srp
from src.data_loader import load_spacecraft_config

class CubeSat(Spacecraft):
    def __init__(self, initial_state, config_file="data/spacecraft_config.xlsx"):
        """
        Initializes the CubeSat by loading its properties from an Excel file.
        """
        mass, inertia_tensor, srp_surfaces = load_spacecraft_config(config_file, "CubeSat")
        super().__init__(mass, inertia_tensor, initial_state)
        
        # Save the loaded SRP geometry
        self.srp_surfaces = srp_surfaces
        
        # Calculate the equivalent Cannonball area using Cauchy's Theorem
        total_surface_area = sum(surf.get('area', 0.0) for surf in self.srp_surfaces)
        self.gmat_area = total_surface_area / 4.0

    def compute_srp_dynamics(self, sun_vector_body, gmat_validation=False, gmat_area=10, Cr_gmat=1.2):
        """
        Calculates the SRP force and torque.
        Includes a 1-DOF Solar Array Drive Mechanism (SADM) that dynamically 
        updates the normal vector of the solar panels to face the sun.
        """
        
        # --- 1-DOF SOLAR PANEL TRACKING LOGIC ---
        sun_norm = np.linalg.norm(sun_vector_body)
        
        if sun_norm > 1e-9:
            s_u = sun_vector_body / sun_norm
            
            # Assume panel hinges rotate around the Body X-axis.
            # Therefore, the panel normal can only exist in the Y-Z plane.
            # Project the sun vector onto the Y-Z plane:
            sun_yz_projection = np.array([0.0, s_u[1], s_u[2]])
            norm_yz = np.linalg.norm(sun_yz_projection)
            
            if norm_yz > 1e-6:
                # Normalize the projection to get the optimal panel normal
                optimal_panel_normal = sun_yz_projection / norm_yz
            else:
                # Edge case: The sun is exactly along the X-axis (panels cannot face it).
                # They maintain a default neutral position (e.g., pointing towards +Z).
                optimal_panel_normal = np.array([0.0, 0.0, 1.0])
                
            # Dynamically update the n_hat vector only for surfaces that are panels
            for surf in self.srp_surfaces:
                # The code looks for the word 'Panel' in the surface name from Excel
                if 'Panel' in surf.get('name', ''):
                    surf['n_hat'] = optimal_panel_normal

        # After orienting the panels, call the general SRP calculation
        return _compute_total_srp(self.srp_surfaces, sun_vector_body, gmat_validation, gmat_area, Cr_gmat)