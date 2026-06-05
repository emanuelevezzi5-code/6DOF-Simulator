# -*- coding: utf-8 -*-
# File: models/orbiter.py

import numpy as np
from models.spacecraft import Spacecraft, _compute_total_srp
from src.data_loader import load_spacecraft_config

class Orbiter(Spacecraft):
    def __init__(self, initial_state, config_file="data/spacecraft_config.xlsx"):
        """
        Initializes the Orbiter by loading its properties from an Excel file.
        """
        mass, inertia_tensor, srp_surfaces = load_spacecraft_config(config_file, "Orbiter")
        super().__init__(mass, inertia_tensor, initial_state)
        
        # Save the loaded SRP geometry for dynamic updating
        self.srp_surfaces = srp_surfaces
        
        # --- FIXED GMAT CANNONBALL AREA ---
        # A 2200kg orbiter typically has a cross-sectional area of ~10-15 m^2 facing the sun 
        # (bus + articulated solar panels). Summing all faces and dividing by 4 is inaccurate 
        # for a spacecraft with massive 1-DOF tracking arrays.
        bus_area_avg = 5.0  # Average cross section of the main bus
        panel_area_total = sum(surf.get('area', 0.0) for surf in self.srp_surfaces if 'panel' in surf.get('Surface_Name', surf.get('name', '')).lower())
        
        # In GMAT validation mode, the cannonball area is the bus + full area of sun-tracking panels
        self.gmat_area = bus_area_avg + panel_area_total

    def compute_srp_dynamics(self, sun_vector_body, gmat_validation=False, Cr_gmat=1.2):
        """
        Calculates the SRP force and torque.
        Dynamically updates the normal vectors of 'Panel' surfaces 
        to track the Sun (1-DOF SADA rotating around the Y-axis).
        """
        if not gmat_validation:
            sun_norm = np.linalg.norm(sun_vector_body)
            
            if sun_norm > 1e-9:
                s_u = sun_vector_body / sun_norm
                
                # Iterate through all configured surfaces
                for surface in self.srp_surfaces:
                    name = surface.get('Surface_Name', surface.get('name', '')).lower()
                    
                    # Check if the surface is a solar panel
                    if 'panel' in name:
                        # 1-DOF Sun tracking around the Y-axis (Pitch axis)
                        # The panels rotate to point their normal as close to the sun as possible,
                        # constrained to rotation around the Y-axis of the spacecraft body.
                        nx = s_u[0]
                        nz = s_u[2]
                        proj_norm = np.sqrt(nx**2 + nz**2)
                        
                        # Avoid singularity if the Sun is exactly along the Y-axis
                        if proj_norm > 1e-9:
                            # Update the normal vector dynamically
                            surface['normal'] = np.array([nx / proj_norm, 0.0, nz / proj_norm])
                        else:
                            # If sun is directly along Y, panels default to facing +Z
                            surface['normal'] = np.array([0.0, 0.0, 1.0])
                            
        # Pass self.gmat_area directly to the mathematical engine (Note: removed gmat_area from kwargs)
        return _compute_total_srp(self.srp_surfaces, sun_vector_body, gmat_validation=gmat_validation, gmat_area=self.gmat_area, Cr_gmat=Cr_gmat)