"""Astrom-Furuta energy-based swing-up controller for the rotary pendulum."""

from __future__ import annotations

import numpy as np


class EnergyController:
    """Energy-pumping swing-up controller matching the URDF Furuta pendulum.

    Angle convention:
        - ``angle = 0.0`` rad: hanging straight down (``cos = +1``, ``E = 0``)
        - ``angle = +-pi`` rad: upright (``cos = -1``, ``E = 2 * m * g * l_com``)
    """

    def __init__(
        self,
        upright_threshold: float = 0.35,
        length: float = 0.2,
        radius: float = 0.003,
        mass: float = 0.0591,
        com_length: float = 0.059915,
        inertia: float = 4.335549e-4,
        gravity: float = 9.806,
        k_energy: float = 25.0,
        k_center: float = 0.5,
        kick_command: float = 35.0,
    ) -> None:
        self.control_input = 0.0
        self.upright_threshold = float(upright_threshold)
        self.length = float(length)
        self.radius = float(radius)
        self.bar_mass = float(mass)
        self.com_length = float(com_length)
        self.inertia = float(inertia)
        self.gravity = float(gravity)
        self.k_energy = float(k_energy)
        self.k_center = float(k_center)
        self.kick_command = float(kick_command)

    def calculate_bar_mass(self, radius: float, height: float, density: float = 7850.0) -> float:
        """Calculate the mass of a solid steel cylinder given radius [m] and height [m]."""
        return float(density * np.pi * radius**2 * height)

    def calculate_polar_inertia(self, mass: float, length: float) -> float:
        """Calculate the moment of inertia of a uniform thin rod about its pivot."""
        return float((1.0 / 3.0) * mass * length**2)

    def total_energy(self, angle: float, angular_velocity: float) -> float:
        """Compute mechanical energy (PE + KE) relative to hanging straight down."""
        potential_energy = self.bar_mass * self.gravity * self.com_length * (1.0 - np.cos(angle))
        kinetic_energy = 0.5 * self.inertia * angular_velocity**2
        return float(potential_energy + kinetic_energy)

    def control(self, angle: float, angular_velocity: float, motor_angle: float = 0.0) -> float:
        """Compute motor speed percentage command in ``[-100, 100]``."""
        reference_energy = self.total_energy(np.pi, 0.0)
        energy_error = self.total_energy(angle, angular_velocity) - reference_energy

        # Small excitation kick when starting virtually motionless at the bottom.
        if abs(angle) < 0.05 and abs(angular_velocity) < 0.05 and abs(motor_angle) < 0.2:
            self.control_input = self.kick_command
            return self.control_input

        direction = np.sign(angular_velocity * np.cos(angle))
        raw = self.k_energy * energy_error * 100.0 * direction - self.k_center * float(np.rad2deg(motor_angle))
        self.control_input = float(np.clip(raw, -100.0, 100.0))
        return self.control_input

    def reset(self) -> None:
        self.control_input = 0.0
