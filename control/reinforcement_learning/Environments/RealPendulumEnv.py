import numpy as np
import serial
import time
from .SerialReader import SerialReader
import gymnasium as gym
from gymnasium import spaces

class RealPendulumEnv(gym.Env):
    """
    Real rotary pendulum with ESP32
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, port, baudrate, render_mode="human", episode_seconds=5.0):
        super(RealPendulumEnv, self).__init__()
        """
        Initialize the environment.
        
        Args:
            port (str): The serial port to connect to.
            baudrate (int): The baudrate to use for the serial connection.
            render_mode (str, optional): The render mode. Defaults to "human".

        Returns:
            None
        """

        self.ser = serial.Serial(
            port=port,
            baudrate=baudrate,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            bytesize=serial.EIGHTBITS,
            timeout=1
        )
        self.reader = SerialReader(self.ser, simulation=False)
        self.reader.start()
        self.render_mode = render_mode
        self.name = "RealPendulum"
        self.nbJoint = 1
        self.num_state = 5
        self.action = 0.0
        self.motorAngle = 0.0
        self.motorAngularVelocity = 0.0
        self._previous_motor_angle = None
        self._previous_motor_time = None
        self.episode_seconds = float(episode_seconds)
        self.episode_start_time = None
        self.terminated = False
        self.truncated = False
        self.episode_reward = 0.0
        self.iterCount = 0
        self.maxIter = 1000
        self.omega_max = 10.0
        self.motor_angle_limit = 150.0
        self.max_motor_speed = 4000.0 * (2 * np.pi) / 3200
        self.range_actions = np.array([-1.0, 1.0])
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_state,), dtype=np.float32)
        self.action_space = spaces.Box(low=self.range_actions[0], high=self.range_actions[1], shape=(1,), dtype=np.float32)
        self.state = np.zeros(self.num_state, dtype=np.float32)
        self.barAngle = 0.0
        self.barAngularVelocity = 0.0
        # variable to store angles of one episode
        self.episode_angles = []
    
    def reset(self, seed=None, options=None):
        """
        Reset the environment to the initial state.

        Args:
            None

        Returns:
            state (np.array): [bar angle, bar angular velocity]
            info (dict): Episode information
        """

        super().reset(seed=seed, options=options)

        # Reset the episode angles
        self.episode_angles = []
        self.episode_reward = 0.0
        self.truncated = False
        self._previous_motor_angle = None
        self._previous_motor_time = None
        self.episode_start_time = time.monotonic()

        # Send command to pendulum to go to home position.
        self.send_serial("0,1")
        # Wait for the pendulum to report it has finished resetting.
        while (1):
            self.state, self.motorAngle, self.terminated = self.get_state()
            if not self.terminated:
                break

        # Reset iteration count
        self.iterCount = 0
        self.info = {"episode": {"r": 0.0, "l": self.iterCount}, "elapsed_time": 0.0}

        return self.state.astype(np.float32), self.info
    
    def step(self, action):
        """
        Take a step in the environment

        Args:
            action (float): Normalized motor speed command [-1, 1]

        Returns:
            state (np.array): [bar angle, bar angular velocity]
            reward (float): Reward for the current state
            terminated (bool): Whether the episode is done or not
            truncated (bool): Whether the episode is truncated or not
            info (dict): Episode information
        """

        # Send action to pendulum over serial
        action_normalized = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        self.send_serial(f"{action_normalized * 100.0},0")
        self.action = action_normalized
        # Read state and episode done flag from serial
        self.state, self.motorAngle, self.terminated = self.get_state()

        # Store the angles of the episode for reward penalty
        self.episode_angles.append(self.state[1])
        
        # Calculate reward
        reward = self.calculate_reward(self.state, action_normalized)
        self.episode_reward += reward
        self.iterCount += 1
        self.reset_policy(self.maxIter)
        elapsed_time = 0.0
        if self.episode_start_time is not None:
            elapsed_time = time.monotonic() - self.episode_start_time
        self.info = {"episode": {"r": self.episode_reward, "l": self.iterCount}, "elapsed_time": elapsed_time}

        return self.state.astype(np.float32), reward, self.terminated, self.truncated, self.info

    def send_serial(self, command):
        """
        Send a command to the pendulum over serial

        Args:
            command (str): [motor speed percentage, reset flag]

        Returns:
            None
        """

        self.ser.write(f"{command}\n".encode())
        # time.sleep(0.1)

    def get_state(self):
        raw_state, motor_angle, episode_done = self.reader.get_state()
        bar_angle = float(raw_state[0]) * np.pi
        bar_angular_velocity = float(raw_state[1]) * self.omega_max
        motor_velocity = self.estimate_motor_velocity(motor_angle)
        self.barAngle = bar_angle
        self.barAngularVelocity = bar_angular_velocity
        self.motorAngularVelocity = motor_velocity

        normalized_state = np.array(
            [
                np.sin(bar_angle),
                np.cos(bar_angle),
                np.clip(bar_angular_velocity / self.omega_max, -1.0, 1.0),
                np.clip(motor_angle / self.motor_angle_limit, -1.0, 1.0),
                np.clip(np.deg2rad(motor_velocity) / self.max_motor_speed, -1.0, 1.0),
            ],
            dtype=np.float32,
        )
        return normalized_state, motor_angle, bool(episode_done)

    def estimate_motor_velocity(self, motor_angle):
        current_time = time.monotonic()
        if self._previous_motor_angle is None or self._previous_motor_time is None:
            self._previous_motor_angle = motor_angle
            self._previous_motor_time = current_time
            return 0.0

        dt = max(current_time - self._previous_motor_time, 1e-6)
        motor_velocity = (motor_angle - self._previous_motor_angle) / dt
        self._previous_motor_angle = motor_angle
        self._previous_motor_time = current_time
        return motor_velocity
    
    def reset_policy(self, reset_count=200):
        """
        Policy to reset the environment

        Args:
            reset_count (int, optional): Number of iterations to wait before resetting the system. Defaults to 200.
        
        Returns:
            None
        """

        if self.episode_start_time is not None and time.monotonic() - self.episode_start_time >= self.episode_seconds:
            self.truncated = True
    
    def calculate_reward(self, state, action_normalized=0.0):
        """
        Calculate the reward for the current state

        Args:
            state (np.array): [sin(theta), cos(theta), theta_dot, motor_angle, motor_velocity]

        Returns:
            reward (float): Reward for the current state
        """

        sin_theta, cos_theta, theta_dot, motor_angle, motor_velocity = state

        upright_reward = 0.5 * (1.0 - cos_theta)
        velocity_penalty = 0.01 * theta_dot**2
        motor_angle_penalty = 0.02 * motor_angle**2
        motor_velocity_penalty = 0.002 * motor_velocity**2
        action_penalty = 0.001 * action_normalized**2

        reward = (
            upright_reward
            - velocity_penalty
            - motor_angle_penalty
            - motor_velocity_penalty
            - action_penalty
        )

        if upright_reward > 0.97 and abs(theta_dot) < 0.2:
            reward += 0.25

        if self.terminated:
            reward -= 2.0

        return float(reward)

    def render(self, camera=False):
        """
        Render the state (optional), e.g. display the video stream
        """
        if camera:
            print("Connect the camera to the pendulum and display the video stream.")

    def close(self):
        """
        Close the serial connection

        Args:
            None

        Returns:
            None
        """

        self.ser.close()
