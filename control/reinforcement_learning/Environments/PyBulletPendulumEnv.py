import pybullet as p
import numpy as np
import os
import time
import pybullet_data
import copy
import gymnasium as gym
from gymnasium import spaces

class PyBulletPendulumEnv(gym.Env):
    """
    PyBullet Rotary Pendulum
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        render_mode="human",
        frame_skip=1,
        real_time_render=True,
        render_fps=240.0,
        episode_seconds=5.0,
    ):
        super(PyBulletPendulumEnv, self).__init__()
        """
        Initialize the PyBullet Rotary Pendulum environment

        Args:
            render (bool, optional): Whether to render the environment. Defaults to True.

        Returns:
            None
        """

        self.render_mode = render_mode
        # Initialize PyBullet
        if render_mode == "human":
            self.physicsClient = p.connect(p.GUI)
        else:
            self.physicsClient = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.physicsClient)
        self.physics_timestep = 1.0 / 240.0
        p.setRealTimeSimulation(0, physicsClientId=self.physicsClient)
        p.setTimeStep(self.physics_timestep, physicsClientId=self.physicsClient)
        p.setGravity(0, 0, -9.806, physicsClientId=self.physicsClient)
        self.gui_enabled = render_mode == "human"
        self.frame_skip = max(1, int(frame_skip))
        self.real_time_render = real_time_render
        self.render_fps = render_fps
        self.episode_seconds = max(self.physics_timestep, float(episode_seconds))
        # move camera to focus on the robot
        p.resetDebugVisualizerCamera(cameraDistance=0.4, cameraYaw=0, cameraPitch=-30, cameraTargetPosition=[0,0,0.1], physicsClientId=self.physicsClient)
        # Load the plane and pendulum URDF
        if self.gui_enabled:
            # Avoid showing spawn/reposition artifacts while loading/resetting.
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=self.physicsClient)
        self.planeId = p.loadURDF("plane.urdf", physicsClientId=self.physicsClient)
        self.load_pendulum_urdf()
        if self.gui_enabled:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=self.physicsClient)

        # Define other environment parameters
        self.name = "PyBulletPendulum"
        self.nbJoint = 1
        self.num_state = 5
        self.action = 0.0
        self.n_actions = 101
        self.range_actions = np.array([-1.0, 1.0])
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_state,), dtype=np.float32)
        self.action_space = spaces.Box(low=self.range_actions[0], high=self.range_actions[1], shape=(1,), dtype=np.float32)
        self.state = np.zeros(self.num_state, dtype=np.float32)
        self.barAngle = 0.0
        self.barAngularVelocity = 0.0
        self.motorAngle = 0.0
        self.motorAngularVelocity = 0.0
        self.terminated = False
        self.truncated = False
        self.info = {}
        self.iterCount = 0
        self.maxIter = int(np.ceil(self.episode_seconds / (self.physics_timestep * self.frame_skip)))
        self.omega_max = 10.0
        self.motor_angle_limit_rad = np.deg2rad(150.0)
        self.episode_reward = 0.0
        
        # variable to store angles of one episode
        self.episode_angles = []

    def load_pendulum_urdf(self):
        """
        Load the pendulum URDF into the environment.

        Args:
            None

        Returns:
            None
        """

        cubeStartPos = [0, 0, 0]
        cubeStartOrientation = p.getQuaternionFromEuler([np.pi / 2, 0, 0])
        curr_dir = os.path.abspath(os.path.dirname(__file__))
        robot_urdf = 'Rotary_Pendulum_URDF.urdf'
        # Construct the path to the URDF file
        urdf_path = os.path.join(curr_dir, '..', '..', '..', 'simulation', 'urdf', robot_urdf)
        self.robotId = p.loadURDF(urdf_path, cubeStartPos, cubeStartOrientation,
                                #   flags=p.URDF_USE_INERTIA_FROM_FILE,
                                  useFixedBase=True,
                                  physicsClientId=self.physicsClient
                                  )

        # Define joint indices as per your URDF structure
        self.motor_joint_idx = [p.getJointInfo(self.robotId, i, physicsClientId=self.physicsClient)[1] for i in range(p.getNumJoints(self.robotId, physicsClientId=self.physicsClient))].index(b'Revolute_3')
        self.bar_joint_idx = [p.getJointInfo(self.robotId, i, physicsClientId=self.physicsClient)[1] for i in range(p.getNumJoints(self.robotId, physicsClientId=self.physicsClient))].index(b'Revolute_5')

        # Define real robot parameters
        self.steps_per_rev = 3200
        self.max_speed_steps_per_sec = 4000.0
        # Calculate radians per step
        self.radians_per_step = (2 * np.pi) / self.steps_per_rev
        # Calculate max speed in radians per second [rad/s]
        self.max_motor_speed = self.max_speed_steps_per_sec * self.radians_per_step
        # Admissible motor angle range [deg]
        self.motor_angle_range = [-150, 150]
        self.out_of_range = False

        # Compensation angles for the URDF
        self.motor_compensation_angle = 0.400
        self.bar_compensation_angle = -0.264

    def reset(self, seed=None, options=None):
        """
        Reset the environment to a random state

        Args:
            None

        Returns:
            state (np.array): [bar_angle, bar_angular_velocity]
        """

        super().reset(seed=seed, options=options)
        # Reset the episode angles
        self.episode_angles = []
        self.episode_reward = 0.0
        self.terminated = False
        self.truncated = False
        # Send command to pendulum to reset to random position
        self.send_fake_serial([0, 1])

        # get the state from the pendulum
        self.state, self.motorAngle, self.terminated = self.get_state()

        # Reset iteration count
        self.iterCount = 0
        self.info = {"episode": {"r": 0.0, "l": self.iterCount}, "sim_time": 0.0}
    
        return self.state.astype(np.float32), self.info
    
    def step(self, action):
        """
        Take a step in the environment

        Args:
            action (float): Normalized motor speed command [-1, 1]

        Returns:
            state (np.array): [bar angle, bar angular velocity]
        """

        if not p.isConnected(self.physicsClient):
            self.terminated = True
            self.truncated = True
            self.info = {"episode": {"r": self.episode_reward, "l": self.iterCount}, "disconnected": True}
            return self.state.astype(np.float32), 0.0, self.terminated, self.truncated, self.info

        # SB3 passes actions as arrays. Store both normalized action and motor percentage.
        action_normalized = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        self.action = action_normalized * 100.0
        # Send action to pendulum over serial
        self.send_fake_serial([self.action, 0])
        for _ in range(self.frame_skip):
            p.stepSimulation(physicsClientId=self.physicsClient)
            if self.gui_enabled and self.real_time_render and self.render_fps > 0:
                time.sleep(1.0 / self.render_fps)
        # Read state and episode done flag from serial
        self.state, self.motorAngle, self.terminated = self.get_state()

        # Store cosine for episode diagnostics; cos(theta)=-1 means upright.
        self.episode_angles.append(self.state[1])
        
        # Calculate reward
        reward = self.calculate_reward(self.state, action_normalized)
        self.episode_reward += reward
        self.iterCount += 1
        self.reset_policy(self.maxIter)
        self.info = {
            "episode": {"r": self.episode_reward, "l": self.iterCount},
            "sim_time": self.iterCount * self.frame_skip * self.physics_timestep,
        }

        # return normalized_state, reward, self.done
        return self.state.astype(np.float32), reward, self.terminated, self.truncated, self.info
    
    def calculate_reward(self, state, action_normalized=0.0):
        """
        Calculate the reward for the current state

        Args:
            state (np.array): [sin(theta), cos(theta), theta_dot, motor_angle, motor_velocity]

        Returns:
            reward (float): Reward for the current state
        """

        sin_theta, cos_theta, theta_dot, motor_angle, motor_velocity = state

        # theta=0 is hanging down (cos=1), theta=pi is upright (cos=-1).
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

        if self.out_of_range:
            reward -= 2.0

        return float(reward)
    
    def reset_policy(self, reset_count=200):
        """
        Policy to reset the environment

        Args:
            reset_count (int, optional): Number of iterations to wait before resetting the system. Defaults to 200.
        
        Returns:
            None
        """

        if self.iterCount >= reset_count:
            self.truncated = True

    def send_fake_serial(self, command):
        """
        Send a command to the pendulum, simulating a fake serial connection

        Args:
            command (list): [motor speed percentage, episode done flag]

        Returns:
            None
        """

        motor_speed_percentage = command[0]
        episode_done = command[1]

        if episode_done:
            self.terminated = True
            self.reset_robot(mode="random")
        else:
            self.terminated = False
            # Calculate the motor speed in steps per second
            motor_speed = motor_speed_percentage * self.max_motor_speed / 100.0
            # set the motor velocity
            p.setJointMotorControl2(bodyUniqueId=self.robotId,
                                    jointIndex=self.motor_joint_idx,
                                    controlMode=p.VELOCITY_CONTROL,
                                    targetVelocity=motor_speed,
                                    physicsClientId=self.physicsClient,
                                    )

        # time.sleep(0.1)
    
    def get_state(self):
        """
        Read the state from the pendulum, simulating a fake serial connection

        Args:
            None

        Returns:
            state (np.array): [bar angle, bar angular velocity]
            motor_angle (float): Motor angle in degrees
            done (bool): Episode done flag
        """

        if not p.isConnected(self.physicsClient):
            return np.zeros(self.num_state, dtype=np.float32), 0.0, True

        bar_joint_state = p.getJointState(self.robotId, self.bar_joint_idx, physicsClientId=self.physicsClient)
        motor_joint_state = p.getJointState(self.robotId, self.motor_joint_idx, physicsClientId=self.physicsClient)

        bar_angle = self.normalize_angle(bar_joint_state[0] + self.bar_compensation_angle)
        bar_angular_velocity = bar_joint_state[1]
        motor_angle = motor_joint_state[0] + self.motor_compensation_angle
        motor_angular_velocity = motor_joint_state[1]

        self.out_of_range = bool(abs(motor_angle) > self.motor_angle_limit_rad)
        self.barAngle = round(bar_angle, 4)
        self.barAngularVelocity = round(bar_angular_velocity, 4)
        self.motorAngle = round(np.rad2deg(motor_angle), 4)
        self.motorAngularVelocity = round(motor_angular_velocity, 4)

        normalized_state = np.array(
            [
                np.sin(bar_angle),
                np.cos(bar_angle),
                np.clip(bar_angular_velocity / self.omega_max, -1.0, 1.0),
                np.clip(motor_angle / self.motor_angle_limit_rad, -1.0, 1.0),
                np.clip(motor_angular_velocity / self.max_motor_speed, -1.0, 1.0),
            ],
            dtype=np.float32,
        )

        return normalized_state, self.motorAngle, bool(self.out_of_range)

    @staticmethod
    def normalize_angle(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi
    
    def reset_robot(self, mode="random"):
        """
        Reset the robot state

        Args:
            mode (str, optional): Mode to reset the robot. Defaults to "random".

        Returns:
            state (np.array): [bar angle, bar angular velocity]
        """

        if mode == "random":
            # Reset the robot to a random position
            bar_angle = np.random.uniform(-np.pi, np.pi)
            bar_angular_velocity = np.random.uniform(-self.omega_max, self.omega_max)
            motor_angle = np.deg2rad(np.random.uniform(self.motor_angle_range[0], self.motor_angle_range[1]))

            # Set the robot to the random position
            if self.gui_enabled:
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=self.physicsClient)
            p.resetJointState(self.robotId, self.bar_joint_idx, targetValue=bar_angle, physicsClientId=self.physicsClient)
            # p.resetJointState(self.robotId, self.motor_joint_idx, targetValue=motor_angle)
            p.resetJointState(self.robotId, self.motor_joint_idx, targetValue=-self.motor_compensation_angle, physicsClientId=self.physicsClient)
            # set bar velocity with no force
            p.setJointMotorControl2(bodyUniqueId=self.robotId,
                                    jointIndex=self.bar_joint_idx,
                                    controlMode=p.VELOCITY_CONTROL,
                                    targetVelocity=bar_angular_velocity,
                                    force=0,
                                    physicsClientId=self.physicsClient,
                                    )
            if self.gui_enabled:
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=self.physicsClient)
        elif mode == "home":
            # Reset the robot to the home position
            if self.gui_enabled:
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=self.physicsClient)
            p.resetJointState(self.robotId, self.bar_joint_idx, targetValue=-self.bar_compensation_angle, physicsClientId=self.physicsClient)
            p.resetJointState(self.robotId, self.motor_joint_idx, targetValue=-self.motor_compensation_angle, physicsClientId=self.physicsClient)

            # set bar velocity with no force
            p.setJointMotorControl2(bodyUniqueId=self.robotId,
                                    jointIndex=self.bar_joint_idx,
                                    controlMode=p.VELOCITY_CONTROL,
                                    targetVelocity=0,
                                    force=0,
                                    physicsClientId=self.physicsClient,
                                    )
            if self.gui_enabled:
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=self.physicsClient)
        
        return self.get_state()[0]
    
    def render(self, fps=240.0):
        """
        Render the pendulum in PyBullet

        Args:
            fps (float, optional): Number of frames per second. Defaults to 240.0.

        Returns:
            None
        """
        if self.render_mode == "human":
            time.sleep(1.0 / fps)
    
    def close(self):
        """
        Close the PyBullet connection

        Args:
            None

        Returns:
            None
        """
        if p.isConnected(self.physicsClient):
            p.disconnect(physicsClientId=self.physicsClient)
        
    