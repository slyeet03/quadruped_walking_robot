import config
import gymnasium as gym
import numpy as np

import mujoco

LEG_SIDE = np.array([-1.0, 1.0, -1.0, 1.0])   # FL, FR, BL, BR (left = -1, right = +1); positive hip = forward
LEG_OFF = np.array([0.0, 0.5, 0.5, 0.0])      # diagonal pairs (FL+BR, FR+BL) move together


class RobotEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(config.MODEL_PATH)
        self.data = mujoco.MjData(self.model)

        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(22,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        self.dt = 0.02
        self.n_substeps = round(self.dt / self.model.opt.timestep)
        assert abs(self.n_substeps * self.model.opt.timestep - self.dt) < 1e-9, \
            f"timestep {self.model.opt.timestep} does not divide {self.dt}; check <option timestep> in the XML"
        self.max_steps = 1000
        self.max_delta = 10.5 * self.dt            # real SG90 speed limit

        self.fall_height = config.FALL_HEIGHT
        self.stand_height = config.STAND_HEIGHT
        self.stand_pose = np.array(config.STAND_POSE, dtype=np.float64)

        # reference gait
        self.swing = config.GAIT_SWING
        self.hip_amp = config.GAIT_HIP_AMP
        self.knee_amp = config.GAIT_KNEE_AMP
        self.speed_per_hz = config.GAIT_SPEED_PER_HZ
        self.residual = config.RESIDUAL_SCALE
        self.phase = 0.0                           # position in the stride, 0..1
        self.gait_scale = 0.0                      # 0 = standing, 1 = full gait (ramps smoothly)

        # commands: [forward m/s, sideways m/s, turn rad/s]
        self.cmd_low = np.array(config.CMD_LOW, dtype=np.float32)
        self.cmd_high = np.array(config.CMD_HIGH, dtype=np.float32)
        self.cmd_interval = 200
        self.command = np.zeros(3, dtype=np.float32)
        self.fixed_command = None

        # ids
        self.torso_id = self.model.body("torso").id
        self.torso_geom = self.model.geom("torso_geom").id
        self.floor_id = self.model.geom("floor").id
        self.foot_ids = [self.model.geom(f"{l}_foot").id for l in ["FL", "FR", "BL", "BR"]]

        # memory between steps
        self.prev_ctrl = self.stand_pose.copy()
        self.prev_action = np.zeros(8, dtype=np.float32)
        self.filt = np.zeros(8)
        self.air_time = np.zeros(4)
        self.step_count = 0

        self.turn_per_hz = config.TURN_PER_HZ
        self.turn_low, self.turn_high = config.TURN_LOW, config.TURN_HIGH
        self.freq = 0.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        yaw = self.np_random.uniform(-np.pi, np.pi)
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        nudge = self.np_random.uniform(-0.1, 0.1, size=8)
        joint_angles = np.clip(self.stand_pose + nudge, self.ctrl_low, self.ctrl_high)

        self.data.qpos[2] = 0.13
        self.data.qpos[7:15] = joint_angles
        self.data.ctrl[:] = joint_angles

        self.prev_ctrl = joint_angles.copy()
        self.prev_action = np.zeros(8, dtype=np.float32)
        self.filt = np.zeros(8)
        self.air_time = np.zeros(4)
        self.step_count = 0
        self.phase = float(self.np_random.uniform(0.0, 1.0))
        self.gait_scale = 0.0

        mujoco.mj_forward(self.model, self.data)
        self.command = self._sample_command()
        return self._get_obs(), {}

    def _foot_contacts(self):
        touch = np.zeros(4, dtype=bool)
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if self.floor_id in pair:
                for i, g in enumerate(self.foot_ids):
                    if g in pair:
                        touch[i] = True
        return touch

    def _torso_on_floor(self):
        for c in self.data.contact[:self.data.ncon]:
            if {c.geom1, c.geom2} == {self.floor_id, self.torso_geom}:
                return True
        return False

    def _gait_offsets(self):
        # each legs own position in its cycle
        u = (self.phase + LEG_OFF) % 1.0
        # swing -> when foot is in air
        swing = u < self.swing
        ss = np.where(swing, u / self.swing, (u - self.swing) / (1.0 - self.swing))
        # -cos -> -1 to 1 -> hip moves smoothly
        hip = np.where(swing, -np.cos(np.pi * ss), 1.0 - 2.0 * ss)  
        # sin -> 0 to 1 to 0 -> knee lifting to make a step then coming back down
        lift = np.where(swing, np.sin(np.pi * ss), 0.0)
        # one leg more speed one leg less speed -> turn
        fwd = 1.0 if self.command[0] > 0.02 else 0.0
        turn = float(np.sign(self.command[2])) if abs(self.command[2]) > 0.05 else 0.0
        d = np.clip(fwd + turn * LEG_SIDE, -1.0, 1.0)     # per leg stride direction

        out = np.zeros(8)
        out[0::2] = LEG_SIDE * self.hip_amp * d * hip
        out[1::2] = -self.knee_amp * lift
        return out * self.gait_scale

    def _get_obs(self):
        sd = self.data.sensordata
        gyro, accel = sd[4:7], sd[7:10]
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        gravity = R.T @ np.array([0.0, 0.0, -1.0])
        joints = self.prev_ctrl                    
        clock = np.array([np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)])
        return np.concatenate([gravity, gyro, accel, joints, self.command, clock]).astype(np.float32)

    def _sample_command(self):
        if self.fixed_command is not None:
            return np.array(self.fixed_command, dtype=np.float32)
        r = self.np_random.random()
        if r < 0.20:                                        # stand still
            return np.zeros(3, dtype=np.float32)
        if r < 0.65:                                        # walk forward
            return np.array([self.np_random.uniform(self.cmd_low[0], self.cmd_high[0]), 0.0, 0.0], dtype=np.float32)
        sign = 1.0 if r < 0.825 else -1.0                   # turn left / right in place
        
        return np.array([0.0, 0.0, sign * self.np_random.uniform(self.turn_low, self.turn_high)], dtype=np.float32)

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)

        walking = self.command[0] > 0.02 or abs(self.command[2]) > 0.05
        # speed = frequency * distance per stride
        f_fwd = abs(self.command[0]) / self.speed_per_hz
        f_turn = abs(self.command[2]) / self.turn_per_hz

        freq = float(np.clip(max(f_fwd, f_turn), 0.6, 1.4)) if walking else 0.0
        self.freq = freq
        self.phase = (self.phase + freq * self.dt) % 1.0
        self.gait_scale += 0.1 * ((1.0 if walking else 0.0) - self.gait_scale)

        # target = standing pose + reference gait + small learned correction
        self.filt = 0.7 * self.filt + 0.3 * action # low pass filter
        target = np.clip(
            self.stand_pose + self._gait_offsets() + self.residual * self.filt,
            self.ctrl_low, self.ctrl_high,
        )

        # servo speed limit
        delta = np.clip(target - self.prev_ctrl, -self.max_delta, self.max_delta)
        ctrl = self.prev_ctrl + delta
        self.prev_ctrl = ctrl
        self.data.ctrl[:] = ctrl

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        cmd = self.command
        
        # air time
        touch = self._foot_contacts()
        landed = touch & (self.air_time > 0)
        air_reward = float(np.sum(np.clip(self.air_time - 0.1, 0.0, 0.3) * landed))
        # to prevent tiny hops
        if cmd[0] < 0.01 and abs(cmd[2]) < 0.05:
            air_reward = 0.0

        self.air_time = np.where(touch, 0.0, self.air_time + self.dt)

        R = self.data.xmat[self.torso_id].reshape(3, 3)
        vel_body = R.T @ self.data.qvel[0:3]
        vx, vy = vel_body[0], vel_body[1]
        yaw_rate = self.data.qvel[5]
        gravity = R.T @ np.array([0.0, 0.0, -1.0])
        upright = -gravity[2]
        height = self.data.qpos[2]

        r_vx = np.exp(-(vx - cmd[0]) ** 2 / 0.0025)
        r_vy = np.exp(-(vy - cmd[1]) ** 2 / 0.01)
        r_yaw = np.exp(-(yaw_rate - cmd[2]) ** 2 / 0.1)
        r_height = np.exp(-(height - self.stand_height) ** 2 / 0.001)
        smooth = np.sum((action - self.prev_action) ** 2)
        energy = np.sum(self.data.actuator_force ** 2)
        
        r_yaw = np.exp(-(yaw_rate - cmd[2]) ** 2 / 0.04)
        tracking = 1.5 * r_vx + 0.5 * r_vy + 1.5 * r_yaw

        reward = r_height * upright * tracking - 0.01 * smooth - 0.1 * energy + 1.0 * air_reward

        terminated = bool(height < self.fall_height or upright < 0.5 or self._torso_on_floor())
        if terminated:
            reward -= 5.0
        truncated = bool(self.step_count >= self.max_steps)

        if self.step_count % self.cmd_interval == 0:
            self.command = self._sample_command()

        self.prev_action = action.astype(np.float32)

        info = {"r_vx": float(r_vx), "r_vy": float(r_vy), "r_yaw": float(r_yaw),
                "r_height": float(r_height), "r_air": air_reward, "r_smooth": float(smooth)}
        return self._get_obs(), float(reward), terminated, truncated, info
