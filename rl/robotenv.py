import config
import gymnasium as gym
import numpy as np

import mujoco


class RobotEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(config.MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(low=-np.inf,high=np.inf,shape=(20,),dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1,high=1,shape=(8,),dtype=np.float32)

        # actuator ctrl range
        self.ctrl_low = self.model.actuator_ctrlrange[:,0]
        self.ctrl_high = self.model.actuator_ctrlrange[:,1]

        # descision every 0.02s -> 50 Hz policy
        self.dt = 0.02                                        
        self.n_substeps = round(self.dt / self.model.opt.timestep)
        assert abs(self.n_substeps * self.model.opt.timestep - self.dt) < 1e-9
        self.max_steps = 1000
        
        self.fall_height = config.FALL_HEIGHT

        # previous values for step
        self.prev_ctrl = np.zeros(8)
        self.prev_action = np.zeros(8, dtype=np.float32)
        self.step_count = 0

        self.torso_id = self.model.body("torso").id
        self.stand_height = config.STAND_HEIGHT
        self.cmd_low = np.array(config.CMD_LOW, dtype=np.float32)
        self.cmd_high = np.array(config.CMD_HIGH, dtype=np.float32)
        self.cmd_interval = 200            # new command every 200 steps = 4 s
        self.command = np.zeros(3, dtype=np.float32)
        self.fixed_command = None

        self.stand_pose = np.array(config.STAND_POSE)
        self.filt = np.zeros(8)
        self.max_delta = 10.5*self.dt

        self.foot_ids = [self.model.geom(f"{l}_foot").id for l in ["FL", "FR", "BL", "BR"]]
        self.floor_id = self.model.geom("floor").id
        self.air_time = np.zeros(4)


    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        # reseting the mujoco data
        mujoco.mj_resetData(self.model,self.data)

        yaw = self.np_random.uniform(-np.pi, np.pi)
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

        # adding random changes in joints to slightly change the position of joints so it doesnt explode when it is set in different angle
        nudge = self.np_random.uniform(low=-0.1, high=0.1, size=8)
        joint_angles = np.clip(self.stand_pose + nudge, self.ctrl_low, self.ctrl_high)
        self.filt = np.zeros(8)

        self.data.qpos[2] = 0.13  # spawn slightly high so feet aren't in the floor
        self.data.qpos[7:15] = joint_angles
        self.data.ctrl[:] = joint_angles

        # reset everything step() remembers
        self.prev_ctrl = joint_angles.copy()
        self.prev_action = np.zeros(8, dtype=np.float32)
        self.step_count = 0
        self.air_time = np.zeros(4)

        mujoco.mj_forward(self.model,self.data)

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

    def _get_obs(self):
        sd = self.data.sensordata
        gyro, accel = sd[4:7], sd[7:10]
        joints = self.prev_ctrl.astype(np.float32)
        gyro = gyro + self.np_random.normal(0, 0.02, 3)
        accel = accel + self.np_random.normal(0,0.02,3)
        R = self.data.xmat[self.torso_id].reshape(3, 3)       # reshaping torsos 9x9 rotation to 3x3
        gravity = R.T @ np.array([0.0, 0.0, -1.0])            # "which way is down" in body frame
        return np.concatenate([gravity, gyro, accel, joints, self.command]).astype(np.float32)

    def _sample_command(self):
        if self.fixed_command is not None:
            return self.fixed_command
        if self.np_random.random() < 0.2:                      # 20% "stand still"
            return np.zeros(3, dtype=np.float32)
        return self.np_random.uniform(self.cmd_low, self.cmd_high).astype(np.float32)

    def step(self,action):
        action = np.clip(action, -1.0, 1.0)

        # scaling the actuator to real servo values
        self.filt = 0.7 * self.filt + 0.3 * action          # smooths out per-step jitter
        target = np.clip(self.stand_pose + 0.4 * self.filt, self.ctrl_low, self.ctrl_high)
        # not letting servo move more than max delta
        delta = np.clip(target - self.prev_ctrl, -self.max_delta, self.max_delta)
        ctrl = self.prev_ctrl + delta
        self.prev_ctrl = ctrl
        self.data.ctrl[:] = ctrl

        # run physics for one policy step
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        cmd = self.command
        touch = self._foot_contacts()
        landed = touch & (self.air_time > 0)                       # foot just came down
        air_reward = np.sum(np.clip(self.air_time - 0.1, 0.0, 0.3) * landed)
        if cmd[0] < 0.01:
            air_reward = 0.0                                       # no stepping reward when told to stand
        self.air_time = np.where(touch, 0.0, self.air_time + 0.02)

        self.step_count += 1

        R = self.data.xmat[self.torso_id].reshape(3, 3)
        vel_body = R.T @ self.data.qvel[0:3]       
        vx, vy = vel_body[0], vel_body[1]          # forward, sideways
        yaw_rate = self.data.qvel[5]               
        gravity = R.T @ np.array([0.0, 0.0, -1.0])
        upright = -gravity[2]
        height = self.data.qpos[2]

        
        r_vx     = np.exp(-(vx - cmd[0]) ** 2 / 0.0025) # error on actual forward speed fromt he commanded one
        r_vy     = np.exp(-(vy - cmd[1]) ** 2 / 0.01) # sideways speed
        r_yaw    = np.exp(-(yaw_rate - cmd[2]) ** 2 / 0.1) # turn
        r_height = np.exp(-(height - self.stand_height) ** 2 / 0.001) 
        smooth   = np.sum((action - self.prev_action) ** 2) # so the change in commands are not too absurd
        energy   = np.sum(self.data.actuator_force ** 2)

        tracking = 1.5 * r_vx + 0.5 * r_vy + 0.8 * r_yaw
        reward = r_height * upright * tracking - 0.01 * smooth - 0.1 * energy + 1.0 * air_reward

        terminated = bool(height < self.fall_height or upright < 0.5)
        if terminated:
            reward -= 5.0
        truncated = bool(self.step_count >= self.max_steps)

        if self.step_count % self.cmd_interval == 0:
            self.command = self._sample_command()

        self.prev_action = action.astype(np.float32)
        
        info = {"r_vx": r_vx, "r_vy": r_vy, "r_yaw": r_yaw, "r_height": r_height, "r_air": air_reward,"r_smooth": smooth}


        return self._get_obs(), float(reward), terminated, truncated, info


 


