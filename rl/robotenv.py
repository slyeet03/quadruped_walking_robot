import config
import gymnasium as gym
import numpy as np

import mujoco


class RobotEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(config.MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(low=-np.inf,high=np.inf,shape=(18,),dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1,high=1,shape=(8,),dtype=np.float32)

        # actuator ctrl range
        self.ctrl_low = self.model.actuator_ctrlrange[:,0]
        self.ctrl_high = self.model.actuator_ctrlrange[:,1]

        # descision every 0.02s -> 50 Hz policy
        self.n_substeps = 10
        self.max_steps = 1000
        # servo speed limit: 10.5 rad/s * 0.02 s
        self.max_delta = 10.5 * 0.02

        self.fall_height = config.FALL_HEIGHT

        # previous values for step
        self.prev_ctrl = np.zeros(8)
        self.prev_action = np.zeros(8, dtype=np.float32)
        self.step_count = 0


    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        # reseting the mujoco data
        mujoco.mj_resetData(self.model,self.data)
        
        # adding random changes in joints to slightly change the position of joints so it doesnt explode when it is set in different angle
        nudge = self.np_random.uniform(low=-0.1, high=0.1, size=8)
        joint_angles = np.clip(nudge, self.ctrl_low, self.ctrl_high)

        self.data.qpos[2] = 0.13  # spawn slightly high so feet aren't in the floor
        self.data.qpos[7:15] = joint_angles
        self.data.ctrl[:] = joint_angles

        # reset everything step() remembers
        self.prev_ctrl = joint_angles.copy()
        self.prev_action = np.zeros(8, dtype=np.float32)
        self.step_count = 0

        mujoco.mj_forward(self.model,self.data)

        return self._get_obs(), {}

    def _get_obs(self):
        return self.data.sensordata.astype(np.float32)

    def step(self,action):
        action = np.clip(action, -1.0, 1.0)

        # scaling the actuator to real servo values
        target = self.ctrl_low + (action + 1.0) * 0.5 * (self.ctrl_high - self.ctrl_low)

        # not letting servo move more than max delta
        delta = np.clip(target - self.prev_ctrl, -self.max_delta, self.max_delta)
        ctrl = self.prev_ctrl + delta
        self.prev_ctrl = ctrl
        self.data.ctrl[:] = ctrl

        # run physics for one policy step
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        # height         
        height = self.data.qpos[2]
        # rotation quaternion
        qx, qy = self.data.qpos[4], self.data.qpos[5]
        # uprightness (1.0 = level, 0 = on its side)
        upright = 1.0 - 2.0 * (qx * qx + qy * qy)

        # reward -> standing upright good, small penalty for moving too fast
        smoothness_penalty = np.sum((action - self.prev_action) ** 2)
        reward = 1.0 * upright - 0.01 * smoothness_penalty

        terminated = bool(height < self.fall_height or upright < 0.5)
        if terminated:
            reward -= 5.0
        truncated = bool(self.step_count >= self.max_steps)

        self.prev_action = action.astype(np.float32)

        return self._get_obs(), float(reward), terminated, truncated, {}


 


