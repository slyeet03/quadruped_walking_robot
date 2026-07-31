import config
import mujoco.viewer

import mujoco


class RobotEnv:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(config.MODEL_PATH)
        self.data = mujoco.MjData(model)
        self.obs_space = []
        self.action_space = []




