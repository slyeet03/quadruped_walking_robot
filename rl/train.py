from robotenv import RobotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


class RewardLogger(BaseCallback):
    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info.items():
                if k.startswith("r_"):
                    self.logger.record_mean("reward_terms/" + k, v)
        return True

class StdClamp(BaseCallback):
    def _on_rollout_end(self):
        self.model.policy.log_std.data.clamp_(-3.0, -0.3)   
    def _on_step(self):
        return True

def make_env(seed):
    def _init():
        env=RobotEnv()
        env=Monitor(env)
        env.reset(seed=seed)
        return env
        
    return _init

if __name__=="__main__":    
    n_envs = 8
    env = SubprocVecEnv([make_env(i) for i in range(n_envs)])
    env = VecNormalize.load("./runs/baseline_v2_turning_vecnormal.pkl",env)
    env.training = True

    model = PPO.load("./runs/baseline_v2_turning.zip", env=env, device="cpu")

    checkpoint_cb = CheckpointCallback(
        save_freq=5_00_000 // n_envs,
        save_path="./checkpoints",
        name_prefix="dr",
        save_vecnormalize=True,
    )

    model.learn(5_000_000,reset_num_timesteps=False, callback=[checkpoint_cb,RewardLogger(),StdClamp()], progress_bar=True)
    model.save("./runs/model")
    env.save("./runs/model_vecnormal.pkl")
