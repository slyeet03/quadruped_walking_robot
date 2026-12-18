MODEL_PATH = '../mujoco/model.xml'
STAND_POSE = [0.0, -0.25, 0.0, -0.25, -0.50, -0.25, 0.50, -0.25]   
STAND_HEIGHT = 0.115    
FALL_HEIGHT = 0.75 * STAND_HEIGHT

CMD_LOW  = [0.06, 0.0, 0.0]
CMD_HIGH = [0.12, 0.0, 0.0]     

TURN_LOW = 0.3
TURN_HIGH = 0.5
TURN_PER_HZ = 0.645

GAIT_SWING = 0.45
GAIT_HIP_AMP = 0.4
GAIT_KNEE_AMP = 0.6
GAIT_SPEED_PER_HZ = 0.1         
RESIDUAL_SCALE = 0.15          

DR_SCALE = 1.0        # 0 = no randomization, 1 = full ranges (0.5 = gentler)
PUSH_FORCE = 0.6      # N, maximum random shove on the torso
