MODEL_PATH = '../mujoco/model.xml'

STAND_HEIGHT = 0.115          
FALL_HEIGHT = 0.75*STAND_HEIGHT           
STAND_POSE = [0.0, -0.49, 0.0, -0.50, -0.50, -0.46, 0.50, -0.54]
# command ranges: [forward m/s, sideways m/s, turn rad/s]
CMD_LOW  = [0.06, 0.0, 0.0]
CMD_HIGH = [0.12, 0.0, 0.0]  # stage 1: forward and stop only
