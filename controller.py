
class RocketController:
    def __init__(self, pad_center=50.0):
        self.pad_center = pad_center

    def get_action(self, state):
        x, y, vx, vy, angle = state
        x_error = self.pad_center - x
        target_vx = max(-0.25, min(0.25, 0.15 * x_error))

        if vx < target_vx - 0.04:
            horizontal_action = 3
        elif vx > target_vx + 0.04:
            horizontal_action = 2
        else:
            horizontal_action = 0

        if y > 25:
            target_vy = -1.0
        elif y > 10:
            target_vy = -0.6
        elif y > 4:
            target_vy = -0.35
        elif y > 1:
            target_vy = -0.15
        else:
            target_vy = -0.05

        if vy < target_vy - 0.05:
            return 1

        if abs(vx - target_vx) > 0.08 and abs(x_error) > 0.5:
            return horizontal_action

        return 0