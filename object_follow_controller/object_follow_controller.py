#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist


class ObjectFollowController(Node):
    def __init__(self):
        super().__init__('object_follow_controller')

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.create_subscription(Int32, '/servo_s1', self.servo_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

        self.servo_x = 0
        self.front_distance = 999.0

        self.safe_distance = 0.65
        self.stop_distance = 0.45
        self.forward_speed = 0.08
        self.turn_gain = 0.012

        self.timer = self.create_timer(0.1, self.control_loop)

        self.get_logger().info('Object follow controller started')

    def servo_callback(self, msg):
        self.servo_x = msg.data

    def scan_callback(self, msg):
        ranges = list(msg.ranges)

        front_ranges = []

        n = len(ranges)
        centre = n // 2

        # Use about +/- 15 degrees around front
        window = max(5, int(n * 15 / 360))

        for i in range(centre - window, centre + window):
            if 0 <= i < n:
                r = ranges[i]
                if math.isfinite(r) and msg.range_min < r < msg.range_max:
                    front_ranges.append(r)

        if front_ranges:
            self.front_distance = min(front_ranges)
        else:
            self.front_distance = 999.0

    def control_loop(self):
        cmd = Twist()

        # Turning based on gimbal angle
        # If servo is far from centre, robot turns to face target
        cmd.angular.z = -self.turn_gain * float(self.servo_x)

        # Distance control using LiDAR
        if self.front_distance > self.safe_distance:
            cmd.linear.x = self.forward_speed
        elif self.front_distance < self.stop_distance:
            cmd.linear.x = -0.03
        else:
            cmd.linear.x = 0.0

        # Limit turning speed
        if cmd.angular.z > 0.4:
            cmd.angular.z = 0.4
        if cmd.angular.z < -0.4:
            cmd.angular.z = -0.4

        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectFollowController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
