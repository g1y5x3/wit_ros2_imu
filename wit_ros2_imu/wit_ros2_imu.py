import time
import math
import serial
import struct
import numpy as np
import threading
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from wit_ros2_imu.protocol import configure_imu, probe_stream


class IMUDriverNode(Node):
    def __init__(self):
        super().__init__('imu_driver_node')

        # Parameters
        self.declare_parameter('port', '/dev/imu_usb')
        self.declare_parameter('baud', 115200)
        self.declare_parameter('auto_configure', True)
        self.declare_parameter('configuration_baud', 9600)
        self.declare_parameter('configuration_probe_timeout', 0.75)
        self.declare_parameter('minimum_output_rate_hz', 80.0)
        
        self.port_name = self.get_parameter('port').get_parameter_value().string_value
        self.baud_rate = self.get_parameter('baud').get_parameter_value().integer_value
        self.auto_configure = self.get_parameter('auto_configure').value
        self.configuration_baud = self.get_parameter('configuration_baud').value
        self.configuration_probe_timeout = self.get_parameter(
            'configuration_probe_timeout'
        ).value
        self.minimum_output_rate_hz = self.get_parameter(
            'minimum_output_rate_hz'
        ).value

        # Internal State
        self.acceleration = [0.0, 0.0, 0.0]
        self.angular_velocity = [0.0, 0.0, 0.0]
        self.angle_degree = [0.0, 0.0, 0.0]
        self.quaternion = [0.0, 0.0, 0.0, 1.0] # [x, y, z, w]
        
        # ROS 2 Publisher
        self.imu_pub = self.create_publisher(Imu, 'imu/data_raw', 10)
        self.imu_msg = Imu()
        self.imu_msg.header.frame_id = 'imu_link'

        # Serial Connection Reference
        self.serial_port = None
        self.running = True

        # Start Driver Thread
        self.driver_thread = threading.Thread(target=self.driver_loop)
        self.driver_thread.daemon = True
        self.driver_thread.start()
        
        self.get_logger().info(
            f"IMU Node starting on {self.port_name} at {self.baud_rate} baud."
        )

    def check_sum(self, data):
        return sum(data[:10]) & 0xFF == data[10]

    def hex_to_short(self, data_bytes):
        return struct.unpack("<hhhh", data_bytes)

    def handle_packet(self, packet_type, data_bytes):
        shorts = self.hex_to_short(data_bytes)

        if packet_type == 0x51:  # Acceleration
            self.acceleration = [s / 32768.0 * 16.0 * 9.80665 for s in shorts[:3]]
            
        elif packet_type == 0x52:  # Angular Velocity
            self.angular_velocity = [s / 32768.0 * 2000.0 * (math.pi / 180.0) for s in shorts[:3]]
            
        elif packet_type == 0x53:  # Euler Angles
            self.get_logger().debug("Using Euler Angle Conversion (0x53)")
            self.angle_degree = [s / 32768.0 * 180.0 for s in shorts[:3]]
            roll, pitch, yaw = map(math.radians, self.angle_degree)
            self.quaternion = self.get_quaternion_from_euler(roll, pitch, yaw)
            self.publish_imu()

        elif packet_type == 0x59: # Native Quaternion
            self.get_logger().debug("Using Native Hardware Quaternion (0x59)")
            q_raw = [s / 32768.0 for s in shorts]
            self.quaternion = [q_raw[1], q_raw[2], q_raw[3], q_raw[0]]
            self.publish_imu()

    def publish_imu(self):
        now = self.get_clock().now().to_msg()
        self.imu_msg.header.stamp = now
        
        self.imu_msg.linear_acceleration.x = self.acceleration[0]
        self.imu_msg.linear_acceleration.y = self.acceleration[1]
        self.imu_msg.linear_acceleration.z = self.acceleration[2]
        
        self.imu_msg.angular_velocity.x = self.angular_velocity[0]
        self.imu_msg.angular_velocity.y = self.angular_velocity[1]
        self.imu_msg.angular_velocity.z = self.angular_velocity[2]
        
        self.imu_msg.orientation.x = self.quaternion[0]
        self.imu_msg.orientation.y = self.quaternion[1]
        self.imu_msg.orientation.z = self.quaternion[2]
        self.imu_msg.orientation.w = self.quaternion[3]
        
        self.imu_pub.publish(self.imu_msg)

    def get_quaternion_from_euler(self, roll, pitch, yaw):
        qx = np.sin(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) - np.cos(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
        qy = np.cos(roll/2) * np.sin(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.cos(pitch/2) * np.sin(yaw/2)
        qz = np.cos(roll/2) * np.cos(pitch/2) * np.sin(yaw/2) - np.sin(roll/2) * np.sin(pitch/2) * np.cos(yaw/2)
        qw = np.cos(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
        return [qx, qy, qz, qw]

    def open_serial(self, baud_rate):
        serial_port = serial.Serial(
            port=self.port_name,
            baudrate=baud_rate,
            timeout=0.05,
        )
        if not serial_port.is_open:
            serial_port.open()
        return serial_port

    def probe_connection(self, serial_port):
        rate, packet_counts = probe_stream(
            serial_port,
            self.configuration_probe_timeout,
            self.minimum_output_rate_hz,
        )
        valid_packets = sum(packet_counts.values())
        return rate, valid_packets

    def prepare_serial_connection(self):
        try:
            target_port = self.open_serial(self.baud_rate)
        except Exception as exc:
            self.get_logger().error(f"Failed to open serial port: {exc}")
            return None

        try:
            rate, valid_packets = self.probe_connection(target_port)
        except Exception as exc:
            target_port.close()
            self.get_logger().error(f"Failed to read from the IMU: {exc}")
            return None

        if rate >= self.minimum_output_rate_hz:
            self.get_logger().info(
                f"IMU is already configured ({rate:.1f} Hz observed); "
                "skipping configuration."
            )
            return target_port

        if not self.auto_configure:
            self.get_logger().error(
                f"IMU configuration check failed ({rate:.1f} Hz observed) and "
                "auto_configure is disabled."
            )
            target_port.close()
            return None

        if valid_packets >= 3:
            configuration_port = target_port
            self.get_logger().warning(
                f"IMU data is only arriving at {rate:.1f} Hz; applying the "
                "100 Hz configuration."
            )
        else:
            target_port.close()
            configuration_baud = self.configuration_baud
            try:
                configuration_port = self.open_serial(configuration_baud)
            except Exception as exc:
                self.get_logger().error(
                    f"Failed to open the IMU at its configuration baud "
                    f"({configuration_baud}): {exc}"
                )
                return None

            try:
                fallback_rate, fallback_packets = self.probe_connection(
                    configuration_port
                )
            except Exception as exc:
                configuration_port.close()
                self.get_logger().error(
                    f"Failed to read the IMU at {configuration_baud} baud: {exc}"
                )
                return None

            if fallback_packets < 3:
                self.get_logger().error(
                    f"No valid IMU packets were detected at either {self.baud_rate} "
                    f"or {configuration_baud} baud."
                )
                configuration_port.close()
                return None

            self.get_logger().warning(
                f"IMU detected at {configuration_baud} baud "
                f"({fallback_rate:.1f} Hz); applying the required configuration."
            )

        try:
            configure_imu(configuration_port, target_baud=self.baud_rate)
            self.get_logger().info(
                f"Saved IMU configuration: 100 Hz at {self.baud_rate} baud."
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to configure the IMU: {exc}")
            return None
        finally:
            if configuration_port.is_open:
                configuration_port.close()

        # Give the sensor time to apply its saved serial settings.
        time.sleep(0.5)

        target_port = None
        try:
            target_port = self.open_serial(self.baud_rate)
            rate, _ = self.probe_connection(target_port)
        except Exception as exc:
            if target_port is not None and target_port.is_open:
                target_port.close()
            self.get_logger().error(
                f"Failed to reconnect after configuring the IMU: {exc}"
            )
            return None

        if rate < self.minimum_output_rate_hz:
            self.get_logger().error(
                f"IMU configuration verification failed: expected approximately "
                f"100 Hz at {self.baud_rate} baud, observed {rate:.1f} Hz."
            )
            target_port.close()
            return None

        self.get_logger().info(
            f"IMU configuration verified ({rate:.1f} Hz observed)."
        )
        return target_port

    def driver_loop(self):
        try:
            self.serial_port = self.prepare_serial_connection()
            if self.serial_port is None:
                return
            self.get_logger().info(f"Connected to IMU at {self.baud_rate} baud.")
        except Exception as e:
            self.get_logger().error(f"Failed to initialize IMU: {e}")
            return

        read_buf = bytearray()
        while rclpy.ok() and self.running:
            try:
                if self.serial_port.in_waiting > 0:
                    read_buf.extend(self.serial_port.read(self.serial_port.in_waiting))
                    while len(read_buf) >= 11:
                        if read_buf[0] == 0x55:
                            packet = read_buf[:11]
                            if self.check_sum(packet):
                                self.handle_packet(packet[1], packet[2:10])
                                del read_buf[:11]
                            else:
                                del read_buf[0]
                        else:
                            del read_buf[0]
                else:
                    time.sleep(0.001)
            except Exception as e:
                if self.running:
                    self.get_logger().error(f"Error in driver loop: {e}")
                break
        
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()

    def destroy_node(self):
        self.running = False
        if self.driver_thread.is_alive():
            self.driver_thread.join(timeout=1.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = IMUDriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Check if context is already shut down to avoid RCLError
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
