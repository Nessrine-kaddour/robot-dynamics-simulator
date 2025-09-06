# Robot Dynamics Simulator - Phase 1: 2-DOF Robotic Arm
# File: main.py

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider
import time

class RobotArm:
    """2-DOF Robotic Arm Class"""
    
    def __init__(self, link1_length=1.0, link2_length=0.8):
        self.L1 = link1_length  # Length of first link
        self.L2 = link2_length  # Length of second link
        self.joint1_angle = 0.0  # Joint 1 angle (radians)
        self.joint2_angle = 0.0  # Joint 2 angle (radians)
        
        # Joint limits (radians)
        self.joint1_limits = (-np.pi, np.pi)
        self.joint2_limits = (-np.pi, np.pi)
        
    def set_joint_angles(self, theta1, theta2):
        """Set joint angles with limit checking"""
        self.joint1_angle = np.clip(theta1, self.joint1_limits[0], self.joint1_limits[1])
        self.joint2_angle = np.clip(theta2, self.joint2_limits[0], self.joint2_limits[1])
    
    def get_joint_positions(self):
        """Get all joint positions for visualization"""
        # Base position
        base = np.array([0, 0])
        
        # Joint 1 position (end of first link)
        joint1 = np.array([
            self.L1 * np.cos(self.joint1_angle),
            self.L1 * np.sin(self.joint1_angle)
        ])
        
        # End effector position (end of second link)
        end_effector = joint1 + np.array([
            self.L2 * np.cos(self.joint1_angle + self.joint2_angle),
            self.L2 * np.sin(self.joint1_angle + self.joint2_angle)
        ])
        
        return base, joint1, end_effector

class ForwardKinematics:
    """Forward Kinematics Calculator"""
    
    @staticmethod
    def calculate(robot_arm):
        """Calculate end-effector position from joint angles"""
        theta1 = robot_arm.joint1_angle
        theta2 = robot_arm.joint2_angle
        L1 = robot_arm.L1
        L2 = robot_arm.L2
        
        # End-effector position
        x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
        y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
        
        return np.array([x, y])

class InverseKinematics:
    """Inverse Kinematics Calculator"""
    
    @staticmethod
    def calculate(robot_arm, target_x, target_y):
        """Calculate joint angles for target position"""
        L1 = robot_arm.L1
        L2 = robot_arm.L2
        
        # Distance from base to target
        r = np.sqrt(target_x**2 + target_y**2)
        
        # Check if target is reachable
        if r > (L1 + L2) or r < abs(L1 - L2):
            print(f"Target ({target_x:.2f}, {target_y:.2f}) is not reachable!")
            return None, None
        
        # Calculate theta2 using law of cosines
        cos_theta2 = (r**2 - L1**2 - L2**2) / (2 * L1 * L2)
        cos_theta2 = np.clip(cos_theta2, -1, 1)  # Ensure valid range
        
        # Two solutions for theta2 (elbow up/down)
        theta2_1 = np.arccos(cos_theta2)
        theta2_2 = -np.arccos(cos_theta2)
        
        # Calculate corresponding theta1 values
        k1 = L1 + L2 * np.cos(theta2_1)
        k2 = L2 * np.sin(theta2_1)
        theta1_1 = np.arctan2(target_y, target_x) - np.arctan2(k2, k1)
        
        k1 = L1 + L2 * np.cos(theta2_2)
        k2 = L2 * np.sin(theta2_2)
        theta1_2 = np.arctan2(target_y, target_x) - np.arctan2(k2, k1)
        
        # Return elbow-up solution (you can modify this logic)
        return theta1_1, theta2_1

class PIDController:
    """PID Controller for joint control"""
    
    def __init__(self, kp=1.0, ki=0.1, kd=0.01):
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain
        
        self.previous_error = 0.0
        self.integral = 0.0
        self.dt = 0.01  # Time step
        
    def update(self, setpoint, current_value):
        """Calculate PID output"""
        error = setpoint - current_value
        
        # Proportional term
        proportional = self.kp * error
        
        # Integral term
        self.integral += error * self.dt
        integral_term = self.ki * self.integral
        
        # Derivative term
        derivative = (error - self.previous_error) / self.dt
        derivative_term = self.kd * derivative
        
        # PID output
        output = proportional + integral_term + derivative_term
        
        self.previous_error = error
        return output
    
    def reset(self):
        """Reset PID controller state"""
        self.previous_error = 0.0
        self.integral = 0.0

class RobotVisualizer:
    """Robot Arm Visualizer"""
    
    def __init__(self, robot_arm):
        self.robot = robot_arm
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        
        # Set up the plot
        workspace_limit = self.robot.L1 + self.robot.L2 + 0.5
        self.ax.set_xlim(-workspace_limit, workspace_limit)
        self.ax.set_ylim(-workspace_limit, workspace_limit)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_title('2-DOF Robot Arm Simulator')
        
        # Initialize plot elements
        self.arm_line, = self.ax.plot([], [], 'b-', linewidth=3, label='Robot Arm')
        self.joints = self.ax.plot([], [], 'ro', markersize=8)[0]
        self.end_effector = self.ax.plot([], [], 'go', markersize=10, label='End Effector')[0]
        self.target_point = self.ax.plot([], [], 'r*', markersize=15, label='Target')[0]
        
        # Add workspace circle
        workspace_circle = plt.Circle((0, 0), self.robot.L1 + self.robot.L2, 
                                     fill=False, linestyle='--', alpha=0.5)
        self.ax.add_patch(workspace_circle)
        
        self.ax.legend()
        
        # Add sliders for manual control
        self.add_sliders()
        
        # Target position
        self.target_pos = np.array([1.5, 1.0])
        
    def add_sliders(self):
        """Add sliders for joint control"""
        # Create slider axes
        ax_joint1 = plt.axes([0.2, 0.02, 0.3, 0.03])
        ax_joint2 = plt.axes([0.6, 0.02, 0.3, 0.03])
        
        # Create sliders
        self.slider_joint1 = Slider(ax_joint1, 'Joint 1', -np.pi, np.pi, valinit=0)
        self.slider_joint2 = Slider(ax_joint2, 'Joint 2', -np.pi, np.pi, valinit=0)
        
        # Connect sliders to update function
        self.slider_joint1.on_changed(self.update_joints)
        self.slider_joint2.on_changed(self.update_joints)
    
    def update_joints(self, val):
        """Update robot position from sliders"""
        theta1 = self.slider_joint1.val
        theta2 = self.slider_joint2.val
        self.robot.set_joint_angles(theta1, theta2)
        self.update_plot()
    
    def update_plot(self):
        """Update the visualization"""
        base, joint1, end_effector = self.robot.get_joint_positions()
        
        # Update arm links
        arm_x = [base[0], joint1[0], end_effector[0]]
        arm_y = [base[1], joint1[1], end_effector[1]]
        self.arm_line.set_data(arm_x, arm_y)
        
        # Update joints
        joint_x = [base[0], joint1[0]]
        joint_y = [base[1], joint1[1]]
        self.joints.set_data(joint_x, joint_y)
        
        # Update end effector
        self.end_effector.set_data([end_effector[0]], [end_effector[1]])
        
        # Update target
        self.target_point.set_data([self.target_pos[0]], [self.target_pos[1]])
        
        plt.draw()
    
    def set_target(self, x, y):
        """Set target position"""
        self.target_pos = np.array([x, y])
        self.update_plot()
    
    def demonstrate_inverse_kinematics(self):
        """Demonstrate inverse kinematics"""
        # Calculate joint angles for target position
        theta1, theta2 = InverseKinematics.calculate(self.robot, 
                                                   self.target_pos[0], 
                                                   self.target_pos[1])
        
        if theta1 is not None and theta2 is not None:
            self.robot.set_joint_angles(theta1, theta2)
            self.slider_joint1.set_val(theta1)
            self.slider_joint2.set_val(theta2)
            print(f"IK Solution: θ1={np.degrees(theta1):.1f}°, θ2={np.degrees(theta2):.1f}°")
        
        self.update_plot()

def main():
    """Main function to run the simulator"""
    # Create robot arm
    robot = RobotArm(link1_length=1.0, link2_length=0.8)
    
    # Create visualizer
    viz = RobotVisualizer(robot)
    
    # Set initial target
    viz.set_target(1.2, 0.8)
    
    # Initial plot update
    viz.update_plot()
    
    print("Robot Dynamics Simulator - Phase 1")
    print("="*40)
    print("Controls:")
    print("- Use sliders to control joint angles manually")
    print("- Click 'Demonstrate IK' button to solve inverse kinematics")
    print("- Close window to exit")
    
    # Add button for IK demonstration
    from matplotlib.widgets import Button
    ax_button = plt.axes([0.45, 0.9, 0.1, 0.04])
    button = Button(ax_button, 'Demo IK')
    button.on_clicked(lambda x: viz.demonstrate_inverse_kinematics())
    
    # Test forward and inverse kinematics
    print("\nTesting Forward Kinematics:")
    robot.set_joint_angles(np.pi/4, np.pi/3)
    fk_result = ForwardKinematics.calculate(robot)
    print(f"Joint angles: θ1=45°, θ2=60°")
    print(f"End-effector position: ({fk_result[0]:.3f}, {fk_result[1]:.3f})")
    
    print("\nTesting Inverse Kinematics:")
    target = [1.2, 0.8]
    theta1, theta2 = InverseKinematics.calculate(robot, target[0], target[1])
    if theta1 is not None:
        print(f"Target: ({target[0]}, {target[1]})")
        print(f"Joint angles: θ1={np.degrees(theta1):.1f}°, θ2={np.degrees(theta2):.1f}°")
        
        # Verify by forward kinematics
        robot.set_joint_angles(theta1, theta2)
        verification = ForwardKinematics.calculate(robot)
        print(f"Verification: ({verification[0]:.3f}, {verification[1]:.3f})")
    
    plt.show()

if __name__ == "__main__":
    main()