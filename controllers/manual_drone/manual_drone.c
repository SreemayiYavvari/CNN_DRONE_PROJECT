
#include <stdio.h>
#include <math.h>

#include <webots/robot.h>
#include <webots/motor.h>
#include <webots/keyboard.h>
#include <webots/inertial_unit.h>
#include <webots/gps.h>
#include <webots/gyro.h>

#define TIME_STEP 32

double clamp(double v, double min, double max) {
  if (v < min) return min;
  if (v > max) return max;
  return v;
}

int main() {

  wb_robot_init();

  // Sensors
  WbDeviceTag imu = wb_robot_get_device("inertial unit");
  WbDeviceTag gps = wb_robot_get_device("gps");
  WbDeviceTag gyro = wb_robot_get_device("gyro");

  wb_inertial_unit_enable(imu, TIME_STEP);
  wb_gps_enable(gps, TIME_STEP);
  wb_gyro_enable(gyro, TIME_STEP);

  // Motors
  WbDeviceTag fl = wb_robot_get_device("front left propeller");
  WbDeviceTag fr = wb_robot_get_device("front right propeller");
  WbDeviceTag rl = wb_robot_get_device("rear left propeller");
  WbDeviceTag rr = wb_robot_get_device("rear right propeller");

  WbDeviceTag motors[] = {fl, fr, rl, rr};

  for (int i = 0; i < 4; i++) {
    wb_motor_set_position(motors[i], INFINITY);
    wb_motor_set_velocity(motors[i], 1.0);
  }

  // Keyboard
  wb_keyboard_enable(TIME_STEP);

  // Control settings
  double target_altitude = 1.0;

  const double thrust = 68.5;
  const double vertical_p = 3.0;
  const double roll_p = 50.0;
  const double pitch_p = 30.0;

  // Manual movement strengths
  const double forward_power = 2.0;
  const double sideways_power = 1.0;
  const double rotation_power = 1.3;
  const double altitude_step = 0.05;

  printf("\n===== FULL MANUAL DRONE CONTROL =====\n");
  printf("UP             : Forward\n");
  printf("DOWN           : Backward\n");
  printf("LEFT           : Rotate left\n");
  printf("RIGHT          : Rotate right\n");
  printf("SHIFT + UP     : Increase altitude\n");
  printf("SHIFT + DOWN   : Decrease altitude\n");
  printf("SHIFT + LEFT   : Move left\n");
  printf("SHIFT + RIGHT  : Move right\n");
  printf("Release keys   : Stop manual movement\n");
  printf("=====================================\n");

  while (wb_robot_step(TIME_STEP) != -1) {

    const double *rpy =
      wb_inertial_unit_get_roll_pitch_yaw(imu);

    const double *gps_values =
      wb_gps_get_values(gps);

    const double *gyro_values =
      wb_gyro_get_values(gyro);

    double roll = rpy[0];
    double pitch = rpy[1];
    double altitude = gps_values[2];

    double roll_rate = gyro_values[0];
    double pitch_rate = gyro_values[1];

    double roll_command = 0.0;
    double pitch_command = 0.0;
    double yaw_command = 0.0;

    int key = wb_keyboard_get_key();

    // Continuous keyboard control
    while (key != -1) {

      if (key == WB_KEYBOARD_UP)
        pitch_command = -forward_power;

      else if (key == WB_KEYBOARD_DOWN)
        pitch_command = forward_power;

      else if (key == WB_KEYBOARD_LEFT)
        yaw_command = rotation_power;

      else if (key == WB_KEYBOARD_RIGHT)
        yaw_command = -rotation_power;

      else if (key == (WB_KEYBOARD_SHIFT + WB_KEYBOARD_UP))
        target_altitude += altitude_step;

      else if (key == (WB_KEYBOARD_SHIFT + WB_KEYBOARD_DOWN))
        target_altitude = fmax(0.2, target_altitude - altitude_step);

      else if (key == (WB_KEYBOARD_SHIFT + WB_KEYBOARD_LEFT))
        roll_command = sideways_power;

      else if (key == (WB_KEYBOARD_SHIFT + WB_KEYBOARD_RIGHT))
        roll_command = -sideways_power;

      key = wb_keyboard_get_key();
    }

    // Stabilization
    double roll_input =
      roll_p * clamp(roll, -1.0, 1.0)
      + roll_rate + roll_command;

    double pitch_input =
      pitch_p * clamp(pitch, -1.0, 1.0)
      - pitch_rate + pitch_command;

    double vertical_error =
      target_altitude - altitude + 0.6;

    double vertical_input =
      vertical_p * pow(clamp(vertical_error, -1.0, 1.0), 3.0);

    // Motor mixing
    double front_left =
      thrust + vertical_input - roll_input
      - pitch_input + yaw_command;

    double front_right =
      thrust + vertical_input + roll_input
      - pitch_input - yaw_command;

    double rear_left =
      thrust + vertical_input - roll_input
      + pitch_input - yaw_command;

    double rear_right =
      thrust + vertical_input + roll_input
      + pitch_input + yaw_command;

    // Apply motor velocities
    wb_motor_set_velocity(fl, front_left);
    wb_motor_set_velocity(fr, -front_right);
    wb_motor_set_velocity(rl, -rear_left);
    wb_motor_set_velocity(rr, rear_right);

    printf("Altitude: %.2f | Target: %.2f\n",
           altitude, target_altitude);
  }

  wb_robot_cleanup();

  return 0;
}

