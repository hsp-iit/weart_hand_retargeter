# ROS receipt time; source_timestamp preserves the WEART SDK clock unchanged.
std_msgs/Header header
int64 source_timestamp

# WEART normalized tracking values in [0, 1].
float64 closure
float64 adduction
bool adduction_valid

# Raw thimble measurements with units stated in the field names.
geometry_msgs/Vector3 acceleration_g
geometry_msgs/Vector3 angular_velocity_deg_s
float64 tof_distance_mm
bool tof_valid
