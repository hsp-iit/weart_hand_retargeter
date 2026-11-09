#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <leap_hand_utils/leap_controller.h>

namespace py = pybind11;

PYBIND11_MODULE(leap_cpp, m) {
  py::class_<LeapController>(m, "LeapController")
      .def(py::init<const std::string &, int>(),
           py::arg("usb_port") = "/dev/ttyUSB0",
           py::arg("baudrate") = 4000000)
      .def("connect", &LeapController::connect)
      .def("disconnect", &LeapController::disconnect)
      .def("setGains", &LeapController::setGains, py::arg("kp") = 600,
           py::arg("ki") = 0, py::arg("kd") = 200)
      .def("getGains", &LeapController::getGains)
      .def("getMotors", &LeapController::getMotors,
           py::return_value_policy::reference_internal)
      .def("set_leap", &LeapController::set_leap)
      .def("setJointPose", &LeapController::setJointPose)
      .def("getJointPose", &LeapController::getJointPose)
      .def("set_allegro", &LeapController::set_allegro)
      .def("set_ones", &LeapController::set_ones)
      .def("read_pos_vel", &LeapController::read_pos_vel)
      .def("read_pos_vel_cur", &LeapController::read_pos_vel_cur)
      .def("read_pos", &LeapController::read_pos)
      .def("read_vel", &LeapController::read_vel)
      .def("read_cur", &LeapController::read_cur);
}
