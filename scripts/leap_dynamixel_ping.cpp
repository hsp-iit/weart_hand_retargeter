#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "dynamixel_sdk.h"

namespace {
constexpr double kProtocolVersion = 2.0;

int parse_int(const char *value, const char *name) {
  char *end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  if (end == value || *end != '\0') {
    std::cerr << "Invalid " << name << ": " << value << "\n";
    std::exit(2);
  }
  return static_cast<int>(parsed);
}
}  // namespace

int main(int argc, char **argv) {
  std::string port =
      "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FT94W0JX-if00-port0";
  int baudrate = 1000000;
  int first_id = 0;
  int last_id = 15;

  if (argc > 1) {
    port = argv[1];
  }
  if (argc > 2) {
    baudrate = parse_int(argv[2], "baudrate");
  }
  if (argc > 3) {
    first_id = parse_int(argv[3], "first_id");
  }
  if (argc > 4) {
    last_id = parse_int(argv[4], "last_id");
  }
  if (first_id < 0 || last_id > 252 || first_id > last_id) {
    std::cerr << "Invalid ID range: " << first_id << ".." << last_id << "\n";
    return 2;
  }

  auto *port_handler = dynamixel::PortHandler::getPortHandler(port.c_str());
  auto *packet_handler =
      dynamixel::PacketHandler::getPacketHandler(kProtocolVersion);

  std::cout << "Opening " << port << " at " << baudrate << " baud\n";
  if (!port_handler->openPort()) {
    std::cerr << "Failed to open port\n";
    return 1;
  }
  if (!port_handler->setBaudRate(baudrate)) {
    std::cerr << "Failed to set baudrate\n";
    port_handler->closePort();
    return 1;
  }

  std::vector<int> found;
  for (int id = first_id; id <= last_id; ++id) {
    uint8_t dxl_error = 0;
    uint16_t model_number = 0;
    int result = packet_handler->ping(
        port_handler,
        static_cast<uint8_t>(id),
        &model_number,
        &dxl_error);

    if (result == COMM_SUCCESS && dxl_error == 0) {
      found.push_back(id);
      std::cout << "ID " << id << " OK, model " << model_number << "\n";
    } else {
      std::cout << "ID " << id << " no reply: "
                << packet_handler->getTxRxResult(result);
      if (dxl_error) {
        std::cout << " / " << packet_handler->getRxPacketError(dxl_error);
      }
      std::cout << "\n";
    }
  }

  port_handler->closePort();
  std::cout << "Found " << found.size() << " motor(s)";
  if (!found.empty()) {
    std::cout << ":";
    for (int id : found) {
      std::cout << " " << id;
    }
  }
  std::cout << "\n";
  return found.empty() ? 3 : 0;
}
