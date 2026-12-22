#pragma once

#include <stddef.h>
#include <stdint.h>

namespace rp {

static const uint8_t SYNC_BYTE_0 = 0xAA;
static const uint8_t SYNC_BYTE_1 = 0x55;
static const uint8_t MSG_TELEMETRY = 0x01;
static const uint8_t MSG_COMMAND = 0x02;

static const size_t TELEMETRY_FRAME_SIZE = 16;
static const size_t COMMAND_FRAME_SIZE = 8;

// Telemetry flags (ESP32 -> PC)
static const uint8_t TLM_FLAG_EPISODE_DONE = 1U << 0;
static const uint8_t TLM_FLAG_HOMING = 1U << 1;
static const uint8_t TLM_FLAG_WATCHDOG = 1U << 2;
static const uint8_t TLM_FLAG_HALL_ACTIVE = 1U << 3;

// Command flags (PC -> ESP32)
static const uint8_t CMD_FLAG_HOME = 1U << 0;
static const uint8_t CMD_FLAG_ENABLE = 1U << 1;
static const uint8_t CMD_FLAG_ZERO_ENCODER = 1U << 2;

static const int16_t SPEED_CMD_SCALE = 10000;

struct TelemetryPacket {
  uint8_t flags;
  float theta;             // rad in (-pi, pi], 0 = hanging down, +-pi = upright
  float theta_dot;         // rad/s
  int16_t motor_angle_cdeg;  // centi-degrees (deg * 100)
  uint8_t seq;
};

struct CommandPacket {
  uint8_t flags;
  int16_t speed_cmd;  // [-10000, 10000] -> [-1.0, 1.0] * maxSpeed
  uint8_t seq;
};

uint8_t crc8(const uint8_t* data, size_t len);

void encodeTelemetry(const TelemetryPacket& pkt, uint8_t out[TELEMETRY_FRAME_SIZE]);
bool decodeCommand(const uint8_t buf[COMMAND_FRAME_SIZE], CommandPacket* out);

class CommandStreamParser {
 public:
  CommandStreamParser();
  void reset();
  bool feed(uint8_t byte, CommandPacket* out);

 private:
  enum State {
    WAIT_SYNC_0,
    WAIT_SYNC_1,
    COLLECT_BODY,
  };

  State state_;
  uint8_t buf_[COMMAND_FRAME_SIZE];
  size_t index_;
};

double clip(double n, double lower, double upper);
double wrapAngleDiff(double diff);
double getTheta(long encoderPosition, long encoderSteps);
double rampSpeed(double currentSpeed, double targetSpeed, double maxAccel, double dt);

}  // namespace rp
