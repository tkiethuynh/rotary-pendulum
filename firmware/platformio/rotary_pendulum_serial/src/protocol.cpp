#include "protocol.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace rp {

namespace {

inline void writeU16LE(uint8_t* dst, uint16_t val) {
  dst[0] = static_cast<uint8_t>(val & 0xFFU);
  dst[1] = static_cast<uint8_t>((val >> 8) & 0xFFU);
}

inline int16_t readI16LE(const uint8_t* src) {
  uint16_t u = static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
  return static_cast<int16_t>(u);
}

inline void writeF32LE(uint8_t* dst, float val) {
  uint32_t bits = 0;
  memcpy(&bits, &val, sizeof(bits));
  dst[0] = static_cast<uint8_t>(bits & 0xFFU);
  dst[1] = static_cast<uint8_t>((bits >> 8) & 0xFFU);
  dst[2] = static_cast<uint8_t>((bits >> 16) & 0xFFU);
  dst[3] = static_cast<uint8_t>((bits >> 24) & 0xFFU);
}

}  // namespace

uint8_t crc8(const uint8_t* data, size_t len) {
  uint8_t crc = 0x00;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (uint8_t bit = 0; bit < 8; ++bit) {
      if ((crc & 0x80U) != 0U) {
        crc = static_cast<uint8_t>((crc << 1) ^ 0x07U);
      } else {
        crc = static_cast<uint8_t>(crc << 1);
      }
    }
  }
  return crc;
}

void encodeTelemetry(const TelemetryPacket& pkt, uint8_t out[TELEMETRY_FRAME_SIZE]) {
  out[0] = SYNC_BYTE_0;
  out[1] = SYNC_BYTE_1;
  out[2] = MSG_TELEMETRY;
  out[3] = pkt.flags;
  writeF32LE(&out[4], pkt.theta);
  writeF32LE(&out[8], pkt.theta_dot);
  writeU16LE(&out[12], static_cast<uint16_t>(pkt.motor_angle_cdeg));
  out[14] = pkt.seq;
  out[15] = crc8(&out[2], TELEMETRY_FRAME_SIZE - 3);
}

bool decodeCommand(const uint8_t buf[COMMAND_FRAME_SIZE], CommandPacket* out) {
  if (buf[0] != SYNC_BYTE_0 || buf[1] != SYNC_BYTE_1 || buf[2] != MSG_COMMAND) {
    return false;
  }
  const uint8_t expected_crc = crc8(&buf[2], COMMAND_FRAME_SIZE - 3);
  if (buf[COMMAND_FRAME_SIZE - 1] != expected_crc) {
    return false;
  }
  if (out != NULL) {
    out->flags = buf[3];
    out->speed_cmd = readI16LE(&buf[4]);
    out->seq = buf[6];
  }
  return true;
}

CommandStreamParser::CommandStreamParser() : state_(WAIT_SYNC_0), index_(0) {
  memset(buf_, 0, sizeof(buf_));
}

void CommandStreamParser::reset() {
  state_ = WAIT_SYNC_0;
  index_ = 0;
}

bool CommandStreamParser::feed(uint8_t byte, CommandPacket* out) {
  switch (state_) {
    case WAIT_SYNC_0:
      if (byte == SYNC_BYTE_0) {
        buf_[0] = byte;
        state_ = WAIT_SYNC_1;
      }
      return false;

    case WAIT_SYNC_1:
      if (byte == SYNC_BYTE_1) {
        buf_[1] = byte;
        index_ = 2;
        state_ = COLLECT_BODY;
      } else if (byte != SYNC_BYTE_0) {
        state_ = WAIT_SYNC_0;
      }
      return false;

    case COLLECT_BODY:
      buf_[index_++] = byte;
      if (index_ == COMMAND_FRAME_SIZE) {
        const bool ok = decodeCommand(buf_, out);
        state_ = WAIT_SYNC_0;
        index_ = 0;
        return ok;
      }
      return false;
  }
  reset();
  return false;
}

double clip(double n, double lower, double upper) {
  if (n < lower) return lower;
  if (n > upper) return upper;
  return n;
}

double wrapAngleDiff(double diff) {
  const double two_pi = 2.0 * M_PI;
  double wrapped = fmod(diff, two_pi);
  if (wrapped > M_PI) {
    wrapped -= two_pi;
  } else if (wrapped <= -M_PI) {
    wrapped += two_pi;
  }
  return wrapped;
}

double getTheta(long encoderPosition, long encoderSteps) {
  if (encoderSteps <= 0) {
    return 0.0;
  }
  const long fullRev = 2L * encoderSteps;
  long wrapped = encoderPosition % fullRev;
  if (wrapped > encoderSteps) {
    wrapped -= fullRev;
  } else if (wrapped <= -encoderSteps) {
    wrapped += fullRev;
  }
  return (static_cast<double>(wrapped) * M_PI) / static_cast<double>(encoderSteps);
}

double rampSpeed(double currentSpeed, double targetSpeed, double maxAccel, double dt) {
  if (maxAccel <= 0.0 || dt <= 0.0) {
    return targetSpeed;
  }
  const double maxDelta = maxAccel * dt;
  const double delta = targetSpeed - currentSpeed;
  if (delta > maxDelta) return currentSpeed + maxDelta;
  if (delta < -maxDelta) return currentSpeed - maxDelta;
  return targetSpeed;
}

}  // namespace rp
