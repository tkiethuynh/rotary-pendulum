#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "protocol.h"

int main() {
  // 1. Verify CRC-8 known vector ("123456789" -> 0xF4 for SMBUS poly 0x07 init 0x00)
  const uint8_t vec[] = "123456789";
  assert(rp::crc8(vec, 9) == 0xF4);

  // 2. Verify telemetry frame encoding size and exact bytes
  rp::TelemetryPacket tlm;
  tlm.flags = rp::TLM_FLAG_EPISODE_DONE | rp::TLM_FLAG_HALL_ACTIVE;
  tlm.theta = 1.25f;
  tlm.theta_dot = -3.5f;
  tlm.motor_angle_cdeg = -4525;  // -45.25 deg
  tlm.seq = 42;
  uint8_t tlm_buf[rp::TELEMETRY_FRAME_SIZE];
  rp::encodeTelemetry(tlm, tlm_buf);
  assert(tlm_buf[0] == 0xAA && tlm_buf[1] == 0x55);
  assert(tlm_buf[2] == rp::MSG_TELEMETRY);
  assert(tlm_buf[15] == rp::crc8(&tlm_buf[2], rp::TELEMETRY_FRAME_SIZE - 3));

  // Print hex for Python bit-for-bit parity check
  printf("TLM:");
  for (size_t i = 0; i < rp::TELEMETRY_FRAME_SIZE; ++i) {
    printf("%02x", tlm_buf[i]);
  }
  printf("\n");

  // 3. Verify command parser recovers from garbage & corrupted CRC
  uint8_t cmd_frame[rp::COMMAND_FRAME_SIZE] = {
      0xAA, 0x55, rp::MSG_COMMAND, rp::CMD_FLAG_ENABLE, 0x88, 0x13, 0x07, 0x00};
  // 0x1388 = 5000 -> +0.5 normalized
  cmd_frame[7] = rp::crc8(&cmd_frame[2], rp::COMMAND_FRAME_SIZE - 3);

  rp::CommandStreamParser parser;
  rp::CommandPacket decoded;
  bool got = false;
  const uint8_t noise[] = {0x00, 0xAA, 0xAA, 0x12, 0x55, 0xFF};
  for (size_t i = 0; i < sizeof(noise); ++i) {
    assert(!parser.feed(noise[i], &decoded));
  }
  // Corrupt frame should fail CRC
  uint8_t bad[rp::COMMAND_FRAME_SIZE];
  memcpy(bad, cmd_frame, sizeof(bad));
  bad[4] ^= 0xFF;
  for (size_t i = 0; i < sizeof(bad); ++i) {
    assert(!parser.feed(bad[i], &decoded));
  }
  // Valid frame must decode
  for (size_t i = 0; i < sizeof(cmd_frame); ++i) {
    if (parser.feed(cmd_frame[i], &decoded)) {
      got = true;
    }
  }
  assert(got);
  assert(decoded.flags == rp::CMD_FLAG_ENABLE);
  assert(decoded.speed_cmd == 5000);
  assert(decoded.seq == 7);

  // 4. Verify getTheta continuity and convention (0=down, +-1200=+-pi) over [-4800, 4800]
  const long steps = 1200;
  assert(fabs(rp::getTheta(0, steps)) < 1e-12);
  assert(fabs(rp::getTheta(600, steps) - M_PI * 0.5) < 1e-12);
  assert(fabs(rp::getTheta(-600, steps) + M_PI * 0.5) < 1e-12);
  assert(fabs(rp::getTheta(1200, steps) - M_PI) < 1e-12);
  assert(fabs(rp::getTheta(-1200, steps) - M_PI) < 1e-12);
  assert(fabs(rp::getTheta(2400, steps)) < 1e-12);
  assert(fabs(rp::getTheta(-2400, steps)) < 1e-12);

  double prev = rp::getTheta(-4800, steps);
  for (long c = -4799; c <= 4800; ++c) {
    double cur = rp::getTheta(c, steps);
    assert(cur > -M_PI - 1e-12 && cur <= M_PI + 1e-12);
    double diff = fabs(rp::wrapAngleDiff(cur - prev));
    assert(diff < 0.01);  // ~0.00262 rad per count
    prev = cur;
  }

  // 5. Verify rampSpeed
  assert(fabs(rp::rampSpeed(0.0, 4000.0, 40000.0, 0.01) - 400.0) < 1e-9);
  assert(fabs(rp::rampSpeed(400.0, -4000.0, 40000.0, 0.01) - 0.0) < 1e-9);
  assert(fabs(rp::rampSpeed(3900.0, 4000.0, 40000.0, 0.01) - 4000.0) < 1e-9);

  printf("NATIVE_OK\n");
  return 0;
}
