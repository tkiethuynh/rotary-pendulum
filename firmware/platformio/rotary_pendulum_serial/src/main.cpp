#include <Arduino.h>
#include <ESP32Encoder.h>
#include <math.h>

#include "protocol.h"
#include "utils.h"

// Sensor and stepper pins (per board target)
#if defined(CONFIG_IDF_TARGET_ESP32S3)
#define ENCODER_A 14
#define ENCODER_B 1
#define HALL_SENSOR 2
#define STEP_PIN 41
#define DIR_PIN 42
#define ENABLE_PIN 21
#define ENCODER_PIN_MODE INPUT
#define STEP_BIT1 (1UL << (STEP_PIN - 32))
#define DIR_BIT1 (1UL << (DIR_PIN - 32))
#define HALL_BIT (1UL << HALL_SENSOR)
#else
#define ENCODER_A 14
#define ENCODER_B 27
#define HALL_SENSOR 26
#define STEP_PIN 18
#define DIR_PIN 19
#define ENABLE_PIN 23
#define ENCODER_PIN_MODE INPUT_PULLUP
#define STEP_BIT (1ULL << STEP_PIN)
#define DIR_BIT (1ULL << DIR_PIN)
#define HALL_BIT (1ULL << HALL_SENSOR)
#endif

static inline void IRAM_ATTR writeStepHigh() {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
  GPIO.out1_w1ts.val = STEP_BIT1;
#else
  GPIO.out_w1ts = STEP_BIT;
#endif
}

static inline void IRAM_ATTR writeStepLow() {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
  GPIO.out1_w1tc.val = STEP_BIT1;
#else
  GPIO.out_w1tc = STEP_BIT;
#endif
}

static inline bool IRAM_ATTR readStepHigh() {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
  return (GPIO.out1.val & STEP_BIT1) != 0;
#else
  return (GPIO.out & STEP_BIT) != 0;
#endif
}

static inline void IRAM_ATTR writeDir(bool high) {
#if defined(CONFIG_IDF_TARGET_ESP32S3)
  if (high) {
    GPIO.out1_w1ts.val = DIR_BIT1;
  } else {
    GPIO.out1_w1tc.val = DIR_BIT1;
  }
#else
  if (high) {
    GPIO.out_w1ts = DIR_BIT;
  } else {
    GPIO.out_w1tc = DIR_BIT;
  }
#endif
}

// Hardware constants
static const long ENCODER_STEPS_PER_HALF_REV = 1200;  // 600 PPR * 4x quadrature / 2
static const int STEPS_PER_REV = 3200;                // 1/16 microstepping
static const double DEGREES_PER_STEP = 360.0 / static_cast<double>(STEPS_PER_REV);
static const double MAX_SPEED_STEPS_PER_SEC = 4000.0;       // ~7.854 rad/s
static const double MAX_ACCEL_STEPS_PER_SEC2 = 40000.0;     // ~78.54 rad/s^2
static const double HOMING_SPEED_STEPS_PER_SEC = 2000.0;
static const double RANGE_ANGLE_DEG = 300.0;  // +-150 deg matching Python motor_angle_limit_deg
static const double MAX_THETA_DOT_RAD_S = 25.0;
static const unsigned long CONTROL_PERIOD_US = 4000;  // 250 Hz fixed tick
static const unsigned long WATCHDOG_TIMEOUT_MS = 150;
static const uint32_t SERIAL_BAUDRATE = 921600;
static const int HALL_DEBOUNCE_TICKS = 5;

ESP32Encoder encoder(true, NULL, NULL);
hw_timer_t* timer = NULL;
portMUX_TYPE timerMux = portMUX_INITIALIZER_UNLOCKED;

// Shared ISR / loop state (always accessed under timerMux)
volatile double currentAngleDeg = 0.0;
volatile double signedSpeed = 0.0;
volatile double targetSignedSpeed = 0.0;
volatile bool dir = false;  // false = CCW, true = CW
volatile long stepCount = 0;
volatile bool homing = false;
volatile bool episodeDone = false;
volatile bool watchdogTriggered = false;
volatile int hallSensorDebounce = 0;
volatile bool hallSensorCentering = false;

// Loop-only state
rp::CommandStreamParser parser;
uint8_t telemetrySeq = 0;
double oldTheta = 0.0;
unsigned long lastTickUs = 0;
unsigned long lastCommandMs = 0;
bool motorEnabled = true;

// ---- ISR-safe lock-free helpers (caller MUST hold timerMux) ----

static inline void IRAM_ATTR setDirectionUnsafe(bool direction) {
  dir = direction;
  writeDir(direction);
}

static inline void IRAM_ATTR setStepRateUnsafe(double newSignedSpeed) {
  const double absSpeed = fabs(newSignedSpeed);
  if (absSpeed < 1.0) {
    signedSpeed = 0.0;
    timerAlarmDisable(timer);
    writeStepLow();
    return;
  }

  signedSpeed = rp::clip(newSignedSpeed, -MAX_SPEED_STEPS_PER_SEC, MAX_SPEED_STEPS_PER_SEC);
  setDirectionUnsafe(signedSpeed > 0.0);

  // Timer ticks at 1 MHz (prescaler 80 on 80 MHz APB clock).
  // onTimer() toggles STEP_PIN once per interrupt, so two interrupts = one full step:
  // half-period_us = 500000 / steps_per_sec.
  uint64_t halfPeriodUs = static_cast<uint64_t>(500000.0 / fabs(signedSpeed));
  if (halfPeriodUs < 20) {
    halfPeriodUs = 20;
  }
  timerAlarmWrite(timer, halfPeriodUs, true);
  timerAlarmEnable(timer);
}

static inline void IRAM_ATTR zeroPositionUnsafe() {
  stepCount = 0;
  currentAngleDeg = 0.0;
}

static inline void IRAM_ATTR startHomingUnsafe() {
  if (fabs(currentAngleDeg) < DEGREES_PER_STEP) {
    homing = false;
    episodeDone = false;
    hallSensorCentering = false;
    hallSensorDebounce = 0;
    targetSignedSpeed = 0.0;
    zeroPositionUnsafe();
    setStepRateUnsafe(0.0);
    return;
  }
  homing = true;
  hallSensorCentering = false;
  hallSensorDebounce = 0;
  const double homeVel = (currentAngleDeg > 0.0) ? -HOMING_SPEED_STEPS_PER_SEC : HOMING_SPEED_STEPS_PER_SEC;
  targetSignedSpeed = homeVel;
  setStepRateUnsafe(homeVel);
}

// ---- Public thread-safe wrappers ----

static void zeroPosition() {
  portENTER_CRITICAL(&timerMux);
  zeroPositionUnsafe();
  portEXIT_CRITICAL(&timerMux);
}

// ---- Timer ISR ----

void IRAM_ATTR onTimer() {
  portENTER_CRITICAL_ISR(&timerMux);

  if (fabs(signedSpeed) < 1.0) {
    portEXIT_CRITICAL_ISR(&timerMux);
    return;
  }

  // Toggle STEP pin
  const bool risingEdge = !readStepHigh();
  if (risingEdge) {
    writeStepHigh();
  } else {
    writeStepLow();
  }

  if (risingEdge) {
    stepCount += dir ? 1L : -1L;
    currentAngleDeg = static_cast<double>(stepCount) * DEGREES_PER_STEP;

    const bool hallActive = ((GPIO.in & HALL_BIT) != 0);
    if (!homing) {
      if (fabs(currentAngleDeg) >= RANGE_ANGLE_DEG * 0.5) {
        episodeDone = true;
        startHomingUnsafe();
      }
    } else {
      // Zero position strictly during homing completion.
      if (hallActive && !hallSensorCentering) {
        hallSensorCentering = true;
        hallSensorDebounce = 0;
      } else if (hallActive && hallSensorCentering) {
        hallSensorDebounce++;
      } else if (!hallActive && hallSensorCentering && hallSensorDebounce > HALL_DEBOUNCE_TICKS) {
        hallSensorCentering = false;
        hallSensorDebounce = 0;
        homing = false;
        episodeDone = false;
        targetSignedSpeed = 0.0;
        zeroPositionUnsafe();
        setStepRateUnsafe(0.0);
      }
    }
  }

  portEXIT_CRITICAL_ISR(&timerMux);
}

static void handleCommand(const rp::CommandPacket& cmd) {
  lastCommandMs = millis();

  const bool enable = (cmd.flags & rp::CMD_FLAG_ENABLE) != 0;
  motorEnabled = enable;
  digitalWrite(ENABLE_PIN, enable ? LOW : HIGH);  // Active-LOW enable

  if ((cmd.flags & rp::CMD_FLAG_ZERO_ENCODER) != 0) {
    encoder.clearCount();
    oldTheta = 0.0;
    zeroPosition();
  }

  portENTER_CRITICAL(&timerMux);
  watchdogTriggered = false;
  portEXIT_CRITICAL(&timerMux);

  if ((cmd.flags & rp::CMD_FLAG_HOME) != 0) {
    portENTER_CRITICAL(&timerMux);
    episodeDone = true;
    startHomingUnsafe();
    portEXIT_CRITICAL(&timerMux);
    return;
  }

  if (!enable) {
    portENTER_CRITICAL(&timerMux);
    targetSignedSpeed = 0.0;
    setStepRateUnsafe(0.0);
    portEXIT_CRITICAL(&timerMux);
    return;
  }

  portENTER_CRITICAL(&timerMux);
  const bool busyHoming = homing;
  portEXIT_CRITICAL(&timerMux);

  if (!busyHoming) {
    const double normalized = rp::clip(
        static_cast<double>(cmd.speed_cmd) / static_cast<double>(rp::SPEED_CMD_SCALE), -1.0, 1.0);
    portENTER_CRITICAL(&timerMux);
    targetSignedSpeed = normalized * MAX_SPEED_STEPS_PER_SEC;
    episodeDone = false;
    portEXIT_CRITICAL(&timerMux);
  }
}

static void sendTelemetry(double theta, double thetaDot, double motorAngleDeg, uint8_t flags) {
  rp::TelemetryPacket pkt;
  pkt.flags = flags;
  pkt.theta = static_cast<float>(theta);
  pkt.theta_dot = static_cast<float>(thetaDot);
  const double cdeg = rp::clip(motorAngleDeg * 100.0, -32767.0, 32767.0);
  pkt.motor_angle_cdeg = static_cast<int16_t>(lround(cdeg));
  pkt.seq = telemetrySeq++;

  uint8_t frame[rp::TELEMETRY_FRAME_SIZE];
  rp::encodeTelemetry(pkt, frame);
  Serial.write(frame, sizeof(frame));
}

void setup() {
  pinMode(ENCODER_A, ENCODER_PIN_MODE);
  pinMode(ENCODER_B, ENCODER_PIN_MODE);
  pinMode(HALL_SENSOR, INPUT);
  pinMode(ENABLE_PIN, OUTPUT);
  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  digitalWrite(STEP_PIN, LOW);
  digitalWrite(DIR_PIN, LOW);
  digitalWrite(ENABLE_PIN, LOW);  // Active-LOW enable

#if defined(CONFIG_IDF_TARGET_ESP32S3)
  ESP32Encoder::useInternalWeakPullResistors = puType::NONE;
#endif
  ESP32Encoder::isrServiceCpuCore = 1;
  encoder.attachFullQuad(ENCODER_A, ENCODER_B);
  encoder.clearCount();
  encoder.setFilter(1023);

  Serial.begin(SERIAL_BAUDRATE);
  Serial.setTimeout(0);

  timer = timerBegin(0, 80, true);  // 80 MHz / 80 = 1 MHz tick
  timerAttachInterrupt(timer, &onTimer, true);
  timerAlarmDisable(timer);

  oldTheta = rp::getTheta(encoder.getCount(), ENCODER_STEPS_PER_HALF_REV);
  lastTickUs = micros();
  lastCommandMs = millis();
}

void loop() {
  // Non-blocking drain of incoming binary command frames
  rp::CommandPacket cmd;
  while (Serial.available() > 0) {
    const int raw = Serial.read();
    if (raw >= 0 && parser.feed(static_cast<uint8_t>(raw), &cmd)) {
      handleCommand(cmd);
    }
  }

  const unsigned long nowUs = micros();
  const unsigned long elapsedUs = nowUs - lastTickUs;
  if (elapsedUs < CONTROL_PERIOD_US) {
    return;
  }
  const double dt = static_cast<double>(elapsedUs) * 1e-6;
  lastTickUs = nowUs;

  const unsigned long nowMs = millis();

  // Host-disconnect watchdog & trapezoidal stepper acceleration ramp
  portENTER_CRITICAL(&timerMux);
  if (!homing && motorEnabled && (nowMs - lastCommandMs > WATCHDOG_TIMEOUT_MS)) {
    watchdogTriggered = true;
    targetSignedSpeed = 0.0;
  }
  if (!homing) {
    const double ramped = rp::rampSpeed(signedSpeed, targetSignedSpeed, MAX_ACCEL_STEPS_PER_SEC2, dt);
    setStepRateUnsafe(ramped);
  }
  const double angleSnapshot = currentAngleDeg;
  const bool doneSnapshot = episodeDone;
  const bool homingSnapshot = homing;
  const bool wdSnapshot = watchdogTriggered;
  portEXIT_CRITICAL(&timerMux);

  const long count = encoder.getCount();
  const double theta = rp::getTheta(count, ENCODER_STEPS_PER_HALF_REV);
  const double dTheta = rp::wrapAngleDiff(theta - oldTheta);
  const double thetaDot = rp::clip(dTheta / dt, -MAX_THETA_DOT_RAD_S, MAX_THETA_DOT_RAD_S);
  oldTheta = theta;

  uint8_t flags = 0;
  if (doneSnapshot) flags |= rp::TLM_FLAG_EPISODE_DONE;
  if (homingSnapshot) flags |= rp::TLM_FLAG_HOMING;
  if (wdSnapshot) flags |= rp::TLM_FLAG_WATCHDOG;
  if (digitalRead(HALL_SENSOR) == HIGH) flags |= rp::TLM_FLAG_HALL_ACTIVE;

  sendTelemetry(theta, thetaDot, angleSnapshot, flags);
}
