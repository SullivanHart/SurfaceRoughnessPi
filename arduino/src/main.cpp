#include <Arduino.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// -------------------------------
// Configuration
// -------------------------------
#define BUTTON_PIN            4
#define CALIB_SWITCH_PIN      15
#define DEBOUNCE_MS           50
#define SERIAL_BAUD           115200
#define HEARTBEAT_TIMEOUT_MS  7000   // Pi sends HB every 2s; lock out UI if quiet >7s
#define ACK_TIMEOUT_MS        3000   // Safety release if a BTN message is ever dropped
#define FLASH_DURATION_MS     1000   // Duration of "Busy - Wait..." locked-input cue

LiquidCrystal_I2C lcd(0x27, 16, 2);

// -------------------------------
// Deterministic UI State
// -------------------------------
enum UiState {
  UI_WAIT_PI,
  UI_BUSY,
  UI_NO_CALIB,
  UI_READY,
  UI_CALIB_WAIT_OFF
};

UiState       uiState         = UI_WAIT_PI;
bool          piConnected     = false;
unsigned long lastPiMsgMs     = 0;

bool          waitingAck      = false;
unsigned long ackSentMs       = 0;

// Button debounce (pin 4, INPUT_PULLUP: LOW = pressed)
bool          lastBtnReading  = HIGH;
bool          btnStableState  = HIGH;
bool          btnArmed        = false;
unsigned long lastBtnChangeMs = 0;

// Calibration toggle switch debounce (pin 15, INPUT_PULLUP: LOW = ON)
bool          lastSwReading   = HIGH;
bool          swStableState   = HIGH;
unsigned long lastSwChangeMs  = 0;

// LCD shadow buffer (prevents flicker & allows 1s locked-press flashes)
char          baseLine0[17]   = "                ";
char          baseLine1[17]   = "                ";
char          shownLine0[17]  = "";
char          shownLine1[17]  = "";
bool          flashActive     = false;
unsigned long flashUntilMs    = 0;
char          flashLine1[17]  = "                ";

// Non-blocking UART RX buffer
char          rxBuf[128];
size_t        rxLen           = 0;

// -------------------------------
// Helpers
// -------------------------------
static inline int switchLevel() {
  return (swStableState == LOW) ? 1 : 0;
}

static inline bool triggerAllowed() {
  return piConnected && (uiState == UI_READY) && !waitingAck;
}

static void renderLcd(const char* l0, const char* l1) {
  char pad0[17];
  char pad1[17];
  snprintf(pad0, sizeof(pad0), "%-16.16s", l0);
  snprintf(pad1, sizeof(pad1), "%-16.16s", l1);

  if (strncmp(pad0, shownLine0, 16) != 0) {
    lcd.setCursor(0, 0);
    lcd.print(pad0);
    memcpy(shownLine0, pad0, 17);
  }
  if (strncmp(pad1, shownLine1, 16) != 0) {
    lcd.setCursor(0, 1);
    lcd.print(pad1);
    memcpy(shownLine1, pad1, 17);
  }
}

static void setBaseScreen(const char* l0, const char* l1) {
  snprintf(baseLine0, sizeof(baseLine0), "%-16.16s", l0);
  snprintf(baseLine1, sizeof(baseLine1), "%-16.16s", l1);
  flashActive = false;
  renderLcd(baseLine0, baseLine1);
}

static void flashLockedHint(unsigned long now) {
  const char* hint = "Busy - Wait...  ";
  if (uiState == UI_WAIT_PI) {
    hint = "Not Ready Yet!  ";
  } else if (uiState == UI_NO_CALIB) {
    hint = "Flip Calib SW ON";
  } else if (uiState == UI_CALIB_WAIT_OFF) {
    hint = "Flip SW OFF!    ";
  }
  snprintf(flashLine1, sizeof(flashLine1), "%-16.16s", hint);
  flashActive  = true;
  flashUntilMs = now + FLASH_DURATION_MS;
  renderLcd(baseLine0, flashLine1);
}

static void sendHello() {
  Serial.print("HELLO SW=");
  Serial.println(switchLevel());
}

static void sendPong() {
  Serial.print("PONG SW=");
  Serial.println(switchLevel());
}

static void sendSwitch() {
  Serial.print("SW ");
  Serial.println(switchLevel());
}

static String valueAfterKey(const String& msg, const char* key) {
  int start = msg.indexOf(key);
  if (start < 0) return "";
  start += strlen(key);
  int end = msg.indexOf(' ', start);
  if (end < 0) end = msg.length();
  return msg.substring(start, end);
}

static const char* calibOutcomeTitle(const String& code) {
  if (code == "SAVED")    return "Calib Saved!    ";
  if (code == "REJECTED") return "Calib Rejected  ";
  if (code == "TOO_FEW")  return "Too Few Frames  ";
  return "Calib Failed!   ";
}

static const char* calibBadHint(const String& reason) {
  if (reason == "NO_BOARD")    return "Board Not Found ";
  if (reason == "BLURRY")      return "Too Blurry!Hold ";
  if (reason == "FEW_CORNERS") return "Show More Board ";
  if (reason == "LOW_COV")     return "Move Closer/Tilt";
  if (reason == "TIMEOUT")     return "Cam Timeout!    ";
  if (reason == "GRAB_ERR")    return "Grab Err! Retry ";
  return "Adjust & Retry  ";
}

static const char* scanErrTitle(const String& code) {
  if (code == "NO_SURFACE")    return "No Surface Found";
  if (code == "INCOMPLETE")    return "Scan Incomplete ";
  if (code == "CAM_ERR")       return "Camera Error!   ";
  if (code == "PROJ_ERR")      return "Projector Error ";
  if (code == "ROUGHNESS_ERR") return "Analysis Failed ";
  return "Scan Failed!    ";
}

static void showResult(const String& msg) {
  String sa    = valueAfterKey(msg, "SA=");
  String sq    = valueAfterKey(msg, "SQ=");
  String svr   = valueAfterKey(msg, "SVR=");
  String noise = valueAfterKey(msg, "NF=");
  if (noise.length() == 0) {
    noise = valueAfterKey(msg, "NOISE=");
  }

  char l0[17];
  char l1[17];
  snprintf(l0, sizeof(l0), "Sa%s Sq%s", sa.c_str(), sq.c_str());
  if (noise.length() > 0 && noise != "0.0") {
    snprintf(l1, sizeof(l1), "Svr%s NF%s", svr.c_str(), noise.c_str());
  } else {
    snprintf(l1, sizeof(l1), "Svr%s um", svr.c_str());
  }
  uiState = UI_READY;
  setBaseScreen(l0, l1);
}

// -------------------------------
// Authoritative Pi Message Handler
// -------------------------------
static void handlePiMessage(const String& raw, unsigned long now) {
  String msg = raw;
  msg.trim();
  if (msg.length() == 0) return;

  piConnected = true;
  lastPiMsgMs = now;

  if (msg == "PING") {
    sendHello();
    return;
  }

  if (msg == "HB") {
    sendPong();
    return;
  }

  if (!msg.startsWith("ST ")) {
    return;
  }

  // Every authoritative ST message clears any pending trigger ack
  waitingAck = false;
  btnArmed   = false;

  String body = msg.substring(3);

  if (body == "BOOT_INIT") {
    uiState = UI_BUSY;
    setBaseScreen("Initializing HW ", "Please wait...  ");

  } else if (body == "WAIT_CAM") {
    uiState = UI_BUSY;
    setBaseScreen("Cameras Missing ", "Check USB Cables");

  } else if (body == "WAIT_PROJ") {
    uiState = UI_BUSY;
    setBaseScreen("Projector Off   ", "Check DLP Power ");

  } else if (body == "NO_CALIB") {
    uiState = UI_NO_CALIB;
    setBaseScreen("No Calibration  ", "Flip Calib SW ON");

  } else if (body == "SCAN_READY") {
    uiState = UI_READY;
    setBaseScreen("Ready to Scan   ", "Press to Trigger");

  } else if (body == "SCAN_SETTLE") {
    uiState = UI_BUSY;
    setBaseScreen("Hold Still...   ", "Starting Scan   ");

  } else if (body.startsWith("SCAN_CAP ")) {
    uiState = UI_BUSY;
    String prog = body.substring(9);
    char l0[17];
    snprintf(l0, sizeof(l0), "Scanning %s", prog.c_str());
    setBaseScreen(l0, "Hold Still!     ");

  } else if (body == "SCAN_RECON") {
    uiState = UI_BUSY;
    setBaseScreen("Reconstructing  ", "Please wait...  ");

  } else if (body == "SCAN_ANALYZE") {
    uiState = UI_BUSY;
    setBaseScreen("Analyzing Svr   ", "Please wait...  ");

  } else if (body.startsWith("RESULT ")) {
    showResult(body);

  } else if (body.startsWith("SCAN_ERR ")) {
    uiState = UI_READY;
    String code = body.substring(9);
    setBaseScreen(scanErrTitle(code), "Press to Retry  ");

  } else if (body == "CALIB_INIT") {
    uiState = UI_BUSY;
    setBaseScreen("Entering Calib  ", "Please wait...  ");

  } else if (body.startsWith("CALIB_READY ")) {
    // Format: CALIB_READY <n>/<max> <min>
    uiState = UI_READY;
    String rest  = body.substring(12);
    int sp       = rest.indexOf(' ');
    String frac  = (sp > 0) ? rest.substring(0, sp) : rest;
    int minReq   = (sp > 0) ? rest.substring(sp + 1).toInt() : 10;
    int slash    = frac.indexOf('/');
    int cur      = (slash > 0) ? frac.substring(0, slash).toInt() : 0;
    int maxF     = (slash > 0) ? frac.substring(slash + 1).toInt() : 20;

    char l0[17];
    if (cur == 0) {
      snprintf(l0, sizeof(l0), "Calib %2d/%-2d     ", cur, maxF);
      setBaseScreen(l0, "Aim Board+Press ");
    } else if (cur < minReq) {
      snprintf(l0, sizeof(l0), "Calib %2d/%-2d  OK ", cur, maxF);
      setBaseScreen(l0, "Tilt & Press    ");
    } else {
      snprintf(l0, sizeof(l0), "Calib %2d/%-2d  OK ", cur, maxF);
      setBaseScreen(l0, "Press / SW=Save ");
    }

  } else if (body.startsWith("CALIB_CAP ")) {
    uiState = UI_BUSY;
    String frac = body.substring(10);
    char l0[17];
    snprintf(l0, sizeof(l0), "Capturing %s", frac.c_str());
    setBaseScreen(l0, "Hold Board Still");

  } else if (body.startsWith("CALIB_BAD ")) {
    // Format: CALIB_BAD <n>/<max> <REASON>
    uiState = UI_READY;
    String rest   = body.substring(10);
    int sp        = rest.indexOf(' ');
    String frac   = (sp > 0) ? rest.substring(0, sp) : rest;
    String reason = (sp > 0) ? rest.substring(sp + 1) : "";
    char l0[17];
    snprintf(l0, sizeof(l0), "Calib %s BAD", frac.c_str());
    setBaseScreen(l0, calibBadHint(reason));

  } else if (body == "CALIB_COMPUTE") {
    uiState = UI_BUSY;
    setBaseScreen("Computing Calib ", "Please wait...  ");

  } else if (body.startsWith("CALIB_WAIT_OFF ")) {
    uiState = UI_CALIB_WAIT_OFF;
    String status = body.substring(15);
    setBaseScreen(calibOutcomeTitle(status), "Flip SW OFF->Scn");

  } else if (body.startsWith("CALIB_DONE_MSG ")) {
    uiState = UI_BUSY;
    String status = body.substring(15);
    setBaseScreen(calibOutcomeTitle(status), "Returning->Scan ");

  } else if (body == "RESTARTING") {
    uiState = UI_BUSY;
    setBaseScreen("Restarting Pi   ", "Please wait...  ");
  }
}

static void pollSerial(unsigned long now) {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      rxBuf[rxLen] = '\0';
      if (rxLen > 0) {
        handlePiMessage(String(rxBuf), now);
      }
      rxLen = 0;
    } else if (rxLen < sizeof(rxBuf) - 1) {
      rxBuf[rxLen++] = c;
    } else {
      // Overflow guard: discard overly long line
      rxLen = 0;
    }
  }
}

// -------------------------------
// Setup
// -------------------------------
void setup() {
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(CALIB_SWITCH_PIN, INPUT_PULLUP);

  swStableState  = digitalRead(CALIB_SWITCH_PIN);
  lastSwReading  = swStableState;
  btnStableState = digitalRead(BUTTON_PIN);
  lastBtnReading = btnStableState;

  Serial.begin(SERIAL_BAUD);
  lcd.init();
  lcd.backlight();
  lcd.clear();

  uiState = UI_WAIT_PI;
  setBaseScreen("Starting System ", "Please wait...  ");

  // Announce initial switch level immediately in case Pi is already listening
  sendHello();
}

// -------------------------------
// Main Loop (100% non-blocking)
// -------------------------------
void loop() {
  unsigned long now = millis();

  // 1. Poll Pi serial messages (non-blocking)
  pollSerial(now);

  // 2. Pi heartbeat watchdog — lock UI if Pi disappears
  if (piConnected && (now - lastPiMsgMs > HEARTBEAT_TIMEOUT_MS)) {
    piConnected = false;
    waitingAck  = false;
    btnArmed    = false;
    uiState     = UI_WAIT_PI;
    setBaseScreen("Pi Offline      ", "Waiting for Pi..");
  }

  // 3. Safety release if a BTN ack was ever lost
  if (waitingAck && (now - ackSentMs > ACK_TIMEOUT_MS)) {
    waitingAck = false;
  }

  // 4. Restore base line 1 after locked-input flash expires
  if (flashActive && (long)(now - flashUntilMs) >= 0) {
    flashActive = false;
    renderLcd(baseLine0, baseLine1);
  }

  // 5. Calibration toggle switch (level-driven, debounced)
  bool swReading = digitalRead(CALIB_SWITCH_PIN);
  if (swReading != lastSwReading) {
    lastSwChangeMs = now;
    lastSwReading  = swReading;
  }
  if ((now - lastSwChangeMs >= DEBOUNCE_MS) && (swReading != swStableState)) {
    swStableState = swReading;
    if (piConnected) {
      sendSwitch();
    }
  }

  // 6. Trigger button (strictly gated by Pi authoritative state)
  bool btnReading = digitalRead(BUTTON_PIN);
  if (btnReading != lastBtnReading) {
    lastBtnChangeMs = now;
    lastBtnReading  = btnReading;
  }
  if ((now - lastBtnChangeMs >= DEBOUNCE_MS) && (btnReading != btnStableState)) {
    btnStableState = btnReading;
    if (btnStableState == LOW) {
      // Press edge
      if (triggerAllowed()) {
        btnArmed = true;
      } else {
        btnArmed = false;
        flashLockedHint(now);
      }
    } else {
      // Release edge
      if (btnArmed && triggerAllowed()) {
        btnArmed   = false;
        waitingAck = true;
        ackSentMs  = now;
        Serial.println("BTN");
      } else {
        btnArmed = false;
      }
    }
  }
}
