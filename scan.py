from pypylon import pylon
import serial
from serial.threaded import LineReader, ReaderThread
import cv2
import numpy as np
import time
from pathlib import Path
import sys
import argparse
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import RPi.GPIO as GPIO

BASE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = BASE_DIR / "tools"
CONFIG_DIR = BASE_DIR / "config"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

sys.path.insert(0, str(BASE_DIR / "projector"))
sys.path.insert(0, str(TOOLS_DIR / "runtime"))
import projector as proj
import reconstruct_phase_stereo as phase_recon


def project_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    return BASE_DIR / path


parser = argparse.ArgumentParser()
parser.add_argument("--brightness", type=int, default=34, metavar="0-255")
parser.add_argument("--exposure", type=int, default=150, metavar="US")
parser.add_argument("--min-mod", type=float, default=1.2,
                    help="Minimum phase modulation threshold for phase reconstruction (default: 1.2)")
parser.add_argument("--min-contrast", type=float, default=2.0,
                    help="Minimum white-black intensity contrast for phase reconstruction (default: 2.0)")
parser.add_argument("--proj-pattern-ms", type=int, default=150,
                    help="Projector display exposure per pattern in milliseconds (default: 150ms -> 2.9s scan)")
parser.add_argument("--patterns", type=int, default=40, help="Number of scan patterns to capture")
parser.add_argument("--out-dir", default="data/captures/latest", help="Directory to write captured left/ and right/ images")
parser.add_argument("--calib", default="config/calibration.npz")
parser.add_argument("--recon-out", default="output/pointclouds/latest.ply")
parser.add_argument("--proj-width", type=int, default=456)
parser.add_argument("--proj-height", type=int, default=570)
parser.add_argument("--flash-proj-width", type=int, default=456,
                    help="Effective projector width used when generating the flashed pattern set")
parser.add_argument("--flash-proj-height", type=int, default=570,
                    help="Effective projector height used when generating the flashed pattern set")
parser.add_argument("--white-thresh", type=int, default=1)
parser.add_argument("--black-thresh", type=int, default=1)
parser.add_argument("--min-disparity", type=float, default=0.1)
parser.add_argument("--max-disparity", type=float, default=2500.0)
parser.add_argument("--min-component-area", type=int, default=1000,
                    help="Reject connected mask components smaller than this (0 disables)")
parser.add_argument("--median-filter", type=int, default=5,
                    help="Odd kernel size for disparity outlier filtering (0 disables; keep 0 for tilted surfaces)")
parser.add_argument("--max-median-diff", type=float, default=1.5,
                    help="Reject pixels whose disparity differs from local median by more than this")
parser.add_argument("--disparity-filter", choices=("bilateral", "median", "none"), default="median",
                    help="Sub-pixel disparity edge-preserving smoothing filter to lower point cloud noise floor (default: median)")
parser.add_argument("--disparity-filter-radius", type=int, default=3,
                    help="Diameter of pixel neighborhood for disparity smoothing (default: 3)")
parser.add_argument("--disparity-filter-sigma-color", type=float, default=0.30,
                    help="Filter sigma in disparity space in pixels (default: 0.30 px)")
parser.add_argument("--disparity-filter-sigma-space", type=float, default=1.5,
                    help="Filter sigma in coordinate space in pixels (default: 1.5 px)")
parser.add_argument("--burst-count", type=int, default=1,
                    help="Number of pattern bursts to average temporally for noise reduction (default: 1)")
parser.add_argument("--settle-delay", type=float, default=1.5,
                    help="Seconds to wait after trigger to let mechanical vibration settle before burst")
parser.add_argument("--plane-filter-mm", type=float, default=2.0,
                    help="Keep points within this distance of a robust fitted plane in 3D (0 disables)")
parser.add_argument("--roughness-out-ply", default="output/pointclouds/latest_roughness.ply",
                    help="Path to write colorized roughness PLY")
parser.add_argument("--save-captures", action="store_true",
                    help="Save the 40 raw capture PNGs to disk (off by default for fast field scans)")
parser.add_argument("--no-save-ply", action="store_true",
                    help="Skip writing output/pointclouds/latest.ply")
parser.add_argument("--save-grid", action="store_true",
                    help="Save output/roughness/latest_grid.npz (off by default unless --save-overlay/--render-preview)")
parser.add_argument("--save-overlay", action="store_true",
                    help="Generate colorized latest_roughness.ply overlay in background (off by default for field use)")
parser.add_argument("--render-preview", action="store_true",
                    help="Render 2D presentation PNG preview image via ply_to_png (disabled by default to allow immediate re-scanning)")
parser.add_argument("--preview-out", default="output/pointclouds/latest_preview.png",
                    help="Path to write live 2D preview image if --render-preview is enabled")
parser.add_argument("--no-zero-disparity-rectify", action="store_true")
parser.add_argument("--verify", nargs="?", const="A4", default=None,
                    help="Automatically run verification comparison against reference SCRATA sample (e.g. A1, A2, A3, A4; default: A4 if flag provided without value)")
parser.add_argument("--no-postprocess", action="store_true",
                    help="Only capture images; skip reconstruction and roughness analysis")
parser.add_argument("--roughness-grid-mm", type=float, default=0.20)
parser.add_argument("--roughness-short-cutoff-mm", type=float, default=1.0)
parser.add_argument("--roughness-long-cutoff-mm", type=float, default=25.0)
parser.add_argument("--roughness-save-grid", default="output/roughness/latest_grid.npz")
parser.add_argument("--roughness-metrics-out", default="output/roughness/latest_metrics.json")
parser.add_argument("--inter-pattern-delay", type=float, default=0.02,
                    help="Seconds to wait after each triggered pattern capture")
parser.add_argument("--debug-reconstruction", action="store_true",
                    help="Write reconstruction debug images and bit contrast diagnostics")
parser.add_argument("--legacy16", action="store_true", help="Use the old 16-pattern sinusoidal projector sequence")
parser.add_argument("--recon-mode", choices=("phase", "gray"), default="phase",
                    help="Reconstruction method: 'phase' for subpixel phase-stereo (<10 um noise), or 'gray' for legacy Gray-code")
parser.add_argument("--phase-period", type=int, default=16, help="Fringe period for phase reconstruction (default: 16)")
parser.add_argument("--phase-steps", type=int, default=8, help="Phase shift steps (default: 8)")
parser.add_argument("--gray-bits", type=int, default=5, help="Coarse Gray-code bits (default: 5)")
parser.add_argument("--squares-x", type=int, default=10,
                    help="ChArUco board squares along X (default: 10)")
parser.add_argument("--squares-y", type=int, default=7,
                    help="ChArUco board squares along Y (default: 7)")
parser.add_argument("--square-size-mm", type=float, default=10.0,
                    help="ChArUco square size in mm (default: 10.0)")
parser.add_argument("--marker-size-mm", type=float, default=7.0,
                    help="ChArUco ArUco marker size in mm (default: 7.0)")
parser.add_argument("--calib-exposure", type=int, default=250, metavar="US",
                    help="Camera exposure in microseconds during calibration (default: 250)")
parser.add_argument("--calib-min-corners", type=int, default=40,
                    help="Minimum common ChArUco corners required per calibration frame (default: 40)")
parser.add_argument("--calib-min-sharpness", type=float, default=100.0,
                    help="Minimum board ROI Laplacian sharpness in both cameras (default: 100.0)")
parser.add_argument("--calib-min-coverage-x", type=float, default=0.55,
                    help="Minimum fraction of ChArUco board width covered by common corners (default: 0.55)")
parser.add_argument("--calib-min-coverage-y", type=float, default=0.55,
                    help="Minimum fraction of ChArUco board height covered by common corners (default: 0.55)")
parser.add_argument("--calib-min-frames", type=int, default=10)
parser.add_argument("--calib-max-frames", type=int, default=20)
parser.add_argument("--serial-port", default="/dev/ttyUSB0")
parser.add_argument("--device-retry-sec", type=float, default=3.0)
parser.add_argument("--max-calib-rms", type=float, default=2.0,
                    help="Reject new calibration if stereo RMS is above this")
parser.add_argument("--max-calib-y-error", type=float, default=1.0,
                    help="Reject new calibration if mean rectified Y error is above this")
parser.add_argument("--min-baseline-mm", type=float, default=20.0)
parser.add_argument("--max-baseline-mm", type=float, default=200.0)
args = parser.parse_args()

# -------------------------------
# Configuration
# -------------------------------
CAPTURE_ROOT = project_path(args.out_dir)
CAPTURE_DIR_LEFT = CAPTURE_ROOT / "left"
CAPTURE_DIR_RIGHT = CAPTURE_ROOT / "right"

CALIB_DIR_LEFT = DATA_DIR / "calibration" / "left"
CALIB_DIR_RIGHT = DATA_DIR / "calibration" / "right"
CALIB_DEBUG_DIR = DATA_DIR / "calibration" / "debug"
CALIB_OUT = project_path(args.calib)

CHARUCO_SQUARES_X = args.squares_x
CHARUCO_SQUARES_Y = args.squares_y
SQUARE_SIZE_MM = args.square_size_mm
MARKER_SIZE_MM = args.marker_size_mm
MIN_CALIB_FRAMES = args.calib_min_frames
MAX_CALIB_FRAMES = args.calib_max_frames

CHARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
CHARUCO_BOARD = cv2.aruco.CharucoBoard(
    (CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
    SQUARE_SIZE_MM,
    MARKER_SIZE_MM,
    CHARUCO_DICT,
)
CHARUCO_DETECTOR = cv2.aruco.CharucoDetector(CHARUCO_BOARD)
CHARUCO_BOARD_POINTS = CHARUCO_BOARD.getChessboardCorners()
CHARUCO_BOARD_WIDTH_MM = (CHARUCO_SQUARES_X - 1) * SQUARE_SIZE_MM
CHARUCO_BOARD_HEIGHT_MM = (CHARUCO_SQUARES_Y - 1) * SQUARE_SIZE_MM

SERIAL_PORT = args.serial_port
SERIAL_BAUD = 115200

PROJECTOR_TRIGGER_PIN = 17

# Updated timing settings
PULSE_US = 100                 # short clean trigger pulse
INTER_PATTERN_DELAY_S = args.inter_pattern_delay   # allow projector pattern settle
FRAME_TIMEOUT_MS = 3000        # scan captures: 3s (17 patterns, tight timing)
CALIB_FRAME_TIMEOUT_MS = 1000  # calibration captures: 1s (single frame, allows fast CALIBRATE processing)
LINE_LOW_TIMEOUT_S = 1.0

CAPTURE_DIR_LEFT.mkdir(parents=True, exist_ok=True)
CAPTURE_DIR_RIGHT.mkdir(parents=True, exist_ok=True)
CALIB_DIR_LEFT.mkdir(parents=True, exist_ok=True)
CALIB_DIR_RIGHT.mkdir(parents=True, exist_ok=True)
CALIB_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
CALIB_OUT.parent.mkdir(parents=True, exist_ok=True)

camera_left = None
camera_right = None
converter_left = None
converter_right = None
ser = None
thread = None

# -------------------------------
# Deterministic UI State Machine
# -------------------------------
class ScannerState(Enum):
    BOOT_INIT = "BOOT_INIT"
    WAIT_CAM = "WAIT_CAM"
    WAIT_PROJ = "WAIT_PROJ"
    NO_CALIB = "NO_CALIB"
    SCAN_READY = "SCAN_READY"
    SCAN_SETTLE = "SCAN_SETTLE"
    SCAN_CAP = "SCAN_CAP"
    SCAN_RECON = "SCAN_RECON"
    SCAN_ANALYZE = "SCAN_ANALYZE"
    SCAN_RESULT = "SCAN_RESULT"
    SCAN_ERR = "SCAN_ERR"
    CALIB_INIT = "CALIB_INIT"
    CALIB_READY = "CALIB_READY"
    CALIB_CAP = "CALIB_CAP"
    CALIB_COMPUTE = "CALIB_COMPUTE"
    CALIB_WAIT_OFF = "CALIB_WAIT_OFF"
    RESTARTING = "RESTARTING"


INPUT_READY_STATES = frozenset({
    ScannerState.SCAN_READY,
    ScannerState.SCAN_RESULT,
    ScannerState.SCAN_ERR,
    ScannerState.CALIB_READY,
})

HEARTBEAT_INTERVAL_S = 2.0

serial_lock = threading.Lock()
state_lock = threading.Lock()
fsm_wakeup = threading.Event()
esp_hello_event = threading.Event()
trigger_event = threading.Event()
heartbeat_stop = threading.Event()
heartbeat_thread = None

current_state = ScannerState.BOOT_INIT
desired_calib_mode = False
last_esp_pong = 0.0

overlay_lock = threading.Lock()
overlay_proc = None
overlay_thread = None


def send_raw(msg: str) -> bool:
    with serial_lock:
        if ser is None or not ser.is_open:
            return False
        try:
            ser.write((msg + "\n").encode("ascii"))
            ser.flush()
            return True
        except Exception as e:
            print(f"Serial write failed ({msg}): {e}")
            return False


def send_status(msg: str) -> None:
    if not send_raw(msg):
        print(f"Serial unavailable; status not sent: {msg}")


def set_state(new_state: ScannerState, wire_msg: str | None = None) -> None:
    global current_state
    with state_lock:
        current_state = new_state
        if new_state not in INPUT_READY_STATES:
            trigger_event.clear()
    msg = wire_msg if wire_msg is not None else f"ST {new_state.value}"
    send_status(msg)


def get_state() -> ScannerState:
    with state_lock:
        return current_state


def get_desired_calib_mode() -> bool:
    with state_lock:
        return desired_calib_mode


def calibration_file_valid() -> bool:
    if not CALIB_OUT.exists():
        return False
    try:
        with np.load(str(CALIB_OUT)) as data:
            return all(k in data.files for k in ("mtxL", "distL", "mtxR", "distR", "R", "T"))
    except Exception as e:
        print(f"Calibration file {CALIB_OUT} invalid: {e}")
        return False


def _heartbeat_loop():
    while not heartbeat_stop.wait(HEARTBEAT_INTERVAL_S):
        send_raw("HB")


def start_heartbeat():
    global heartbeat_thread
    heartbeat_stop.clear()
    heartbeat_thread = threading.Thread(target=_heartbeat_loop, name="esp-heartbeat", daemon=True)
    heartbeat_thread.start()


def stop_heartbeat():
    global heartbeat_thread
    heartbeat_stop.set()
    if heartbeat_thread is not None and heartbeat_thread.is_alive():
        heartbeat_thread.join(timeout=1.0)
    heartbeat_thread = None


def cancel_background_overlay():
    global overlay_proc
    with overlay_lock:
        proc = overlay_proc
        overlay_proc = None
    if proc is not None and proc.poll() is None:
        print("Cancelling in-progress background overlay before starting next scan...")
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def launch_background_overlay():
    """Run presentation overlay/preview asynchronously so scanner is immediately ready for next scan."""
    global overlay_thread
    grid_file = project_path(args.roughness_save_grid)
    if not grid_file.exists():
        return

    cancel_background_overlay()

    def _worker():
        global overlay_proc
        try:
            overlay_cmd = [
                sys.executable,
                str(TOOLS_DIR / "presentation" / "overlay_ply_grid.py"),
                str(project_path(args.recon_out)),
                "--roughness-grid",
                str(grid_file),
                "--show-grid-lines",
                "--out",
                str(project_path(args.roughness_out_ply)),
            ]
            print("\n=== Generating colorized roughness point cloud (background) ===")
            proc = subprocess.Popen(overlay_cmd, cwd=BASE_DIR)
            with overlay_lock:
                overlay_proc = proc
            rc = proc.wait()
            with overlay_lock:
                if overlay_proc is proc:
                    overlay_proc = None
            if rc != 0:
                print(f"Background overlay ended with code {rc}")
                return

            if args.render_preview:
                render_cmd = [
                    sys.executable,
                    str(TOOLS_DIR / "presentation" / "ply_to_png.py"),
                    str(project_path(args.roughness_out_ply)),
                    "--color",
                    "ply",
                    "--out",
                    str(project_path(args.preview_out)),
                ]
                proc2 = subprocess.Popen(render_cmd, cwd=BASE_DIR)
                with overlay_lock:
                    overlay_proc = proc2
                proc2.wait()
                with overlay_lock:
                    if overlay_proc is proc2:
                        overlay_proc = None
        except Exception as e:
            print(f"Warning: background roughness visual overlay / preview failed: {e}")

    overlay_thread = threading.Thread(target=_worker, name="bg-overlay", daemon=True)
    overlay_thread.start()

# -------------------------------
# Helpers
# -------------------------------
def clear_directory(path: Path):
    for item in path.iterdir():
        if item.is_file():
            item.unlink()


def sleep_retry(reason):
    print(f"{reason}; retrying in {args.device_retry_sec:g}s")
    time.sleep(args.device_retry_sec)


def now_s():
    return time.monotonic()


def fire_trigger(pulse_us=PULSE_US):
    GPIO.output(PROJECTOR_TRIGGER_PIN, GPIO.HIGH)
    time.sleep(pulse_us / 1_000_000.0)
    GPIO.output(PROJECTOR_TRIGGER_PIN, GPIO.LOW)


def get_line1_status(cam):
    try:
        cam.LineSelector.SetValue("Line1")
        return bool(cam.LineStatus.GetValue())
    except Exception as e:
        print("Line status error:", e)
        return False


def dump_camera_state(cam, name=""):
    try:
        print(
            f"[{name}] "
            f"TriggerMode={cam.TriggerMode.GetValue()}, "
            f"TriggerSource={cam.TriggerSource.GetValue()}, "
            f"TriggerActivation={cam.TriggerActivation.GetValue()}, "
            f"AcquisitionMode={cam.AcquisitionMode.GetValue()}, "
            f"Line1={get_line1_status(cam)}"
        )
    except Exception as e:
        print(f"[{name}] Could not dump state: {e}")


def flush_stale_frames(cam, name=""):
    flushed = 0
    while True:
        try:
            if not cam.GetGrabResultWaitObject().Wait(0):
                break

            stale = cam.RetrieveResult(
                1,
                pylon.TimeoutHandling_Return
            )

            if stale:
                stale.Release()
                flushed += 1
            else:
                break

        except Exception:
            break

    print(f"[{name}] Flushed {flushed} stale frame(s)")


def wait_for_trigger_lines_low(timeout_s=LINE_LOW_TIMEOUT_S):
    if camera_left is None or camera_right is None:
        raise RuntimeError("Cameras are not initialized")
    start = time.monotonic()

    while time.monotonic() - start < timeout_s:
        left_low = not get_line1_status(camera_left)
        right_low = not get_line1_status(camera_right)

        if left_low and right_low:
            return True

        time.sleep(0.001)

    return False


def run_command(label, command):
    print(f"\n=== {label} ===")
    print(" ".join(str(part) for part in command))
    result = subprocess.run(command, cwd=BASE_DIR)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")


def run_roughness_analysis(points=None):
    try:
        from svr_roughness import RoughnessConfig, analyze_file, analyze_points, format_report
    except ImportError as exc:
        raise RuntimeError(
            "svr-roughness is not installed. Run: "
            "venv/bin/python -m pip install ../svr-roughness"
        ) from exc

    print("\n=== Surface roughness analysis ===")
    cfg = RoughnessConfig(
        grid_mm=args.roughness_grid_mm,
        short_cutoff_mm=args.roughness_short_cutoff_mm,
        long_cutoff_mm=args.roughness_long_cutoff_mm,
    )
    if points is not None:
        print(
            f"svr_roughness.analyze_points ({len(points):,} pts in RAM) "
            f"--grid-mm {args.roughness_grid_mm} "
            f"--short-cutoff-mm {args.roughness_short_cutoff_mm} "
            f"--long-cutoff-mm {args.roughness_long_cutoff_mm}"
        )
        result = analyze_points(points, cfg)
    else:
        ply_path = project_path(args.recon_out)
        print(
            "svr_roughness.analyze_file "
            f"{ply_path} "
            f"--grid-mm {args.roughness_grid_mm} "
            f"--short-cutoff-mm {args.roughness_short_cutoff_mm} "
            f"--long-cutoff-mm {args.roughness_long_cutoff_mm}"
        )
        result = analyze_file(ply_path, cfg)
    print(format_report(result))

    want_grid = bool(args.roughness_save_grid) and (args.save_grid or args.save_overlay or args.render_preview)
    if want_grid:
        grid_path = project_path(args.roughness_save_grid)
        result.save_grid_npz(grid_path)
        print(f"\nWrote grid data: {grid_path}")
    if args.roughness_metrics_out:
        metrics_path = project_path(args.roughness_metrics_out)
        result.save_metrics_json(metrics_path)
        print(f"Wrote metrics: {metrics_path}")
    return result


def ensure_projector_scan():
    if args.legacy16:
        proj.start_scan16()
    else:
        proj.start_scan(NUM_PATTERNS, exposure_ms=args.proj_pattern_ms)
    proj.set_brightness(args.brightness)


def init_cameras_once():
    global camera_left, camera_right, converter_left, converter_right
    factory = pylon.TlFactory.GetInstance()
    devices = factory.EnumerateDevices()
    if len(devices) < 2:
        raise RuntimeError(f"Need 2 cameras connected, found {len(devices)}")

    camera_left = pylon.InstantCamera(factory.CreateDevice(devices[1]))
    camera_right = pylon.InstantCamera(factory.CreateDevice(devices[0]))
    camera_left.Open()
    camera_right.Open()
    setup_camera(camera_left)
    setup_camera(camera_right)
    converter_left = make_converter()
    converter_right = make_converter()
    print("Left:", camera_left.GetDeviceInfo().GetModelName())
    print("Right:", camera_right.GetDeviceInfo().GetModelName())
    dump_camera_state(camera_left, "LEFT startup")
    dump_camera_state(camera_right, "RIGHT startup")


def init_projector_once(for_calib: bool):
    if for_calib:
        proj.start_calibration(args.brightness)
        print(f"Projector: calibration sequence ready  brightness={args.brightness}  cam_exposure={args.calib_exposure}us")
    else:
        ensure_projector_scan()
        print(f"Projector: scan sequence ready  brightness={args.brightness}  cam_exposure={args.exposure}us  proj_pattern={args.proj_pattern_ms}ms")


def wait_for_hardware():
    """Initialize cameras and projector in parallel; retry only whichever subsystem is missing."""
    cam_ready = False
    proj_ready = False
    proj_for_calib = get_desired_calib_mode()

    while not (cam_ready and proj_ready):
        if ser is None or not ser.is_open:
            raise RuntimeError("Serial port closed during hardware init")

        tasks = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            if not cam_ready:
                tasks["cam"] = pool.submit(init_cameras_once)
            if not proj_ready:
                proj_for_calib = get_desired_calib_mode()
                tasks["proj"] = pool.submit(init_projector_once, proj_for_calib)

            cam_err = None
            proj_err = None
            if "cam" in tasks:
                try:
                    tasks["cam"].result()
                    cam_ready = True
                except Exception as e:
                    close_cameras()
                    cam_err = e
            if "proj" in tasks:
                try:
                    tasks["proj"].result()
                    proj_ready = True
                except Exception as e:
                    proj_err = e

        if not cam_ready:
            set_state(ScannerState.WAIT_CAM)
            sleep_retry(f"Cameras unavailable or not ready: {cam_err}")
        elif not proj_ready:
            set_state(ScannerState.WAIT_PROJ)
            sleep_retry(f"Projector unavailable or not ready: {proj_err}")

    return proj_for_calib


def setup_camera(cam):
    cam.ExposureAuto.SetValue("Off")
    cam.ExposureTime.SetValue(float(args.exposure))

    cam.GainAuto.SetValue("Off")
    cam.Gain.SetValue(0.0)

    cam.TriggerSelector.SetValue("FrameStart")
    cam.TriggerMode.SetValue("On")
    cam.TriggerSource.SetValue("Line1")
    cam.TriggerActivation.SetValue("RisingEdge")

    cam.AcquisitionMode.SetValue("Continuous")
    cam.StartGrabbing(pylon.GrabStrategy_OneByOne)


def make_converter():
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_Mono8
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
    return converter


def wait_for_serial_and_handshake():
    global ser, thread
    while True:
        try:
            esp_hello_event.clear()
            ser = serial.Serial()
            ser.port = SERIAL_PORT
            ser.baudrate = SERIAL_BAUD
            ser.timeout = 0.1
            ser.dsrdtr = False
            ser.rtscts = False
            ser.open()
            ser.reset_input_buffer()
            print(f"Serial opened: {SERIAL_PORT}")

            thread = ReaderThread(ser, TriggerHandler)
            thread.start()

            # Fast handshake: ping ESP32 until it replies with HELLO SW=<0|1>
            deadline = now_s() + 2.5
            while now_s() < deadline and not esp_hello_event.is_set():
                send_raw("PING")
                if esp_hello_event.wait(0.15):
                    break

            if esp_hello_event.is_set():
                print(f"ESP32 handshake OK (calib_switch={'ON' if get_desired_calib_mode() else 'OFF'})")
            else:
                print("ESP32 did not answer PING within 2.5s; continuing with default switch=OFF")

            start_heartbeat()
            set_state(ScannerState.BOOT_INIT)
            return
        except Exception as e:
            close_serial()
            sleep_retry(f"Serial unavailable: {SERIAL_PORT}: {e}")


def close_cameras():
    global camera_left, camera_right
    for cam in (camera_left, camera_right):
        if cam is None:
            continue
        try:
            if cam.IsGrabbing():
                cam.StopGrabbing()
        except Exception:
            pass
        try:
            if cam.IsOpen():
                cam.Close()
        except Exception:
            pass
    camera_left = None
    camera_right = None


def close_serial():
    global ser, thread
    stop_heartbeat()
    try:
        if thread is not None:
            thread.close()
    except Exception:
        pass
    try:
        if ser is not None and ser.is_open:
            ser.close()
    except Exception:
        pass
    thread = None
    ser = None


def cleanup_runtime():
    cancel_background_overlay()
    close_serial()
    close_cameras()
    try:
        proj.stop()
    except Exception:
        pass


def graycode_patterns(width, height):
    if not hasattr(cv2, "structured_light"):
        raise RuntimeError("cv2.structured_light is missing. Install opencv-contrib-python-headless.")
    graycode = cv2.structured_light.GrayCodePattern.create(width, height)
    return list(graycode.generate()[1])


def find_pattern_mapping(flash_width, flash_height, decode_width, decode_height):
    flash_patterns = graycode_patterns(flash_width, flash_height)
    decode_patterns = graycode_patterns(decode_width, decode_height)
    used = set()
    mapping = []
    for decode_idx, decode_pattern in enumerate(decode_patterns):
        scaled = cv2.resize(
            decode_pattern,
            (flash_width, flash_height),
            interpolation=cv2.INTER_NEAREST,
        )
        match = None
        for flash_idx, flash_pattern in enumerate(flash_patterns):
            if flash_idx in used:
                continue
            if flash_pattern.shape == scaled.shape and np.array_equal(flash_pattern, scaled):
                match = flash_idx
                break
        if match is None:
            raise ValueError(
                "Cannot map flashed Gray-code patterns to requested decode resolution: "
                f"decode pattern {decode_idx} has no exact match. "
                "Use a coarser resolution that drops low bits, e.g. 456x285, 228x570, or 228x285."
            )
        used.add(match)
        mapping.append(match)

    white_slot = len(flash_patterns)
    black_slot = len(flash_patterns) + 1
    mapping.extend([white_slot, black_slot])
    return mapping, len(flash_patterns) + 2


def make_capture_plan():
    if args.legacy16:
        return {idx: idx for idx in range(16)}, 16, 16

    if args.recon_mode == "phase":
        phase_count = args.phase_steps + 2 * args.gray_bits + 2
        capture_by_slot = {idx: idx for idx in range(phase_count)}
        return capture_by_slot, phase_count, phase_count

    mapping, flash_total = find_pattern_mapping(
        args.flash_proj_width,
        args.flash_proj_height,
        args.proj_width,
        args.proj_height,
    )
    if args.patterns != flash_total:
        print(
            f"WARNING: --patterns {args.patterns} does not match flashed Gray-code count "
            f"{flash_total} for {args.flash_proj_width}x{args.flash_proj_height}; using {flash_total}."
        )
    capture_by_slot = {slot: save_idx for save_idx, slot in enumerate(mapping)}
    return capture_by_slot, flash_total, len(mapping)


CAPTURE_BY_SLOT, PROJECTOR_SLOT_COUNT, EXPECTED_CAPTURE_COUNT = make_capture_plan()
NUM_PATTERNS = PROJECTOR_SLOT_COUNT
print(
    f"Capture plan: mode={args.recon_mode} flash={args.flash_proj_width}x{args.flash_proj_height} "
    f"decode={args.proj_width}x{args.proj_height} "
    f"projector_slots={PROJECTOR_SLOT_COUNT} saved_frames={EXPECTED_CAPTURE_COUNT} "
    f"burst_count={args.burst_count}"
)


class PostprocessError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def format_result_from_obj(result) -> str:
    sa = float(result.sa_um)
    sq = float(result.sq_um)
    svr = float(result.svr_um)
    noise = float(getattr(result, "noise_floor_um", 0.0))
    raw_svr = float(getattr(result, "svr_raw_um", svr))
    if noise > 0:
        print(f"Roughness Result: Sa={sa:.1f} um, Sq={sq:.1f} um, Svr={svr:.1f} um (noise floor: {noise:.1f} um, raw Svr: {raw_svr:.1f} um)")
        return f"ST RESULT SA={sa:.1f} SQ={sq:.1f} SVR={svr:.1f} NF={noise:.1f}"
    print(f"Roughness Result: Sa={sa:.1f} um, Sq={sq:.1f} um, Svr={svr:.1f} um")
    return f"ST RESULT SA={sa:.1f} SQ={sq:.1f} SVR={svr:.1f}"


def run_postprocess(left_frames=None, right_frames=None):
    if args.no_postprocess:
        print("Post-processing disabled (--no-postprocess)")
        set_state(ScannerState.SCAN_READY)
        return

    t_post_start = time.monotonic()
    points = None

    set_state(ScannerState.SCAN_RECON)
    if args.recon_mode == "phase" and left_frames is not None and right_frames is not None:
        try:
            print("\n=== Reconstructing point cloud (in-RAM phase-stereo) ===")
            out_ply = None if args.no_save_ply else project_path(args.recon_out)
            points, _ = phase_recon.reconstruct_from_arrays(
                left_frames,
                right_frames,
                calib_path=project_path(args.calib),
                out_path=out_ply,
                num_phases=args.phase_steps,
                gray_bits=args.gray_bits,
                min_mod=args.min_mod,
                min_contrast=args.min_contrast,
                min_disparity=args.min_disparity,
                max_disparity=args.max_disparity,
                disparity_sign="auto",
                median_filter=args.median_filter,
                max_median_diff=args.max_median_diff,
                min_component_area=args.min_component_area,
                plane_filter_mm=args.plane_filter_mm,
                zero_disparity_rectify=(not args.no_zero_disparity_rectify),
                disparity_filter=args.disparity_filter,
                disparity_filter_radius=args.disparity_filter_radius,
                disparity_filter_sigma_color=args.disparity_filter_sigma_color,
                disparity_filter_sigma_space=args.disparity_filter_sigma_space,
                no_debug=(not args.debug_reconstruction),
            )
        except Exception as e:
            raise PostprocessError("NO_SURFACE", f"Reconstruction failed: {e}") from e
    else:
        recon_cmd = [
            sys.executable,
            str(TOOLS_DIR / "runtime" / "reconstruct_local_gray.py"),
            "--caps",
            str(CAPTURE_ROOT),
            "--calib",
            str(project_path(args.calib)),
            "--out",
            str(project_path(args.recon_out)),
            "--proj-width",
            str(args.proj_width),
            "--proj-height",
            str(args.proj_height),
            "--min-component-area",
            str(args.min_component_area),
            "--median-filter",
            str(args.median_filter),
            "--max-median-diff",
            str(args.max_median_diff),
            "--plane-filter-mm",
            str(args.plane_filter_mm),
            "--white-thresh",
            str(args.white_thresh),
            "--black-thresh",
            str(args.black_thresh),
            "--disparity-sign",
            "positive",
            "--min-disparity",
            str(args.min_disparity),
        ]
        if not args.no_zero_disparity_rectify:
            recon_cmd.append("--zero-disparity-rectify")
        if not args.debug_reconstruction:
            recon_cmd.extend(["--no-debug", "--no-bit-debug"])
        try:
            run_command("Reconstructing point cloud", recon_cmd)
        except Exception as e:
            raise PostprocessError("NO_SURFACE", f"Reconstruction failed: {e}") from e

    t_recon_end = time.monotonic()

    set_state(ScannerState.SCAN_ANALYZE)
    try:
        result = run_roughness_analysis(points=points)
    except Exception as e:
        raise PostprocessError("ROUGHNESS_ERR", f"Roughness analysis failed: {e}") from e

    result_msg = format_result_from_obj(result)
    set_state(ScannerState.SCAN_RESULT, result_msg)
    t_total = time.monotonic() - t_post_start
    print(f"Post-capture pipeline finished in {t_total:.2f}s (recon={t_recon_end - t_post_start:.2f}s, roughness={time.monotonic() - t_recon_end:.2f}s)")

    if args.save_overlay or args.render_preview:
        launch_background_overlay()

    if args.verify:
        try:
            verify_cmd = [
                sys.executable,
                str(TOOLS_DIR / "metrology" / "verify_scan.py"),
                str(project_path(args.recon_out)),
                str(args.verify),
            ]
            run_command(f"Running metrology verification against reference {args.verify}", verify_cmd)
        except Exception as e:
            print(f"Warning: verification comparison failed: {e}")


def set_cameras_exposure(exposure_us):
    for label, cam in (("LEFT", camera_left), ("RIGHT", camera_right)):
        if cam is None or not cam.IsOpen():
            continue
        try:
            cam.ExposureTime.SetValue(float(exposure_us))
        except Exception as e:
            print(f"[{label}] Failed to set exposure to {exposure_us}us: {e}")


def detect_charuco(gray):
    charuco_corners, charuco_ids, marker_corners, marker_ids = CHARUCO_DETECTOR.detectBoard(gray)
    if charuco_corners is None or charuco_ids is None:
        return None, None, marker_corners, marker_ids
    return (
        charuco_corners.astype(np.float32),
        charuco_ids.reshape(-1).astype(np.int32),
        marker_corners,
        marker_ids,
    )


def draw_charuco_debug(image, charuco_corners, charuco_ids, marker_corners, marker_ids):
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    if marker_ids is not None and len(marker_ids):
        cv2.aruco.drawDetectedMarkers(out, marker_corners, marker_ids)
    if charuco_corners is not None and charuco_ids is not None and len(charuco_ids):
        cv2.aruco.drawDetectedCornersCharuco(out, charuco_corners, charuco_ids)
    return out


def charuco_detection_roi(gray, charuco_corners, marker_corners, pad=20):
    points = []
    if charuco_corners is not None and len(charuco_corners):
        points.append(charuco_corners.reshape(-1, 2))
    if marker_corners is not None and len(marker_corners):
        points.append(np.concatenate([c.reshape(-1, 2) for c in marker_corners], axis=0))
    if not points:
        return gray, (0, 0, gray.shape[1], gray.shape[0])

    pts = np.concatenate(points, axis=0)
    h, w = gray.shape[:2]
    x0 = max(0, int(np.floor(pts[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - pad)
    x1 = min(w, int(np.ceil(pts[:, 0].max())) + pad)
    y1 = min(h, int(np.ceil(pts[:, 1].max())) + pad)
    return gray[y0:y1, x0:x1], (x0, y0, x1, y1)


def charuco_common_coverage(common_ids):
    obj = CHARUCO_BOARD_POINTS[common_ids]
    if len(obj) == 0:
        return 0.0, 0.0
    coverage_x = (
        float(obj[:, 0].max() - obj[:, 0].min()) / CHARUCO_BOARD_WIDTH_MM
        if CHARUCO_BOARD_WIDTH_MM
        else 0.0
    )
    coverage_y = (
        float(obj[:, 1].max() - obj[:, 1].min()) / CHARUCO_BOARD_HEIGHT_MM
        if CHARUCO_BOARD_HEIGHT_MM
        else 0.0
    )
    return coverage_x, coverage_y


def compute_rectified_y_error(imgpoints_l, imgpoints_r, mtx_l, dist_l, mtx_r, dist_r, image_size, R, T):
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        mtx_l, dist_l, mtx_r, dist_r, image_size, R, T, flags=0, alpha=-1
    )
    frame_means = []
    all_dy = []
    for corners_l, corners_r in zip(imgpoints_l, imgpoints_r):
        und_l = cv2.undistortPoints(corners_l, mtx_l, dist_l, R=R1, P=P1).reshape(-1, 2)
        und_r = cv2.undistortPoints(corners_r, mtx_r, dist_r, R=R2, P=P2).reshape(-1, 2)
        dy = np.abs(und_l[:, 1] - und_r[:, 1])
        frame_means.append(float(np.mean(dy)))
        all_dy.extend(float(v) for v in dy)
    if not all_dy:
        return {"mean": float("inf"), "p95": float("inf"), "max_frame_mean": float("inf")}
    return {
        "mean": float(np.mean(all_dy)),
        "p95": float(np.percentile(all_dy, 95)),
        "max_frame_mean": float(max(frame_means)),
    }


def calibration_is_acceptable(rms, y_error, T):
    baseline = float(np.linalg.norm(T))
    checks = [
        (np.isfinite(rms) and rms <= args.max_calib_rms, f"stereo RMS {rms:.3f}px <= {args.max_calib_rms:.3f}px"),
        (
            np.isfinite(y_error["mean"]) and y_error["mean"] <= args.max_calib_y_error,
            f"mean rectified Y {y_error['mean']:.3f}px <= {args.max_calib_y_error:.3f}px",
        ),
        (
            args.min_baseline_mm <= baseline <= args.max_baseline_mm,
            f"baseline {baseline:.3f}mm in [{args.min_baseline_mm:.3f}, {args.max_baseline_mm:.3f}]mm",
        ),
    ]
    for ok, message in checks:
        print(("PASS " if ok else "FAIL ") + message)
    return all(ok for ok, _ in checks)


# -------------------------------
# GPIO Setup
# -------------------------------
GPIO.setmode(GPIO.BCM)
GPIO.setup(PROJECTOR_TRIGGER_PIN, GPIO.OUT, initial=GPIO.LOW)

# -------------------------------
# Scan routine
# -------------------------------
scan_count = 0
last_scan_end = 0.0
SCAN_COOLDOWN_S = 0.5

calib_frame_count = 0
calib_objpoints = []
calib_pts_l = []
calib_pts_r = []
calib_img_size = None


def enter_scan_idle():
    if calibration_file_valid():
        set_state(ScannerState.SCAN_READY)
    else:
        print(f"Calibration file missing or invalid: {CALIB_OUT}")
        set_state(ScannerState.NO_CALIB)


def run_scan():
    global scan_count, last_scan_end

    if now_s() - last_scan_end < SCAN_COOLDOWN_S:
        print("Scan ignored: cooldown")
        return

    if not calibration_file_valid():
        print(f"Scan aborted: missing or invalid calibration {CALIB_OUT}")
        set_state(ScannerState.NO_CALIB)
        return

    if (
        camera_left is None
        or camera_right is None
        or not camera_left.IsOpen()
        or not camera_right.IsOpen()
        or camera_left.IsCameraDeviceRemoved()
        or camera_right.IsCameraDeviceRemoved()
    ):
        print("Scan aborted: camera missing or disconnected")
        set_state(ScannerState.WAIT_CAM)
        raise RuntimeError("Camera missing or disconnected at scan start")

    cancel_background_overlay()
    scan_count += 1
    set_state(ScannerState.SCAN_SETTLE)

    try:
        try:
            ensure_projector_scan()
        except Exception as e:
            print(f"Projector error at scan start: {e}")
            set_state(ScannerState.SCAN_ERR, "ST SCAN_ERR PROJ_ERR")
            return

        print(f"\n=== Starting scan {scan_count} ===")

        need_disk_captures = args.save_captures or args.no_postprocess or (args.recon_mode != "phase")
        if need_disk_captures:
            clear_directory(CAPTURE_DIR_LEFT)
            clear_directory(CAPTURE_DIR_RIGHT)

        flush_stale_frames(camera_left, "LEFT")
        flush_stale_frames(camera_right, "RIGHT")

        saved_count = 0
        consecutive_failures = 0
        frames_left_by_idx = {}
        frames_right_by_idx = {}
        accum_left = {}
        accum_right = {}
        accum_count = {}

        if args.settle_delay > 0:
            print(f"Holding steady: settling for {args.settle_delay:g}s...")
            time.sleep(args.settle_delay)

        set_state(ScannerState.SCAN_CAP, f"ST SCAN_CAP 0/{PROJECTOR_SLOT_COUNT}")
        t_burst_start = time.time()

        for burst_idx in range(args.burst_count):
            if args.burst_count > 1:
                print(f"\n--- Burst {burst_idx + 1}/{args.burst_count} ---")
                if burst_idx > 0:
                    time.sleep(0.05)

            for slot_idx in range(PROJECTOR_SLOT_COUNT):
                if camera_left.IsCameraDeviceRemoved() or camera_right.IsCameraDeviceRemoved():
                    set_state(ScannerState.WAIT_CAM)
                    raise RuntimeError(f"Camera disconnected during scan at slot {slot_idx:02d}")

                save_idx = CAPTURE_BY_SLOT.get(slot_idx)
                if save_idx is None:
                    print(f"\nSlot {slot_idx:02d} (skip)")
                else:
                    burst_tag = f" [burst {burst_idx + 1}/{args.burst_count}]" if args.burst_count > 1 else ""
                    print(f"\nSlot {slot_idx:02d} -> saved frame {save_idx:02d}{burst_tag}")

                if not wait_for_trigger_lines_low():
                    print("  WARNING: trigger line stuck HIGH")

                fire_trigger()

                try:
                    grab_left = camera_left.RetrieveResult(
                        FRAME_TIMEOUT_MS,
                        pylon.TimeoutHandling_ThrowException
                    )

                    grab_right = camera_right.RetrieveResult(
                        FRAME_TIMEOUT_MS,
                        pylon.TimeoutHandling_ThrowException
                    )

                except Exception as e:
                    consecutive_failures += 1
                    print(f"  TIMEOUT slot {slot_idx:02d} (failure {consecutive_failures}/3): {e}")
                    if camera_left.IsCameraDeviceRemoved() or camera_right.IsCameraDeviceRemoved():
                        set_state(ScannerState.WAIT_CAM)
                        raise RuntimeError(f"Camera disconnected at slot {slot_idx:02d}") from e
                    if consecutive_failures >= 3:
                        set_state(ScannerState.SCAN_ERR, "ST SCAN_ERR CAM_ERR")
                        return

                    time.sleep(INTER_PATTERN_DELAY_S)
                    continue

                if grab_left.GrabSucceeded() and grab_right.GrabSucceeded():
                    consecutive_failures = 0
                    if save_idx is not None:
                        img_left = converter_left.Convert(grab_left).GetArray().copy()
                        img_right = converter_right.Convert(grab_right).GetArray().copy()

                        if args.burst_count == 1:
                            frames_left_by_idx[save_idx] = img_left
                            frames_right_by_idx[save_idx] = img_right
                        else:
                            if save_idx not in accum_left:
                                accum_left[save_idx] = img_left.astype(np.uint16)
                                accum_right[save_idx] = img_right.astype(np.uint16)
                                accum_count[save_idx] = 1
                            else:
                                accum_left[save_idx] += img_left.astype(np.uint16)
                                accum_right[save_idx] += img_right.astype(np.uint16)
                                accum_count[save_idx] += 1

                        if burst_idx == 0:
                            saved_count += 1
                            if saved_count % 4 == 0 or saved_count == EXPECTED_CAPTURE_COUNT:
                                set_state(ScannerState.SCAN_CAP, f"ST SCAN_CAP {saved_count}/{EXPECTED_CAPTURE_COUNT}")
                else:
                    consecutive_failures += 1
                    print(f"  Grab failed slot {slot_idx:02d} (failure {consecutive_failures}/3)")
                    grab_left.Release()
                    grab_right.Release()
                    if consecutive_failures >= 3:
                        set_state(ScannerState.SCAN_ERR, "ST SCAN_ERR CAM_ERR")
                        return
                    time.sleep(INTER_PATTERN_DELAY_S)
                    continue

                grab_left.Release()
                grab_right.Release()

                time.sleep(INTER_PATTERN_DELAY_S)

        t_burst_end = time.time()
        burst_info = f" across {args.burst_count} bursts" if args.burst_count > 1 else ""
        print(f"\nOptical capture burst completed in {t_burst_end - t_burst_start:.2f}s ({saved_count}/{EXPECTED_CAPTURE_COUNT} frames in RAM{burst_info})")

        if args.burst_count > 1 and accum_left:
            for s_idx in sorted(accum_left.keys()):
                cnt = accum_count[s_idx]
                frames_left_by_idx[s_idx] = np.clip(np.round(accum_left[s_idx] / cnt), 0, 255).astype(np.uint8)
                frames_right_by_idx[s_idx] = np.clip(np.round(accum_right[s_idx] / cnt), 0, 255).astype(np.uint8)

        ordered_indices = sorted(frames_left_by_idx.keys())
        left_frames = [frames_left_by_idx[i] for i in ordered_indices]
        right_frames = [frames_right_by_idx[i] for i in ordered_indices]

        if need_disk_captures and ordered_indices:
            print(f"Writing {len(ordered_indices)} Mono8 image pairs to disk...")
            t_flush_start = time.time()
            png_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]
            for s_idx in ordered_indices:
                cv2.imwrite(str(CAPTURE_DIR_LEFT / f"left_{s_idx:02d}.png"), frames_left_by_idx[s_idx], png_params)
                cv2.imwrite(str(CAPTURE_DIR_RIGHT / f"right_{s_idx:02d}.png"), frames_right_by_idx[s_idx], png_params)
            print(f"Disk write completed in {time.time() - t_flush_start:.2f}s")

        print(f"\nScan complete: {saved_count}/{EXPECTED_CAPTURE_COUNT} frames ready ({PROJECTOR_SLOT_COUNT} projector slots)")
        if saved_count == EXPECTED_CAPTURE_COUNT:
            try:
                run_postprocess(left_frames=left_frames, right_frames=right_frames)
            except PostprocessError as e:
                print(f"Post-processing failed ({e.code}): {e}")
                set_state(ScannerState.SCAN_ERR, f"ST SCAN_ERR {e.code}")
            except Exception as e:
                print(f"Post-processing failed: {e}")
                set_state(ScannerState.SCAN_ERR, "ST SCAN_ERR ROUGHNESS_ERR")
        else:
            print("Skipping post-processing because the scan is incomplete.")
            set_state(ScannerState.SCAN_ERR, "ST SCAN_ERR INCOMPLETE")

    finally:
        last_scan_end = now_s()


# -------------------------------
# Calibration mode (level-driven via toggle switch)
# -------------------------------
def enter_calibration_mode():
    global calib_frame_count, calib_objpoints, calib_pts_l, calib_pts_r, calib_img_size

    print("\n=== Entering ChArUco calibration mode ===")
    set_state(ScannerState.CALIB_INIT)
    cancel_background_overlay()
    clear_directory(CALIB_DIR_LEFT)
    clear_directory(CALIB_DIR_RIGHT)
    calib_frame_count = 0
    calib_objpoints = []
    calib_pts_l = []
    calib_pts_r = []
    calib_img_size = None

    set_cameras_exposure(args.calib_exposure)

    try:
        proj.start_calibration(args.brightness)
    except Exception as e:
        print(f"Projector switch to calibration failed: {e}")
        set_cameras_exposure(args.exposure)
        set_state(ScannerState.CALIB_WAIT_OFF, "ST CALIB_WAIT_OFF FAILED")
        return

    time.sleep(0.35)
    flush_stale_frames(camera_left, "LEFT")
    flush_stale_frames(camera_right, "RIGHT")

    print(
        f"ChArUco calibration ready ({CHARUCO_SQUARES_X}x{CHARUCO_SQUARES_Y}, "
        f"{SQUARE_SIZE_MM:g}mm square, {MARKER_SIZE_MM:g}mm marker, exposure={args.calib_exposure}us). "
        f"Press trigger to capture (need {MIN_CALIB_FRAMES}-{MAX_CALIB_FRAMES}), untoggle switch to save/exit."
    )
    set_state(ScannerState.CALIB_READY, f"ST CALIB_READY 0/{MAX_CALIB_FRAMES} {MIN_CALIB_FRAMES}")


def capture_calibration_frame():
    global calib_frame_count, calib_img_size

    next_num = calib_frame_count + 1
    print(f"\nCalib frame {next_num}/{MAX_CALIB_FRAMES}")
    set_state(ScannerState.CALIB_CAP, f"ST CALIB_CAP {next_num}/{MAX_CALIB_FRAMES}")

    flush_stale_frames(camera_left, "LEFT")
    flush_stale_frames(camera_right, "RIGHT")
    wait_for_trigger_lines_low()
    fire_trigger()

    try:
        grab_left = camera_left.RetrieveResult(CALIB_FRAME_TIMEOUT_MS, pylon.TimeoutHandling_ThrowException)
        grab_right = camera_right.RetrieveResult(CALIB_FRAME_TIMEOUT_MS, pylon.TimeoutHandling_ThrowException)
    except Exception as e:
        print(f"  TIMEOUT — camera did not trigger within {CALIB_FRAME_TIMEOUT_MS}ms: {e}")
        set_state(ScannerState.CALIB_READY, f"ST CALIB_BAD {calib_frame_count}/{MAX_CALIB_FRAMES} TIMEOUT")
        return

    if not (grab_left.GrabSucceeded() and grab_right.GrabSucceeded()):
        print(f"  Grab failed — L: {grab_left.GetErrorDescription()}  R: {grab_right.GetErrorDescription()}")
        grab_left.Release()
        grab_right.Release()
        set_state(ScannerState.CALIB_READY, f"ST CALIB_BAD {calib_frame_count}/{MAX_CALIB_FRAMES} GRAB_ERR")
        return

    gray_l = converter_left.Convert(grab_left).GetArray().copy()
    gray_r = converter_right.Convert(grab_right).GetArray().copy()
    grab_left.Release()
    grab_right.Release()

    if gray_l.ndim == 3:
        gray_l = cv2.cvtColor(gray_l, cv2.COLOR_BGR2GRAY)
    if gray_r.ndim == 3:
        gray_r = cv2.cvtColor(gray_r, cv2.COLOR_BGR2GRAY)
    img_left = gray_l
    img_right = gray_r
    if calib_img_size is None:
        calib_img_size = gray_l.shape[::-1]

    corners_l, ids_l, marker_corners_l, marker_ids_l = detect_charuco(gray_l)
    corners_r, ids_r, marker_corners_r, marker_ids_r = detect_charuco(gray_r)
    n_l = 0 if ids_l is None else len(ids_l)
    n_r = 0 if ids_r is None else len(ids_r)

    crop_l, _ = charuco_detection_roi(gray_l, corners_l, marker_corners_l)
    crop_r, _ = charuco_detection_roi(gray_r, corners_r, marker_corners_r)
    sharp_l = cv2.Laplacian(crop_l, cv2.CV_64F).var()
    sharp_r = cv2.Laplacian(crop_r, cv2.CV_64F).var()

    print(f"  Board brightness: L_mean={crop_l.mean():.1f} R_mean={crop_r.mean():.1f}")
    print(f"  Board sharpness:  L={sharp_l:.1f} R={sharp_r:.1f}")
    print(f"  ChArUco corners ({CHARUCO_SQUARES_X}x{CHARUCO_SQUARES_Y}): L={n_l} R={n_r}")

    cv2.imwrite(str(CALIB_DEBUG_DIR / "charuco_left.png"), draw_charuco_debug(img_left, corners_l, ids_l, marker_corners_l, marker_ids_l))
    cv2.imwrite(str(CALIB_DEBUG_DIR / "charuco_right.png"), draw_charuco_debug(img_right, corners_r, ids_r, marker_corners_r, marker_ids_r))
    cv2.imwrite(str(CALIB_DEBUG_DIR / "gray_left.png"), gray_l)
    cv2.imwrite(str(CALIB_DEBUG_DIR / "gray_right.png"), gray_r)

    if ids_l is None or ids_r is None:
        print("  → No ChArUco corners found in one or both cameras")
        set_state(ScannerState.CALIB_READY, f"ST CALIB_BAD {calib_frame_count}/{MAX_CALIB_FRAMES} NO_BOARD")
        return

    if sharp_l < args.calib_min_sharpness or sharp_r < args.calib_min_sharpness:
        print(f"  → Board sharpness below {args.calib_min_sharpness:.1f}")
        set_state(ScannerState.CALIB_READY, f"ST CALIB_BAD {calib_frame_count}/{MAX_CALIB_FRAMES} BLURRY")
        return

    common, idx_l, idx_r = np.intersect1d(ids_l, ids_r, return_indices=True)
    coverage_x, coverage_y = charuco_common_coverage(common)
    print(f"  Common corners: {len(common)}  coverage: x={coverage_x:.2f} y={coverage_y:.2f}")

    if len(common) < args.calib_min_corners:
        print(f"  → Need at least {args.calib_min_corners} common corners")
        set_state(ScannerState.CALIB_READY, f"ST CALIB_BAD {calib_frame_count}/{MAX_CALIB_FRAMES} FEW_CORNERS")
        return

    if coverage_x < args.calib_min_coverage_x or coverage_y < args.calib_min_coverage_y:
        print(f"  → Need board coverage at least x={args.calib_min_coverage_x:.2f} y={args.calib_min_coverage_y:.2f}")
        set_state(ScannerState.CALIB_READY, f"ST CALIB_BAD {calib_frame_count}/{MAX_CALIB_FRAMES} LOW_COV")
        return

    objp = CHARUCO_BOARD_POINTS[common].astype(np.float32)
    pts_l = corners_l[idx_l].astype(np.float32)
    pts_r = corners_r[idx_r].astype(np.float32)

    calib_objpoints.append(objp)
    calib_pts_l.append(pts_l)
    calib_pts_r.append(pts_r)

    file_l = CALIB_DIR_LEFT / f"calib_{calib_frame_count:02d}.png"
    file_r = CALIB_DIR_RIGHT / f"calib_{calib_frame_count:02d}.png"
    cv2.imwrite(str(file_l), img_left)
    cv2.imwrite(str(file_r), img_right)
    calib_frame_count += 1
    print(f"  Saved ({calib_frame_count}/{MAX_CALIB_FRAMES})")

    if calib_frame_count >= MAX_CALIB_FRAMES:
        finalize_calibration()
    else:
        set_state(ScannerState.CALIB_READY, f"ST CALIB_READY {calib_frame_count}/{MAX_CALIB_FRAMES} {MIN_CALIB_FRAMES}")


def finalize_calibration():
    if calib_frame_count < MIN_CALIB_FRAMES or len(calib_objpoints) < MIN_CALIB_FRAMES or calib_img_size is None:
        print(f"Need at least {MIN_CALIB_FRAMES} frames (have {calib_frame_count}). Skipping solve.")
        outcome = "TOO_FEW"
    else:
        print(f"\n=== Computing ChArUco stereo calibration from {len(calib_objpoints)} frames ===")
        set_state(ScannerState.CALIB_COMPUTE)
        try:
            print(f"Calibrating on {len(calib_objpoints)} valid frames (fixing k3=0)...")
            ret_l, mtx_l, dist_l, _, _ = cv2.calibrateCamera(
                calib_objpoints, calib_pts_l, calib_img_size, None, None, flags=cv2.CALIB_FIX_K3
            )
            ret_r, mtx_r, dist_r, _, _ = cv2.calibrateCamera(
                calib_objpoints, calib_pts_r, calib_img_size, None, None, flags=cv2.CALIB_FIX_K3
            )
            rms, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
                calib_objpoints, calib_pts_l, calib_pts_r,
                mtx_l, dist_l, mtx_r, dist_r, calib_img_size,
                flags=cv2.CALIB_FIX_INTRINSIC
            )

            print(f"Single-camera RMS: L={ret_l:.4f}px R={ret_r:.4f}px")
            print(f"Stereo RMS reprojection error: {rms:.4f} px")
            print(f"Translation T (mm): {T.ravel()}  baseline={float(np.linalg.norm(T)):.2f} mm")
            y_error = compute_rectified_y_error(
                calib_pts_l,
                calib_pts_r,
                mtx_l,
                dist_l,
                mtx_r,
                dist_r,
                calib_img_size,
                R,
                T,
            )
            print(
                "Rectified Y error: "
                f"mean={y_error['mean']:.4f}px "
                f"p95={y_error['p95']:.4f}px "
                f"max_frame_mean={y_error['max_frame_mean']:.4f}px"
            )
            if not calibration_is_acceptable(rms, y_error, T):
                print(f"New calibration rejected; keeping existing {CALIB_OUT}")
                outcome = "REJECTED"
            else:
                temp_out = CALIB_OUT.with_suffix(".tmp.npz")
                np.savez(
                    str(temp_out),
                    mtxL=mtx_l,
                    distL=dist_l,
                    mtxR=mtx_r,
                    distR=dist_r,
                    R=R,
                    T=T,
                    E=E,
                    F=F,
                    rms=rms,
                    rms_left=ret_l,
                    rms_right=ret_r,
                    rectified_y_error_mean=y_error["mean"],
                    rectified_y_error_p95=y_error["p95"],
                    rectified_y_error_max_frame_mean=y_error["max_frame_mean"],
                    calibration_frames=len(calib_objpoints),
                    calibration_type=np.array("charuco"),
                    charuco_squares=np.array([CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y]),
                    square_size_mm=np.array(SQUARE_SIZE_MM),
                    marker_size_mm=np.array(MARKER_SIZE_MM),
                    image_size=np.array(calib_img_size),
                )
                temp_out.replace(CALIB_OUT)
                print(f"Calibration saved to {CALIB_OUT}")
                outcome = "SAVED"
        except Exception as e:
            print(f"Calibration compute failed: {e}")
            outcome = "FAILED"

    # Switch-level rule: never enter scan mode while the calibration switch is still toggled ON.
    if get_desired_calib_mode():
        print(f"Calibration ended ({outcome}); waiting for user to untoggle calibration switch.")
        set_state(ScannerState.CALIB_WAIT_OFF, f"ST CALIB_WAIT_OFF {outcome}")
    else:
        set_state(ScannerState.CALIB_WAIT_OFF, f"ST CALIB_DONE_MSG {outcome}")
        time.sleep(1.5)
        exit_calibration_mode()


def exit_calibration_mode():
    global calib_frame_count, calib_objpoints, calib_pts_l, calib_pts_r, calib_img_size

    calib_frame_count = 0
    calib_objpoints = []
    calib_pts_l = []
    calib_pts_r = []
    calib_img_size = None

    set_cameras_exposure(args.exposure)

    try:
        ensure_projector_scan()
    except Exception as e:
        print(f"Projector switch back to scan failed: {e}")
        set_state(ScannerState.WAIT_PROJ)
        raise RuntimeError(f"Projector failed returning to scan mode: {e}") from e

    print("=== Returned to scan mode ===")
    enter_scan_idle()


# -------------------------------
# Non-blocking Serial Handler (NEVER blocks ReaderThread!)
# -------------------------------
def _update_switch_level(sw_val: int):
    global desired_calib_mode
    new_mode = bool(sw_val)
    with state_lock:
        changed = (desired_calib_mode != new_mode)
        desired_calib_mode = new_mode
    if changed:
        print(f"Calibration switch level -> {'ON' if new_mode else 'OFF'}")
        fsm_wakeup.set()


class TriggerHandler(LineReader):
    def handle_line(self, line):
        global last_esp_pong
        line = line.strip()
        if not line:
            return

        if line.startswith("PONG"):
            last_esp_pong = now_s()
            if "SW=1" in line:
                _update_switch_level(1)
            elif "SW=0" in line:
                _update_switch_level(0)
            return

        print(f"Serial: {line}")

        if line.startswith("HELLO"):
            last_esp_pong = now_s()
            if "SW=1" in line:
                _update_switch_level(1)
            elif "SW=0" in line:
                _update_switch_level(0)
            esp_hello_event.set()
            fsm_wakeup.set()
            return

        if line in ("SW 1", "SW=1", "CALIB_ON"):
            _update_switch_level(1)
            return

        if line in ("SW 0", "SW=0", "CALIB_OFF"):
            _update_switch_level(0)
            return

        if line in ("BTN", "TRIGGER", "CALIB_TRIGGER"):
            with state_lock:
                st = current_state
                if st in INPUT_READY_STATES:
                    trigger_event.set()
                    accepted = True
                else:
                    accepted = False
            if accepted:
                fsm_wakeup.set()
            else:
                print(f"Ignored {line} while busy/locked in state {st.value}")
            return


def _check_hardware_health():
    if ser is None or not ser.is_open:
        raise RuntimeError("Serial port closed")
    if camera_left is None or camera_right is None:
        raise RuntimeError("Camera handle missing")
    if not camera_left.IsOpen() or not camera_right.IsOpen():
        raise RuntimeError("Camera closed")
    if camera_left.IsCameraDeviceRemoved() or camera_right.IsCameraDeviceRemoved():
        set_state(ScannerState.WAIT_CAM)
        raise RuntimeError("Camera device unplugged")


def run_runtime_once():
    wait_for_serial_and_handshake()
    proj_for_calib = wait_for_hardware()

    # Deterministic initial mode strictly follows physical calibration toggle switch
    if get_desired_calib_mode():
        enter_calibration_mode()
    else:
        if proj_for_calib:
            ensure_projector_scan()
        enter_scan_idle()

    print("Deterministic FSM active. Waiting for trigger or switch input...")

    while True:
        fsm_wakeup.wait(timeout=0.25)
        fsm_wakeup.clear()
        _check_hardware_health()

        st = get_state()
        want_calib = get_desired_calib_mode()

        # --- Calibration mode states ---
        if st == ScannerState.CALIB_WAIT_OFF:
            if not want_calib:
                exit_calibration_mode()
            continue

        if st == ScannerState.CALIB_READY:
            if not want_calib:
                trigger_event.clear()
                finalize_calibration()
            elif trigger_event.is_set():
                trigger_event.clear()
                capture_calibration_frame()
            continue

        # --- Scan idle / result / error / no-calib states ---
        if st in (ScannerState.SCAN_READY, ScannerState.SCAN_RESULT, ScannerState.SCAN_ERR, ScannerState.NO_CALIB):
            if want_calib:
                trigger_event.clear()
                enter_calibration_mode()
            elif trigger_event.is_set():
                trigger_event.clear()
                if st != ScannerState.NO_CALIB:
                    run_scan()
            continue


# -------------------------------
# Main supervisor
# -------------------------------
try:
    while True:
        try:
            run_runtime_once()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"Runtime error: {e}")
            set_state(ScannerState.RESTARTING)
            cleanup_runtime()
            time.sleep(args.device_retry_sec)
            print("Restarting scanner runtime...")
except KeyboardInterrupt:
    print("\nStopping...")
finally:
    try:
        set_state(ScannerState.RESTARTING)
        time.sleep(0.1)
    except Exception:
        pass
    cleanup_runtime()
    GPIO.cleanup()
    print("Clean shutdown.")
