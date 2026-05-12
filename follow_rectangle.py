import time, os, sys, gc
from media.sensor import *
from media.display import *
from media.media import *
import cv_lite
from machine import UART, FPIOA

fpioa = FPIOA()

# UART3: K230 ↔ STM32 (TX=GPIO32, RX=GPIO33)
fpioa.set_function(32, fpioa.UART3_TXD)
fpioa.set_function(33, fpioa.UART3_RXD)
uart_stm32 = UART(3, baudrate=115200)

# UART2: K230 ↔ VOFA+ (TX=GPIO11, RX=GPIO12)
fpioa.set_function(11, fpioa.UART2_TXD)
fpioa.set_function(12, fpioa.UART2_RXD)
uart_vofa = UART(2, baudrate=115200)

cam_w = 640
cam_h = 480

ST7701_w = 800
ST7701_h = 480

display_x = (ST7701_w - cam_w) // 2
display_y = (ST7701_h - cam_h) // 2

screen_center_x = cam_w // 2
screen_center_y = (cam_h // 2) + 9

# ===== 陀螺仪配置 =====
GYRO_GAIN_X        = 3
GYRO_GAIN_Y        = 0
GYRO_DEAD_ZONE_DPS = 0.5

# ===== 电机比例 =====
SCALE_X = 20
SCALE_Y = 7

# ===== 跟踪保持 =====
MAX_TRACK_LOST = 5

# ===== PI 参数 (VOFA调) =====
KP_X = 1.0
KI_X = 0.0
KP_Y = 1.0
KI_Y = 0.0

sensor = None

# ===== STM32 通信 (UART3) =====
def send_motor(addr_, dir_, vel_):
    buf = bytearray(7)
    buf[0] = 0xBB
    buf[1] = addr_
    buf[2] = dir_
    buf[3] = (vel_ >> 8) & 0xFF
    buf[4] = vel_ & 0xFF
    buf[5] = 0x00
    buf[6] = sum(buf[:6]) & 0xFF
    uart_stm32.write(buf)

def read_gyro(uart):
    try:
        if uart.any() < 7:
            return None, None
        buf = uart.read(7)
        if len(buf) < 7 or buf[0] != 0xAA or buf[1] != 0x01:
            return None, None
        if (sum(buf[:6]) & 0xFF) != buf[6]:
            return None, None
        gz_raw = (buf[2] << 8) | buf[3]
        gx_raw = (buf[4] << 8) | buf[5]
        if gz_raw >= 0x8000:
            gz_raw -= 0x10000
        if gx_raw >= 0x8000:
            gx_raw -= 0x10000
        return gz_raw / 100.0, gx_raw / 100.0
    except:
        return None, None

# ===== VOFA+ 通信 (UART2) =====
def send_vofa(uart, v1, v2, v3, v4):
    try:
        s = str(v1) + "," + str(v2) + "," + str(v3) + "," + str(v4) + "\n"
        buf = bytearray(len(s))
        for i in range(len(s)):
            buf[i] = ord(s[i])
        uart.write(buf)
    except:
        pass

def read_vofa_cmd(uart):
    try:
        if not uart.any():
            return
        line = uart.readline()
        if line is None:
            return
        s = ""
        for b in line:
            s += chr(b)
        s = s.strip()
        if len(s) < 3:
            return
        key, val = s.split("=")
        val = float(val)
        global KP_X, KI_X, KP_Y, KI_Y, GYRO_GAIN_X
        if key == "KP_X":    KP_X = val; print("[VOFA] KP_X=" + str(val))
        elif key == "KI_X":  KI_X = val; print("[VOFA] KI_X=" + str(val))
        elif key == "KP_Y":  KP_Y = val; print("[VOFA] KP_Y=" + str(val))
        elif key == "KI_Y":  KI_Y = val; print("[VOFA] KI_Y=" + str(val))
        elif key == "GX":    GYRO_GAIN_X = val; print("[VOFA] GX=" + str(val))
    except:
        pass

try:
    sensor = Sensor(id=2, fps=90)
    sensor.reset()
    sensor.set_framesize(width=cam_w, height=cam_h)
    sensor.set_pixformat(Sensor.GRAYSCALE)

    Display.init(Display.ST7701, width=ST7701_w, height=ST7701_h, to_ide=False)
    MediaManager.init()
    sensor.run()

    gain = k_sensor_gain()
    gain.gain[0] = 20
    sensor.again(gain)

    clock = time.clock()

    gz_dps = 0.0
    gx_dps = 0.0
    ff_x = 0
    ff_y = 0

    tracking = False
    track_lost = 0
    last_tx = screen_center_x
    last_ty = screen_center_y

    filtered_err_x = 0
    filtered_err_y = 0
    ALPHA_NUM = 7
    ALPHA_DEN = 10

    integral_x = 0
    integral_y = 0
    INTEGRAL_LIMIT = 200

    canny_thresh1      = 50
    canny_thresh2      = 150
    approx_epsilon     = 0.04
    area_min_ratio     = 0.001
    max_angle_cos      = 0.3
    gaussian_blur_size = 5

    while True:
        clock.tick()
        img = sensor.snapshot()
        img_np = img.to_numpy_ref()

        rects = cv_lite.grayscale_find_rectangles_with_corners(
            [cam_h, cam_w], img_np,
            canny_thresh1, canny_thresh2,
            approx_epsilon,
            area_min_ratio,
            max_angle_cos,
            gaussian_blur_size
        )

        # ---- 读陀螺仪 (从 STM32) ----
        new_gz, new_gx = read_gyro(uart_stm32)
        if new_gz is not None:
            gz_dps = new_gz
            gx_dps = new_gx
            ff_x = int(gz_dps * GYRO_GAIN_X) if abs(gz_dps) >= GYRO_DEAD_ZONE_DPS else 0
            ff_y = int(gx_dps * GYRO_GAIN_Y) if abs(gx_dps) >= GYRO_DEAD_ZONE_DPS else 0

        # ---- 目标选择 + 跟踪保持 ----
        target_x = screen_center_x
        target_y = screen_center_y

        if rects:
            r = max(rects, key=lambda r: r[2] * r[3])
            area = r[2] * r[3]
            min_area = 3000 if tracking else 6000
            if area >= min_area:
                tracking = True
                track_lost = 0
                img.draw_rectangle(r[0], r[1], r[2], r[3], color=(255, 255, 255), thickness=2)
                img.draw_cross(r[4],  r[5],  color=(255, 255, 255), size=5, thickness=2)
                img.draw_cross(r[6],  r[7],  color=(255, 255, 255), size=5, thickness=2)
                img.draw_cross(r[8],  r[9],  color=(255, 255, 255), size=5, thickness=2)
                img.draw_cross(r[10], r[11], color=(255, 255, 255), size=5, thickness=2)
                target_x = (r[4] + r[8]) // 2
                target_y = (r[5] + r[9]) // 2
                last_tx = target_x
                last_ty = target_y
        elif tracking and track_lost < MAX_TRACK_LOST:
            track_lost += 1
            target_x = last_tx
            target_y = last_ty
        else:
            tracking = False

        img.draw_cross(target_x, target_y, color=(0, 0, 0), size=10, thickness=2)

        # ---- X 轴 (PI + 前馈) ----
        raw_err_x = target_x - screen_center_x
        if abs(raw_err_x) < 3:
            p_x = 0
            dir_x = 0
        else:
            filtered_err_x = (ALPHA_NUM * raw_err_x + (ALPHA_DEN - ALPHA_NUM) * filtered_err_x) // ALPHA_DEN
            p_x = filtered_err_x
            integral_x += raw_err_x
            if integral_x > INTEGRAL_LIMIT: integral_x = INTEGRAL_LIMIT
            if integral_x < -INTEGRAL_LIMIT: integral_x = -INTEGRAL_LIMIT

        total_x = p_x * KP_X + integral_x * KI_X + ff_x
        dx = int(abs(total_x) * SCALE_X)
        dir_x = 0 if total_x >= 0 else 1
        try:
            send_motor(1, dir_x, dx)
        except:
            pass

        # 绘制
        img.draw_circle(screen_center_x, screen_center_y, 4, color=(0, 0, 0), thickness=2, fill=False)
        img.draw_string_advanced(0, 0, 30, f"FPS:{clock.fps():.3f}", color=(0, 0, 0))
        if rects:
            img.draw_string_advanced(0, 40, 30, f"area:{area}", color=(0, 0, 0))

        Display.show_image(img, x=display_x, y=display_y)

        # ---- Y 轴 (PI + 前馈) ----
        raw_err_y = target_y - screen_center_y
        if abs(raw_err_y) < 3:
            p_y = 0
            dir_y = 0
        else:
            filtered_err_y = (ALPHA_NUM * raw_err_y + (ALPHA_DEN - ALPHA_NUM) * filtered_err_y) // ALPHA_DEN
            p_y = filtered_err_y
            integral_y += raw_err_y
            if integral_y > INTEGRAL_LIMIT: integral_y = INTEGRAL_LIMIT
            if integral_y < -INTEGRAL_LIMIT: integral_y = -INTEGRAL_LIMIT

        total_y = p_y * KP_Y + integral_y * KI_Y + ff_y
        dy = int(abs(total_y) * SCALE_Y)
        dir_y = 1 if total_y >= 0 else 0
        try:
            send_motor(2, dir_y, dy)
        except:
            pass

        # ---- VOFA+ 数据 ----
        send_vofa(uart_vofa, raw_err_x, dx, raw_err_y, dy)
        read_vofa_cmd(uart_vofa)

        gc.collect()

except KeyboardInterrupt:
    pass
except BaseException as e:
    sys.print_exception(e)
finally:
    if isinstance(sensor, Sensor):
        sensor.stop()
    Display.deinit()
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    time.sleep_ms(100)
    MediaManager.deinit()
