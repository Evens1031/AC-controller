import sys
import os
import math

# ==========================================
# 0. 配置区
# ==========================================
PV_BIN        = r"D:\paraview\bin"
PV_LIB        = r"D:\paraview\bin\Lib\site-packages"
FOAM_FILE     = r"D:\Pycharm\PROJECT\2025-12-10OpenfoamProject\hotRoom54x145x16\hotRoom\case.foam"
CASE_NAME     = "hotRoom"
SERVER_PORT   = 8080
FIELD_LIST    = ["T", "H"]
DEFAULT_FIELD = "T"

# ==========================================
#  切面配置（高度轴为 Y）
# ==========================================
SLICE_DEFAULT_HEIGHT = 1.0
SLICE_NORMAL         = [0, 1, 0]
SLICE_HEIGHT_MIN     = 0.0
SLICE_HEIGHT_MAX     = 3.0

# ==========================================
#  坐标查询范围
# ==========================================
PROBE_X_MIN, PROBE_X_MAX = -27.0,  27.0
PROBE_Y_MIN, PROBE_Y_MAX =   0.0,  13.0
PROBE_Z_MIN, PROBE_Z_MAX = -72.5,  72.5

# ==========================================
# 1. 魔法桥梁
# ==========================================
if hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(PV_BIN)
sys.path.insert(0, PV_LIB)

# ==========================================
# 2. 导入
# ==========================================
from trame.app import get_server
from trame.ui.vuetify import SinglePageWithDrawerLayout
from trame.widgets import html
import trame_vuetify.widgets.vuetify as vuetify
import trame_vtk.widgets.vtk as vtk_widgets
from paraview import simple, servermanager
import asyncio

# ==========================================
# 3. 初始化服务器
# ==========================================
server = get_server("My_Modern_OpenFOAM", client_type="vue2")
state, ctrl = server.state, server.controller

# ==========================================
# 4. 读取数据
# ==========================================
print("正在读取 OpenFOAM 数据，请稍候...")
reader = simple.OpenFOAMReader(registrationName=CASE_NAME, FileName=FOAM_FILE)
reader.UpdatePipeline()

try:
    time_steps = list(reader.TimestepValues)
except Exception:
    time_steps = []
if not time_steps:
    time_steps = [0.0]

max_time_index = len(time_steps) - 1
is_steady      = (max_time_index == 0)

state.time_index   = 0
state.time_value   = time_steps[0]
state.is_steady    = is_steady
state.loading      = True
state.active_field = DEFAULT_FIELD
state.step_total   = len(time_steps)
state.is_playing   = False
state.play_fps     = 5

# ── 主体显示 ──
display = simple.Show(reader)
simple.ColorBy(display, ('POINTS', DEFAULT_FIELD))
display.RescaleTransferFunctionToDataRange(True, False)
display.SetScalarBarVisibility(simple.GetActiveViewOrCreate('RenderView'), True)

view = simple.GetActiveViewOrCreate('RenderView')
view.Background          = [0.97, 0.97, 0.97]
view.BackgroundColorMode = 0
view.ViewSize            = [1920, 1080]

# ==========================================
# 4-B. 切面管线（高度截面）
# ==========================================
print("正在初始化切面滤镜...")

slice_filter = simple.Slice(registrationName="HeightSlice_1m", Input=reader)
slice_filter.SliceType        = 'Plane'
slice_filter.SliceType.Origin = [0, SLICE_DEFAULT_HEIGHT, 0]
slice_filter.SliceType.Normal = SLICE_NORMAL
slice_filter.Triangulatetheslice = False

slice_display = simple.Show(slice_filter, view)
simple.ColorBy(slice_display, ('POINTS', 'T'))
slice_display.RescaleTransferFunctionToDataRange(True, False)
slice_display.SetScalarBarVisibility(view, True)
slice_display.Visibility = 0

# ==========================================
# 4-C. 坐标探针管线（全程复用，不加入视图渲染）
# ==========================================
print("正在初始化坐标探针...")

# ProbeLocation：在空间中的一个点采样所有物理量
# 不调用 Show()，只用 Fetch() 在服务端取数，不会影响视图渲染
point_probe = simple.ProbeLocation(
    registrationName = "PointProbe",
    Input            = reader,
    ProbeType        = 'Fixed Radius Point Source',
)
point_probe.ProbeType.Center = [0.0, 1.0, 0.0]   # 初始位置（随意），查询时会覆盖
point_probe.ProbeType.Radius = 0                   # 半径 0 = 精确点采样

simple.Render()
state.loading = False

# 切面相关状态
state.show_slice      = False
state.show_slice_only = False
state.slice_height    = SLICE_DEFAULT_HEIGHT

# 坐标查询相关状态
state.probe_x      = 0.0          # 用户输入的 X
state.probe_y      = 1.0          # 用户输入的 Y
state.probe_z      = 0.0          # 用户输入的 Z
state.probe_T      = "--"         # 查询结果：温度
state.probe_H      = "--"         # 查询结果：湿度
state.probe_status = "idle"       # idle | querying | done | error
state.probe_msg    = ""           # 错误或提示信息

# ==========================================
# 5. 交互逻辑
# ==========================================

@state.change("active_field")
def update_color(active_field, **kwargs):
    simple.ColorBy(display, ('POINTS', active_field))
    display.RescaleTransferFunctionToDataRange(True, False)
    display.SetScalarBarVisibility(view, True)
    ctrl.view_update()


@state.change("time_index")
def update_time(time_index, **kwargs):
    real_time        = time_steps[int(time_index)]
    state.time_value = round(real_time, 5)
    view.ViewTime    = real_time
    simple.Render()
    ctrl.view_update()


# ── 切面：显隐切换 ──
@state.change("show_slice")
def update_slice_visibility(show_slice, **kwargs):
    slice_display.Visibility = 1 if show_slice else 0
    if not show_slice:
        state.show_slice_only = False
        display.Visibility    = 1
        display.Opacity       = 1.0
    else:
        display.Visibility = 1
        display.Opacity    = 0.25
    simple.Render()
    ctrl.view_update()


# ── 仅显示切面（隐藏所有墙壁/主体）──
@state.change("show_slice_only")
def update_slice_only(show_slice_only, **kwargs):
    if show_slice_only:
        display.Visibility = 0
    else:
        display.Visibility = 1
        display.Opacity    = 0.25
    simple.Render()
    ctrl.view_update()


# ── 切面：高度实时调整 ──
@state.change("slice_height")
def update_slice_height(slice_height, **kwargs):
    h = float(slice_height)
    origin = [0, 0, 0]
    for i, n in enumerate(SLICE_NORMAL):
        if n != 0:
            origin[i] = h
    slice_filter.SliceType.Origin = origin
    slice_display.RescaleTransferFunctionToDataRange(True, False)
    simple.Render()
    ctrl.view_update()


# ── 一键跳到 1m 高度并打开切面 ──
@ctrl.trigger("show_1m_slice")
def show_1m_slice():
    state.slice_height = SLICE_DEFAULT_HEIGHT
    state.show_slice   = True


# ── 坐标点温湿度查询 ──
@ctrl.trigger("query_point")
def query_point():
    """
    1. 范围校验
    2. 更新探针坐标 → UpdatePipeline（同步到当前时间步）
    3. servermanager.Fetch 把数据从服务端拉到本地 vtkDataSet
    4. 读取 T / H 数组的第 0 个值（即探针点的插值结果）
    5. 写回 state 让前端刷新
    """
    try:
        x = float(state.probe_x)
        y = float(state.probe_y)
        z = float(state.probe_z)
    except (TypeError, ValueError):
        state.probe_status = "error"
        state.probe_msg    = "坐标格式错误，请输入数字"
        return

    # ── 范围校验 ──
    if not (PROBE_X_MIN < x < PROBE_X_MAX):
        state.probe_status = "error"
        state.probe_msg    = f"X 超出范围（{PROBE_X_MIN} ~ {PROBE_X_MAX}）"
        return
    if not (PROBE_Y_MIN < y < PROBE_Y_MAX):
        state.probe_status = "error"
        state.probe_msg    = f"Y 超出范围（{PROBE_Y_MIN} ~ {PROBE_Y_MAX}）"
        return
    if not (PROBE_Z_MIN < z < PROBE_Z_MAX):
        state.probe_status = "error"
        state.probe_msg    = f"Z 超出范围（{PROBE_Z_MIN} ~ {PROBE_Z_MAX}）"
        return

    state.probe_status = "querying"
    state.probe_msg    = ""

    try:
        current_time = time_steps[int(state.time_index)]

        # 更新探针位置，并在当前时间步上求解
        point_probe.ProbeType.Center = [x, y, z]
        point_probe.UpdatePipeline(current_time)

        # Fetch：把 ParaView Server 端数据拉到 Python 客户端（vtkDataSet）
        vtk_data   = servermanager.Fetch(point_probe)
        point_data = vtk_data.GetPointData()

        def _read_scalar(array_name):
            """安全读取标量值，返回 (成功, 数值或说明字符串)"""
            arr = point_data.GetArray(array_name)
            if arr is None or arr.GetNumberOfValues() == 0:
                return False, "字段不存在"
            val = arr.GetValue(0)
            if math.isnan(val) or math.isinf(val):
                return False, "坐标位于网格之外"
            return True, val

        ok_T, T_val = _read_scalar('T')
        ok_H, H_val = _read_scalar('H')

        state.probe_T = f"{T_val:.4f} K"  if ok_T else T_val
        state.probe_H = f"{H_val:.6f}"    if ok_H else H_val
        state.probe_status = "done"

    except Exception as e:
        state.probe_status = "error"
        state.probe_msg    = f"查询失败：{e}"
        state.probe_T      = "--"
        state.probe_H      = "--"


# ── 播放控制 ──
async def _play_loop():
    while state.is_playing:
        next_index = int(state.time_index) + 1
        if next_index > max_time_index:
            next_index = 0
        real_time        = time_steps[next_index]
        state.time_index = next_index
        state.time_value = round(real_time, 5)
        view.ViewTime    = real_time
        simple.Render()
        ctrl.view_update()
        await asyncio.sleep(1.0 / max(1, int(state.play_fps)))

@ctrl.trigger("toggle_play")
def toggle_play():
    if state.is_playing:
        state.is_playing = False
    else:
        state.is_playing = True
        loop = asyncio.get_event_loop()
        loop.create_task(_play_loop())

@ctrl.trigger("stop_play")
def stop_play():
    state.is_playing = False
    state.time_index = 0
    state.time_value = time_steps[0]
    view.ViewTime    = time_steps[0]
    simple.Render()
    ctrl.view_update()

# ==========================================
# 6. 颜色常量（浅白主题）
# ==========================================
BG_PAGE    = "#f5f7fa"
BG_CARD    = "#eef2f8"
BG_CARD2   = "#edf7f0"
BORDER     = "#d0d7e3"
BORDER2    = "#a8d5b5"
BLUE       = "#2979ff"
BLUE_LIGHT = "#e3edff"
BLUE_MID   = "#90b8ff"
GREEN      = "#00a67e"
GREEN_LIGHT= "#e0f5ee"
GREEN_MID  = "#7ecfb0"
TEXT       = "#1a1a2e"
TEXT_MUTE  = "#7a8394"

# 坐标查询专用色（紫色系）
PURPLE       = "#7c3aed"
PURPLE_LIGHT = "#f3eeff"
PURPLE_MID   = "#c4b5fd"
PURPLE_DARK  = "#5b21b6"
BG_CARD3     = "#f5f0ff"
BORDER3      = "#d8b4fe"

# ==========================================
# 7. UI 布局
# ==========================================
with SinglePageWithDrawerLayout(server) as layout:
    server.state.trame__theme_dark = False

    # ---------- 顶栏 ----------
    layout.icon.click = ctrl.view_reset_camera
    layout.title.set_text("CFD Visualization")

    with layout.toolbar:
        vuetify.VSpacer()
        vuetify.VChip(
            "✂  1m 截面激活",
            x_small=True,
            v_show="show_slice",
            color=GREEN_LIGHT,
            text_color=GREEN,
            style=f"border:1px solid {GREEN_MID}; font-size:10px; font-weight:600; letter-spacing:.06em;",
            classes="mr-2",
        )
        vuetify.VChip(
            "● Live",
            x_small=True,
            color=BLUE_LIGHT,
            text_color=BLUE,
            style=f"border:1px solid {BLUE_MID}; font-size:10px; font-weight:600; letter-spacing:.06em;",
            classes="mr-3",
        )

    # ---------- 侧边抽屉 ----------
    with layout.drawer as drawer:
        drawer.width = 290
        drawer.color = BG_PAGE

        # ── 物理场 ──
        html.Div(
            "物理场",
            style=(
                f"font-size:11px; font-weight:600; letter-spacing:.1em;"
                f"text-transform:uppercase; color:{TEXT};"
                f"padding:20px 16px 8px;"
            ),
        )
        with vuetify.VBtnToggle(
            v_model=("active_field", DEFAULT_FIELD),
            mandatory=True,
            color=BLUE,
            style="background:transparent; padding:0 16px; gap:8px; width:100%;",
        ):
            vuetify.VBtn(
                "🌡  温度 T",
                value="T",
                style=(
                    f"flex:1; height:42px; border-radius:8px;"
                    f"border:1px solid {BLUE_MID}; background:{BLUE_LIGHT};"
                    f"color:{TEXT}; font-size:13px; font-weight:500;"
                    f"text-transform:none; letter-spacing:0;"
                ),
            )
            vuetify.VBtn(
                "💧  湿度 H",
                value="H",
                style=(
                    f"flex:1; height:42px; border-radius:8px;"
                    f"border:1px solid {BLUE_MID}; background:{BLUE_LIGHT};"
                    f"color:{TEXT}; font-size:13px; font-weight:500;"
                    f"text-transform:none; letter-spacing:0;"
                ),
            )

        # ── 时间步卡片 ──
        with vuetify.VCard(
            v_show="!is_steady",
            flat=True,
            style=(
                f"background:{BG_CARD}; border:1px solid {BORDER};"
                f"border-radius:10px; margin:14px 16px 0; padding:14px;"
            ),
        ):
            with vuetify.VRow(no_gutters=True, align="center",
                              style="margin-bottom:6px;"):
                html.Span(
                    "当前时刻",
                    style=f"font-size:10px; font-weight:600; color:{TEXT}; text-transform:uppercase; letter-spacing:.1em;",
                )
                vuetify.VSpacer()
                html.Span(
                    "step {{ time_index + 1 }} / {{ step_total }}",
                    style=f"font-size:10px; color:{TEXT_MUTE};",
                )
            html.Div(
                style=(
                    f"font-size:24px; font-weight:600; color:{BLUE};"
                    f"font-variant-numeric:tabular-nums; margin-bottom:10px;"
                ),
                __properties=[("innerHTML", "innerHTML")],
                innerHTML=(
                    "{{ time_value }}"
                    f"<span style='font-size:12px;color:{TEXT_MUTE};margin-left:3px'>s</span>"
                ),
            )
            vuetify.VSlider(
                v_model=("time_index", 0),
                min=0, max=max_time_index, step=1,
                color=BLUE, track_color=BORDER, thumb_color=BLUE,
                hide_details=True, dense=True,
            )

        # ── 播放控制卡片 ──
        with vuetify.VCard(
            v_show="!is_steady",
            flat=True,
            style=(
                f"background:{BG_CARD}; border:1px solid {BORDER};"
                f"border-radius:10px; margin:12px 16px 0; padding:14px;"
            ),
        ):
            html.Div(
                "播放控制",
                style=(
                    f"font-size:10px; font-weight:600; color:{TEXT};"
                    f"text-transform:uppercase; letter-spacing:.1em; margin-bottom:12px;"
                ),
            )
            with vuetify.VRow(no_gutters=True, style="gap:8px; margin-bottom:12px;"):
                with vuetify.VBtn(
                    style=(
                        f"flex:2; height:42px; border-radius:8px;"
                        f"border:1px solid {BLUE_MID}; background:{BLUE_LIGHT};"
                        f"color:{TEXT}; font-size:13px; font-weight:500;"
                        f"text-transform:none; letter-spacing:0;"
                    ),
                    click="trigger('toggle_play')",
                    elevation=0,
                ):
                    vuetify.VIcon(
                        "{{ is_playing ? 'mdi-pause' : 'mdi-play' }}",
                        left=True, small=True,
                        style=f"color:{BLUE};",
                    )
                    html.Span("{{ is_playing ? '暂停' : '播放' }}")

                with vuetify.VBtn(
                    style=(
                        f"flex:1; height:42px; border-radius:8px;"
                        f"border:1px solid {BORDER}; background:white;"
                        f"color:{TEXT}; font-size:13px; font-weight:500;"
                        f"text-transform:none; letter-spacing:0;"
                    ),
                    click="trigger('stop_play')",
                    elevation=0,
                ):
                    vuetify.VIcon("mdi-stop", left=True, small=True,
                                  style=f"color:{TEXT_MUTE};")
                    html.Span("停止")

            with vuetify.VRow(no_gutters=True, align="center",
                              style="margin-bottom:4px;"):
                html.Span(
                    "播放速度",
                    style=f"font-size:10px; font-weight:600; color:{TEXT}; text-transform:uppercase; letter-spacing:.1em;",
                )
                vuetify.VSpacer()
                html.Span(
                    "{{ play_fps }} fps",
                    style=f"font-size:11px; font-weight:600; color:{BLUE};",
                )
            vuetify.VSlider(
                v_model=("play_fps", 5),
                min=1, max=24, step=1,
                color=BLUE, track_color=BORDER, thumb_color=BLUE,
                hide_details=True, dense=True,
            )

        vuetify.VDivider(style=f"border-color:{BORDER}; margin:14px 0;")

        # ════════════════════════════════════════════
        # ── 水平截面温度分析卡片 ──
        # ════════════════════════════════════════════
        html.Div(
            "截面温度分析",
            style=(
                f"font-size:11px; font-weight:600; letter-spacing:.1em;"
                f"text-transform:uppercase; color:{TEXT};"
                f"padding:0 16px 8px;"
            ),
        )
        with vuetify.VCard(
            flat=True,
            style=(
                f"background:{BG_CARD2}; border:1px solid {BORDER2};"
                f"border-radius:10px; margin:0 16px; padding:14px;"
            ),
        ):
            html.Div(
                "在模型中插入水平切面，可视化指定高度处的温度场分布。",
                style=(
                    f"font-size:11px; color:{TEXT_MUTE}; line-height:1.5;"
                    f"margin-bottom:12px;"
                ),
            )
            with vuetify.VBtn(
                block=True,
                style=(
                    f"height:46px; border-radius:8px; margin-bottom:10px;"
                    f"border:1px solid {GREEN_MID};"
                    f"font-size:13px; font-weight:600;"
                    f"text-transform:none; letter-spacing:0;"
                ),
                color=("show_slice ? '" + GREEN + "' : '" + GREEN_LIGHT + "'",),
                dark=("show_slice", False),
                click="trigger('show_1m_slice')",
                elevation=0,
            ):
                vuetify.VIcon("mdi-layers-outline", left=True, small=True)
                html.Span("显示 1 m 高度温度截面")

            with vuetify.VBtn(
                v_show="show_slice",
                block=True,
                outlined=True,
                style=(
                    f"height:38px; border-radius:8px; margin-bottom:10px;"
                    f"border:1px solid {BORDER2}; background:white;"
                    f"color:{TEXT_MUTE}; font-size:12px; font-weight:500;"
                    f"text-transform:none; letter-spacing:0;"
                ),
                click="show_slice = false",
                elevation=0,
            ):
                vuetify.VIcon("mdi-eye-off-outline", left=True, small=True)
                html.Span("隐藏截面 / 恢复实体")

            with vuetify.VBtn(
                v_show="show_slice",
                block=True,
                style=(
                    f"height:42px; border-radius:8px; margin-bottom:12px;"
                    f"border:1px solid #b06000;"
                    f"font-size:13px; font-weight:600;"
                    f"text-transform:none; letter-spacing:0;"
                ),
                color=("show_slice_only ? '#e65100' : '#fff3e0'",),
                dark=("show_slice_only", False),
                click="show_slice_only = !show_slice_only",
                elevation=0,
            ):
                vuetify.VIcon(
                    "{{ show_slice_only ? 'mdi-wall' : 'mdi-wall-sconce-flat-variant' }}",
                    left=True, small=True,
                )
                html.Span("{{ show_slice_only ? '恢复显示墙壁' : '隐藏墙壁，仅看截面' }}")

            with vuetify.VCard(
                v_show="show_slice",
                flat=True,
                style=(
                    f"background:rgba(0,166,126,0.06); border:1px dashed {GREEN_MID};"
                    f"border-radius:8px; padding:10px 12px;"
                ),
            ):
                with vuetify.VRow(no_gutters=True, align="center",
                                  style="margin-bottom:4px;"):
                    html.Span(
                        "截面高度",
                        style=f"font-size:10px; font-weight:600; color:{TEXT}; text-transform:uppercase; letter-spacing:.1em;",
                    )
                    vuetify.VSpacer()
                    html.Span(
                        "{{ parseFloat(slice_height).toFixed(2) }} m",
                        style=f"font-size:12px; font-weight:700; color:{GREEN};",
                    )
                vuetify.VSlider(
                    v_model=("slice_height", SLICE_DEFAULT_HEIGHT),
                    min=SLICE_HEIGHT_MIN, max=SLICE_HEIGHT_MAX, step=0.05,
                    color=GREEN, track_color=BORDER2, thumb_color=GREEN,
                    hide_details=True, dense=True,
                )
                html.Div(
                    "💡 拖动滑块可实时调整截面位置",
                    style=f"font-size:10px; color:{TEXT_MUTE}; margin-top:6px;",
                )

        vuetify.VDivider(style=f"border-color:{BORDER}; margin:14px 0;")

        # ════════════════════════════════════════════
        # ── 新增：坐标点温湿度查询卡片（紫色主题）──
        # ════════════════════════════════════════════
        html.Div(
            "坐标点查询",
            style=(
                f"font-size:11px; font-weight:600; letter-spacing:.1em;"
                f"text-transform:uppercase; color:{TEXT};"
                f"padding:0 16px 8px;"
            ),
        )
        with vuetify.VCard(
            flat=True,
            style=(
                f"background:{BG_CARD3}; border:1px solid {BORDER3};"
                f"border-radius:10px; margin:0 16px; padding:14px;"
            ),
        ):
            html.Div(
                "输入空间坐标，自动获取该点的温度与湿度值。",
                style=(
                    f"font-size:11px; color:{TEXT_MUTE}; line-height:1.5;"
                    f"margin-bottom:12px;"
                ),
            )

            # ── X 输入框 ──
            vuetify.VTextField(
                v_model=("probe_x", 0.0),
                label="X 坐标",
                suffix="m",
                hint=f"{PROBE_X_MIN} ~ {PROBE_X_MAX}",
                persistent_hint=True,
                type="number",
                dense=True,
                outlined=True,
                color=PURPLE,
                style="margin-bottom:6px;",
            )

            # ── Y 输入框 ──
            vuetify.VTextField(
                v_model=("probe_y", 1.0),
                label="Y 坐标（高度）",
                suffix="m",
                hint=f"{PROBE_Y_MIN} ~ {PROBE_Y_MAX}",
                persistent_hint=True,
                type="number",
                dense=True,
                outlined=True,
                color=PURPLE,
                style="margin-bottom:6px;",
            )

            # ── Z 输入框 ──
            vuetify.VTextField(
                v_model=("probe_z", 0.0),
                label="Z 坐标",
                suffix="m",
                hint=f"{PROBE_Z_MIN} ~ {PROBE_Z_MAX}",
                persistent_hint=True,
                type="number",
                dense=True,
                outlined=True,
                color=PURPLE,
                style="margin-bottom:10px;",
            )

            # ── 查询按钮 ──
            with vuetify.VBtn(
                block=True,
                style=(
                    f"height:44px; border-radius:8px; margin-bottom:12px;"
                    f"font-size:13px; font-weight:600;"
                    f"text-transform:none; letter-spacing:0;"
                ),
                color=PURPLE,
                dark=True,
                click="trigger('query_point')",
                loading=("probe_status === 'querying'",),
                elevation=0,
            ):
                vuetify.VIcon("mdi-map-marker-radius-outline", left=True, small=True)
                html.Span("查询该坐标的温湿度")

            # ── 错误提示（仅在 error 状态显示）──
            with vuetify.VAlert(
                v_show="probe_status === 'error'",
                type="error",
                dense=True,
                text=True,
                style="border-radius:8px; font-size:12px; margin-bottom:10px;",
            ):
                html.Span("{{ probe_msg }}")

            # ── 结果展示区（仅在 done 状态显示）──
            with vuetify.VCard(
                v_show="probe_status === 'done'",
                flat=True,
                style=(
                    f"background:white; border:1px solid {BORDER3};"
                    f"border-radius:8px; padding:12px;"
                ),
            ):
                # 查询坐标回显
                html.Div(
                    style=f"font-size:10px; color:{TEXT_MUTE}; margin-bottom:8px;",
                    __properties=[("innerHTML", "innerHTML")],
                    innerHTML=(
                        f"<span style='font-weight:600;color:{PURPLE};'>📍 查询坐标</span>"
                        "　X={{ parseFloat(probe_x).toFixed(2) }}"
                        "　Y={{ parseFloat(probe_y).toFixed(2) }}"
                        "　Z={{ parseFloat(probe_z).toFixed(2) }}"
                    ),
                )

                vuetify.VDivider(style=f"border-color:{BORDER3}; margin-bottom:8px;")

                # 温度结果行
                with vuetify.VRow(no_gutters=True, align="center",
                                  style="margin-bottom:6px;"):
                    html.Span(
                        "🌡 温度 T",
                        style=f"font-size:12px; font-weight:600; color:{TEXT};",
                    )
                    vuetify.VSpacer()
                    html.Span(
                        "{{ probe_T }}",
                        style=(
                            f"font-size:15px; font-weight:700;"
                            f"color:{PURPLE}; font-variant-numeric:tabular-nums;"
                        ),
                    )

                # 湿度结果行
                with vuetify.VRow(no_gutters=True, align="center"):
                    html.Span(
                        "💧 湿度 H",
                        style=f"font-size:12px; font-weight:600; color:{TEXT};",
                    )
                    vuetify.VSpacer()
                    html.Span(
                        "{{ probe_H }}",
                        style=(
                            f"font-size:15px; font-weight:700;"
                            f"color:{PURPLE}; font-variant-numeric:tabular-nums;"
                        ),
                    )

                vuetify.VDivider(style=f"border-color:{BORDER3}; margin:8px 0 6px;")

                # 当前时间步提示
                html.Div(
                    style=f"font-size:10px; color:{TEXT_MUTE};",
                    __properties=[("innerHTML", "innerHTML")],
                    innerHTML="采样时刻：<b>{{ time_value }} s</b>（步 {{ time_index + 1 }} / {{ step_total }}）",
                )

        vuetify.VDivider(style=f"border-color:{BORDER}; margin:14px 0;")

        # ── 重置视角 ──
        with vuetify.VBtn(
            block=True,
            outlined=True,
            style=(
                f"margin:0 16px; width:calc(100% - 32px); height:42px;"
                f"border:1px solid {BLUE_MID}; background:{BLUE_LIGHT};"
                f"color:{TEXT}; font-size:13px; font-weight:500;"
                f"text-transform:none; letter-spacing:0;"
            ),
            elevation=0,
            click=ctrl.view_reset_camera,
        ):
            vuetify.VIcon("mdi-camera-retake", left=True, small=True,
                          style=f"color:{BLUE};")
            html.Span("重置 3D 视角")

    # ---------- 主内容区 ----------
    with layout.content:
        with vuetify.VOverlay(
            v_model=("loading", True),
            absolute=True,
            opacity="0.9",
            color="#f5f7fa",
            z_index=10,
        ):
            with vuetify.VCol(align="center"):
                vuetify.VProgressCircular(
                    indeterminate=True, color=BLUE, size=56, width=3,
                )
                html.Div(
                    "正在加载仿真数据，请稍候...",
                    style=f"font-size:14px; color:{TEXT_MUTE}; margin-top:16px;",
                )

        with vuetify.VContainer(fluid=True, classes="pa-0 fill-height"):
            html_view = vtk_widgets.VtkRemoteView(
                view,
                interactive_ratio=1,
                still_ratio=1,
                interactive_quality=85,
                still_quality=100,
            )
            ctrl.view_update       = html_view.update
            ctrl.view_reset_camera = html_view.reset_camera

# ==========================================
# 8. 启动
# ==========================================
if __name__ == "__main__":
    print(f"一切准备就绪！正在启动，端口：{SERVER_PORT}")
    server.start(port=SERVER_PORT)
