"""
================================================================================
空调逆向控制预测系统 — 逆向预测脚本（含详细注释）
================================================================================

【核心思路：方案一 = 正向模型 + 逆向优化】

  传统做法是直接训练一个"逆向模型"：输入目标温湿度 → 输出空调设定值。
  但这样做有一个根本缺陷：同样的目标，在不同的初始状态/季节/时长下，
  空调设定值是不一样的，数据分布极度不稳定，模型很难泛化。

  本方案的做法是：
    ① 训练正向模型（稳定、物理意义明确）：
          [当前状态 + 空调设定 + 时长] → 预测x小时后的车间温湿度

    ② 逆向时，把正向模型当作黑盒函数：
          固定所有已知条件，只让"空调送风温湿度"作为自由变量，
          用数值优化算法搜索使预测值最接近目标值的那个设定。

【文件依赖】
  models.pkl       — 训练好的模型文件，由 train.py 生成
  scipy            — 提供 L-BFGS-B 数值优化算法
  xgboost          — 加载正向预测模型

【用法】
  python ac_inverse_predict.py                # 运行示例
  python ac_inverse_predict.py --interactive  # 交互式输入模式
================================================================================
"""

import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')
from scipy.optimize import minimize   # 数值优化核心库


# ================================================================================
# 第一部分：模型加载
# ================================================================================

MODEL_PATH = 'model/models.pkl'

def load_models(path=MODEL_PATH):
    """
    从磁盘加载训练好的模型文件。

    models.pkl 中打包了三个对象：
      - model_temp : XGBRegressor，预测 x 小时后的车间温度
      - model_hum  : XGBRegressor，预测 x 小时后的车间湿度
      - le         : LabelEncoder，将房间名('K18'~'K22')映射为整数(0~4)
                     预测时必须用与训练时同一个 le，否则编码会对不上

    返回: (model_temp, model_hum, le) 三元组
    """
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    return obj['model_temp'], obj['model_hum'], obj['le']


# ================================================================================
# 第二部分：特征向量构造
# ================================================================================

def make_feature(cur_room_temp, cur_room_hum,
                 supply_temp, supply_hum,
                 return_temp, return_hum,
                 fresh_temp, fresh_hum,
                 hour, month, x_hours, room_enc):
    """
    将所有输入参数组装成模型所需的 14 维特征向量。

    【特征顺序必须与训练时完全一致】
    XGBoost 模型在训练时按固定列顺序学习，预测时输入顺序不对就会错位。
    这里的顺序与 train.py 中 FEATURE_COLS 列表完全对应。

    【时间的周期编码】
    小时 (0~23) 和月份 (1~12) 不能直接作为数字特征，因为：
      - 数字 23 和 0 差值为 23，但"23点"和"0点"在时间上只差1小时
      - 数字 12 和 1 差值为 11，但"12月"和"1月"也只差1个月
    用 sin/cos 双特征做周期编码，能让模型正确感知时间的"循环性"：
      hour=0  → sin=0.000, cos=1.000
      hour=6  → sin=1.000, cos=0.000
      hour=12 → sin=0.000, cos=-1.000
      hour=18 → sin=-1.000, cos=0.000
      hour=23 → sin=-0.259, cos=0.966  ← 与 hour=0 在几何上很接近 ✓

    参数说明:
      cur_room_temp : 当前车间温度 (°C)
      cur_room_hum  : 当前车间湿度 (%)
      supply_temp   : 空调送风温度 (°C)  ← 逆向优化时，这两个是待搜索的变量
      supply_hum    : 空调送风湿度 (%)  ←
      return_temp   : 当前回风温度 (°C)
      return_hum    : 当前回风湿度 (%)
      fresh_temp    : 室外/新风温度 (°C)
      fresh_hum     : 室外/新风湿度 (%)
      hour          : 当前时刻 (0~23 整数)
      month         : 当前月份 (1~12 整数)
      x_hours       : 预测步长（小时）
      room_enc      : 房间编号的整数编码（由 le.transform 转换）

    返回: shape=(1, 14) 的 numpy 数组，供 XGBoost 的 predict() 使用
    """
    return np.array([[
        cur_room_temp,                           # 特征 1：当前车间温度
        cur_room_hum,                            # 特征 2：当前车间湿度
        supply_temp,                             # 特征 3：送风温度（优化变量）
        supply_hum,                              # 特征 4：送风湿度（优化变量）
        return_temp,                             # 特征 5：回风温度
        return_hum,                              # 特征 6：回风湿度
        fresh_temp,                              # 特征 7：新风温度
        fresh_hum,                               # 特征 8：新风湿度
        np.sin(2 * np.pi * hour / 24),           # 特征 9：小时 sin 编码
        np.cos(2 * np.pi * hour / 24),           # 特征10：小时 cos 编码
        np.sin(2 * np.pi * month / 12),          # 特征11：月份 sin 编码
        np.cos(2 * np.pi * month / 12),          # 特征12：月份 cos 编码
        x_hours,                                 # 特征13：预测时长（小时）
        room_enc                                 # 特征14：房间编号（整数）
    ]])
#直接用数字（比如 hour=23）会让模型认为23点和0点差距很大，但它们实际上只差1小时。sin/cos 把时间映射到圆上，23点和0点在圆上挨得很近
# ，模型就能正确理解时间的连续性。一个 sin 不够用，因为 hour=0 和 hour=12 的 sin 值都是0，加上 cos 才能把它们区分开。


# ================================================================================
# 第三部分：正向预测（直接使用模型）
# ================================================================================

def forward_predict(model_temp, model_hum, le,
                    cur_room_temp, cur_room_hum,
                    supply_temp, supply_hum,
                    return_temp, return_hum,
                    fresh_temp, fresh_hum,
                    hour, month, x_hours, room):
    """
    正向预测：已知空调送风设定 → 预测 x 小时后的车间温湿度。

    这是"正常方向"的模型推断，直接调用 XGBoost 预测即可。
    可用于：验证某个空调设定的效果，或与逆向预测结果做对比。

    示例：
      设定送风温度20°C、湿度55%，4小时后车间会变成多少？
      → forward_predict(..., supply_temp=20, supply_hum=55, x_hours=4, ...)

    返回: (pred_temp, pred_hum) 元组，单位分别为 °C 和 %
    """
    # 将房间名字符串转为整数编码
    # le.transform() 返回数组，取 [0] 得到单个整数
    room_enc = le.transform([room])[0]

    # 组装特征向量
    feat = make_feature(cur_room_temp, cur_room_hum,
                        supply_temp, supply_hum,
                        return_temp, return_hum,
                        fresh_temp, fresh_hum,
                        hour, month, x_hours, room_enc)

    # 调用两个模型分别预测，predict() 返回数组，取 [0] 得到标量
    pred_temp = model_temp.predict(feat)[0]
    pred_hum  = model_hum.predict(feat)[0]

    return round(pred_temp, 2), round(pred_hum, 2)


# ================================================================================
# 第四部分：逆向预测（核心算法）
# ================================================================================

def inverse_predict(model_temp, model_hum, le,
                    cur_room_temp, cur_room_hum,
                    return_temp, return_hum,
                    fresh_temp, fresh_hum,
                    hour, month, x_hours, room,
                    target_temp, target_hum,
                    temp_weight=1.0, hum_weight=0.5):
    """
    逆向预测：给定目标温湿度 → 求当前最优空调送风设定值。

    【算法原理】
    把正向模型 f(送风温度, 送风湿度) → (车间温度, 车间湿度) 看作黑盒函数，
    通过最小化以下损失函数，反推出最优的空调送风设定：

        L(送风温度, 送风湿度) =
            temp_weight × (预测车间温度 - 目标车间温度)²
          + hum_weight  × (预测车间湿度 - 目标车间湿度)²

    这是一个有约束的连续优化问题（送风参数有物理上下界）。

    【为什么用加权平方和作为损失函数】
    - 平方：让误差大的情况受到更强的惩罚，驱使优化器优先消除大误差
    - 加权：温度精度通常比湿度更重要（temp_weight=1.0 > hum_weight=0.5），
            可以根据实际需求调整权重比例
    - 两个目标合成一个标量：方便单目标优化算法处理

    【多起点策略 — 为什么不直接优化一次】
    L-BFGS-B 是局部优化算法，只能找到从起始点出发的局部最优解。
    XGBoost 预测面是非凸的（即有多个"山谷"），不同起点可能收敛到不同的谷。
    用5个不同起点分别跑一次优化，取损失最小的结果，
    可以大幅降低陷入次优解的概率，相当于一个简单的全局搜索策略。

    参数:
      model_temp   : 温度预测模型（XGBRegressor）
      model_hum    : 湿度预测模型（XGBRegressor）
      le           : 房间名编码器（LabelEncoder）
      cur_room_temp: 当前车间温度 (°C)
      cur_room_hum : 当前车间湿度 (%)
      return_temp  : 当前回风温度 (°C)
      return_hum   : 当前回风湿度 (%)
      fresh_temp   : 室外/新风温度 (°C)
      fresh_hum    : 室外/新风湿度 (%)
      hour         : 当前时刻 (0~23)
      month        : 当前月份 (1~12)
      x_hours      : 期望在多少小时后达到目标（支持 1~12）
      room         : 房间编号字符串，如 'K18'
      target_temp  : 目标车间温度 (°C)
      target_hum   : 目标车间湿度 (%)
      temp_weight  : 温度误差在损失函数中的权重（默认1.0）
      hum_weight   : 湿度误差在损失函数中的权重（默认0.5）

    返回: dict，包含推荐送风设定、预测达到效果、与目标的误差
    """

    # ── 步骤1：房间编码 ────────────────────────────────────────────────────────
    # 将 'K18' 等字符串转为模型能处理的整数
    room_enc = le.transform([room])[0]

    # ── 步骤2：定义损失函数（目标函数）────────────────────────────────────────
    def objective(x):
        """
        优化器每次迭代都会调用这个函数，询问"当送风参数为 x 时，损失是多少"。

        参数 x: 长度为2的数组，x[0]=送风温度, x[1]=送风湿度
        返回: 标量损失值（越小代表这组送风参数越接近目标）

        【内部流程】
          1. 取出当前迭代的送风温度 st、送风湿度 sh
          2. 用所有已知条件 + (st, sh) 组装特征向量
          3. 调用正向模型预测 x 小时后的车间温湿度
          4. 计算加权平方误差并返回
        """
        st, sh = x[0], x[1]  # 解包：送风温度、送风湿度

        # 组装特征，注意其余条件（当前状态、回风、新风、时间、时长）全部固定
        # 只有 st 和 sh 随优化迭代变化
        feat = make_feature(
            cur_room_temp, cur_room_hum,
            st, sh,                          # ← 待优化的两个变量
            return_temp, return_hum,
            fresh_temp, fresh_hum,
            hour, month, x_hours, room_enc
        )

        # 正向模型预测：这组送风参数会导致 x 小时后车间变成什么状态
        pt = model_temp.predict(feat)[0]     # 预测车间温度
        ph = model_hum.predict(feat)[0]      # 预测车间湿度

        # 计算加权平方损失：预测值越接近目标值，损失越小
        # temp_weight=1.0, hum_weight=0.5 意味着温度精度优先
        loss = temp_weight * (pt - target_temp) ** 2 \
             + hum_weight  * (ph - target_hum)  ** 2
        return loss

    # ── 步骤3：定义参数边界约束 ────────────────────────────────────────────────
    # 物理上合理的送风温湿度范围，防止优化器搜索到不现实的值
    # 格式：[(变量1下界, 变量1上界), (变量2下界, 变量2上界)]
    bounds = [
        (5, 35),    # 送风温度：5°C（供暖季最低）~ 35°C（制冷季最高）
        (20, 95),   # 送风湿度：20%（极干燥）~ 95%（接近饱和）
    ]

    # ── 步骤4：设定多个优化起点 ────────────────────────────────────────────────
    # 5个起点覆盖不同的"猜测策略"，增加找到全局最优的概率：
    init_points = [
        # 起点1：保守估计 — 从当前车间状态出发
        #   假设空调设定和当前车间状态相似，适合目标和现状相差不大的场景
        [cur_room_temp, cur_room_hum],

        # 起点2：积极降温/加湿 — 目标偏低偏湿方向
        #   如果要降温，送风往往需要比目标低；如果要加湿，送风需要比目标湿
        #   偏移量 ±3°C / ±10% 是根据经验设定的合理范围
        [target_temp - 3, target_hum + 10],

        # 起点3：积极升温/除湿 — 目标偏高偏干方向
        #   与起点2方向相反，覆盖另一侧的搜索空间
        [target_temp + 3, target_hum - 10],

        # 起点4：直接从目标出发
        #   如果系统响应比较线性，送风设定接近目标值是合理的初始猜测
        [target_temp, target_hum],

        # 起点5：中性经验值
        #   20°C / 55% 是常见的舒适空调送风参数，作为"万能"备选起点
        [20.0, 55.0],
    ]

    # ── 步骤5：多起点优化，取最优结果 ─────────────────────────────────────────
    best = None  # 记录所有起点中损失最小的优化结果

    for x0 in init_points:
        # 将初始点裁剪到合法范围内，防止越界
        # np.clip(value, min, max)：小于 min 则取 min，大于 max 则取 max
        x0 = [
            np.clip(x0[0], bounds[0][0], bounds[0][1]),  # 温度裁剪到 [5, 35]
            np.clip(x0[1], bounds[1][0], bounds[1][1]),  # 湿度裁剪到 [20, 95]
        ]

        # 调用 scipy 的 minimize 进行单次优化
        res = minimize(
            objective,           # 损失函数
            x0,                  # 本轮起始点
            method='L-BFGS-B',   # 优化算法（详见下方注释）
            bounds=bounds,       # 参数边界约束
            options={
                'maxiter': 1000, # 最大迭代次数，防止无限循环
                'ftol': 1e-12,   # 函数值收敛精度：两次迭代损失变化 < 1e-12 则停止
                                 # 设得非常小是为了让优化尽量精确
            }
        )
        # 更新最优结果：保留损失最小的那次优化结果
        if best is None or res.fun < best.fun:
            best = res

    """
    【L-BFGS-B 算法说明】

    L-BFGS-B（Limited-memory Broyden–Fletcher–Goldfarb–Shanno with Bounds）
    是一种拟牛顿优化算法，专门为有边界约束的连续优化问题设计。

    "拟牛顿"的含义：
      - 牛顿法用损失函数的二阶导数（Hessian 矩阵）来判断"弯曲程度"，
        从而决定每步走多远、走哪个方向，收敛速度很快。
      - 但精确计算 Hessian 矩阵代价很大（需要 n² 次运算）。
      - L-BFGS 只用历史梯度信息来"近似估计" Hessian，
        用固定数量的历史步骤（"Limited-memory"）节省内存。

    "B"的含义：
      - Bounds，原生支持参数的上下界约束，不需要额外的罚函数处理。

    为什么选 L-BFGS-B 而不是其他方法：
      ① 有边界约束（送风温湿度有物理范围限制）→ 排除无约束算法
      ② 特征空间维度低（只有2个优化变量）→ 不需要进化算法等全局搜索方法
      ③ 目标函数是连续可导的（XGBoost 输出是连续值）→ 梯度算法适用
      ④ 收敛速度快，每次调用只需几十到几百次迭代 → 适合实时预测
    """

    # 从最优结果中提取推荐的送风参数
    opt_st = best.x[0]   # 最优送风温度
    opt_sh = best.x[1]   # 最优送风湿度

    # ── 步骤6：最终验证 ────────────────────────────────────────────────────────
    # 用最优参数再做一次正向预测，得到"如果按推荐设定执行，预计达到的效果"
    # 这一步是为了输出结果，与优化过程中 objective() 的调用在逻辑上相同
    feat = make_feature(
        cur_room_temp, cur_room_hum,
        opt_st, opt_sh,
        return_temp, return_hum,
        fresh_temp, fresh_hum,
        hour, month, x_hours, room_enc
    )
    final_t = model_temp.predict(feat)[0]  # 最终预测车间温度
    final_h = model_hum.predict(feat)[0]   # 最终预测车间湿度

    # ── 步骤7：组装并返回结果字典 ──────────────────────────────────────────────
    return {
        'room':     room,       # 房间编号
        'x_hours':  x_hours,    # 预测时长

        # 输入的当前状态（供展示用，不参与计算）
        'cur_room_temp': cur_room_temp,
        'cur_room_hum':  cur_room_hum,

        # 输入的目标温湿度（供展示用）
        'target_temp': target_temp,
        'target_hum':  target_hum,

        # 核心输出：推荐的空调送风设定
        'recommended_supply_temp': round(opt_st, 1),  # 保留1位小数，符合空调面板精度
        'recommended_supply_hum':  round(opt_sh, 1),

        # 按推荐设定执行后，模型预计 x 小时后的车间状态
        'predicted_room_temp': float(round(final_t, 2)),
        'predicted_room_hum':  float(round(final_h, 2)),

        # 预测值与目标值的差距，越小越好
        'temp_error': round(abs(final_t - target_temp), 3),
        'hum_error':  round(abs(final_h - target_hum), 3),
    }


# ================================================================================
# 第五部分：结果打印
# ================================================================================

def print_result(result):
    """
    将逆向预测结果格式化打印到终端。
    """
    print("\n" + "═" * 50)
    print(f"  房间: {result['room']}  |  预测时长: {result['x_hours']} 小时")
    print("═" * 50)
    print(f"  当前状态:  温度 {result['cur_room_temp']}°C  湿度 {result['cur_room_hum']}%")
    print(f"  目标状态:  温度 {result['target_temp']}°C  湿度 {result['target_hum']}%")
    print("─" * 50)
    print(f"  ✅ 建议空调送风设定:")
    print(f"     送风温度: {result['recommended_supply_temp']} °C")
    print(f"     送风湿度: {result['recommended_supply_hum']} %")
    print("─" * 50)
    print(f"  预计达到效果:")
    print(f"     预测温度: {result['predicted_room_temp']:.2f}°C ")
    print(f"     预测湿度: {result['predicted_room_hum']:.1f}%   ")
    print("─" * 50)
    print(f"  预计误差:")
    print(f"     温度误差: {result['temp_error']:.2f}°C  ")
    print(f"     湿度误差: {result['hum_error']:.1f}%  ")
    print("═" * 50)


# ================================================================================
# 第六部分：交互式命令行模式
# ================================================================================

def interactive_mode(model_temp, model_hum, le):
    """
    交互式输入模式：引导用户逐项输入参数，完成一次逆向预测。

    """
    print("\n" + "=" * 50)
    print("  空调逆向控制预测系统（交互模式）")
    print("  支持房间: K18, K19, K20, K21, K22")
    print("  支持时长: 1~12 小时")
    print("=" * 50)

    while True:
        print("\n请输入以下参数（输入 q 退出）：")
        try:
            room = input("  房间编号 (K18~K22): ").strip().upper()
            if room == 'Q':
                break
            if room not in ['K18', 'K19', 'K20', 'K21', 'K22']:
                print("  ❌ 请输入有效房间名")
                continue

            cur_temp = float(input("  当前车间温度 (°C): "))
            cur_hum  = float(input("  当前车间湿度 (%): "))
            ret_temp = float(input("  当前回风温度 (°C, 不知道可与车间温度填相同值): "))
            ret_hum  = float(input("  当前回风湿度 (%, 不知道可与车间湿度填相同值): "))
            fresh_t  = float(input("  当前室外/新风温度 (°C): "))
            fresh_h  = float(input("  当前室外/新风湿度 (%): "))
            hour     = int(input("  当前时刻 (0~23): "))
            month    = int(input("  当前月份 (1~12): "))
            x_hours  = int(input("  目标时长 X 小时 (1~12): "))
            tgt_temp = float(input("  目标车间温度 (°C): "))
            tgt_hum  = float(input("  目标车间湿度 (%): "))

        except (ValueError, EOFError):
            # ValueError：用户输入了无法转换为数字的内容
            # EOFError ：输入流意外结束（如管道输入）
            print("  ❌ 输入有误，请重试")
            continue

        # 调用核心逆向预测函数
        result = inverse_predict(
            model_temp, model_hum, le,
            cur_room_temp=cur_temp, cur_room_hum=cur_hum,
            return_temp=ret_temp,   return_hum=ret_hum,
            fresh_temp=fresh_t,     fresh_hum=fresh_h,
            hour=hour, month=month,
            x_hours=x_hours, room=room,
            target_temp=tgt_temp, target_hum=tgt_hum
        )
        print_result(result)


# ================================================================================
# 主程序入口
# ================================================================================

if __name__ == '__main__':
    import sys

    # 加载模型（无论哪种模式都需要）
    model_temp, model_hum, le = load_models()

    # 交互模式：逐项提示用户输入
    interactive_mode(model_temp, model_hum, le)
