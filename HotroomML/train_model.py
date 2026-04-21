"""
================================================================================
空调逆向控制预测系统 — 模型训练脚本
================================================================================

【整体流程】
  1. 从多个 Excel 文件加载原始数据并清洗
  2. 用"时序滑动配对"方法构造训练样本
  3. 训练两个 XGBoost 模型（分别预测温度和湿度）
  4. 评估模型性能，保存模型到 models.pkl

【依赖安装】
  pip install xgboost scikit-learn scipy openpyxl pandas numpy

================================================================================
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score


# ================================================================================
# 【配置区】— 修改数据路径、文件列表、模型参数都在这里
# ================================================================================

# Excel 文件所在目录（相对路径或绝对路径）
DATA_DIR = "train_data"

# 模型输出路径
MODEL_OUTPUT = "model/models.pkl"

# 文件列表：(房间编号, 文件名)
# 如果有新数据，在此追加即可
FILES = [
    ("K18", "K18_24.xlsx"),
    ("K18", "K18_25.xlsx"),
    ("K18", "K18_26.xlsx"),
    ("K19", "K19_24.xlsx"),
    ("K19", "K19_25.xlsx"),
    ("K19", "K19_26.xlsx"),
    ("K20", "K20_24.xlsx"),
    ("K20", "K20_25.xlsx"),
    ("K20", "K20_26.xlsx"),
    ("K21", "K21_24.xlsx"),
    ("K21", "K21_25.xlsx"),
    ("K21", "K21_26.xlsx"),
    ("K22", "K22_24.xlsx"),
    ("K22", "K22_25.xlsx"),

]

# 支持预测的时长列表（单位：小时）
# 含义：训练时会为每条记录生成 9 种"x小时后"的样本
HOUR_OFFSETS = [1, 2, 3, 4, 5, 6, 8, 10, 12]

# XGBoost 超参数
XGB_PARAMS = dict(
    n_estimators=400,       # 树的数量：400棵树逐步累加修正误差
    learning_rate=0.07,     # 学习率：每棵树的贡献缩放比例，越小越稳健但需要更多树
    max_depth=7,            # 树的最大深度：控制模型复杂度，7层能捕捉多阶特征交叉
    subsample=0.8,          # 行采样比例：每棵树只用80%的样本，防止过拟合
    colsample_bytree=0.8,   # 列采样比例：每棵树只用80%的特征，增加多样性
    n_jobs=-1,              # 使用全部CPU核心并行训练
    random_state=42         # 随机种子，保证结果可复现
)


# ================================================================================
# 第一步：数据加载与清洗
# ================================================================================

def load_data():
    """
    从多个 Excel 文件中读取数据，合并为一个统一的 DataFrame。

    处理逻辑：
    - 每个文件代表一个房间某一年的数据
    - 过滤掉非时间格式的行（如末尾的"平均值"汇总行）
    - 将时间列解析为 datetime 类型
    - 强制将数值列转为 float，非数值自动变为 NaN 后删除
    """
    print("[1/3] 加载 Excel 数据...")
    dfs = []

    for room, fname in FILES:
        path = DATA_DIR + '/'+fname
        try:
            # 读取 Excel，openpyxl 引擎自动处理 .xlsx 格式
            df = pd.read_excel(path)
        except FileNotFoundError:
            print(f"  ⚠️  找不到文件: {path}，跳过")
            continue

        # ── 过滤无效行 ──────────────────────────────────────────────────────────
        # 原始 Excel 末尾有"平均值"等汇总行，时间列是字符串"平均值"而非时间格式
        # 这里只保留"时间列是字符串且长度>5"的行（正常时间字符串如"2024-01-01 00:02"长度=16）
        df = df[df['时间'].apply(lambda x: isinstance(x, str) and len(str(x)) > 5)]

        # ── 解析时间列 ───────────────────────────────────────────────────────────
        # errors='coerce'：无法解析的值变为 NaT（Not a Time），之后统一删除
        df['时间'] = pd.to_datetime(df['时间'], errors='coerce')
        df = df.dropna(subset=['时间'])

        # ── 添加房间标识列 ────────────────────────────────────────────────────────
        df['room'] = room

        dfs.append(df)

    # 合并所有文件，重置索引
    data = pd.concat(dfs, ignore_index=True)

    # 按房间 + 时间排序，确保后续 shift 操作的时序正确性
    data = data.sort_values(['room', '时间']).reset_index(drop=True)

    # ── 数值列转换与清洗 ─────────────────────────────────────────────────────────
    # 关键列列表：这 8 列必须是有效数字，否则这条记录对训练没有意义
    num_cols = [
        '车间温度平均值', '车间湿度平均值',   # 目标变量（标签）
        '送风温度', '送风湿度',               # 空调可控输出（核心特征）
        '回风温度', '回风湿度',               # 车间内循环状态（辅助特征）
        '新风温度', '新风湿度',               # 室外新风（外部扰动）
    ]
    for c in num_cols:
        # errors='coerce'：非数字字符串（如"-"、空格）自动变为 NaN
        data[c] = pd.to_numeric(data[c], errors='coerce')

    # 删除任意关键列为 NaN 的记录
    data = data.dropna(subset=num_cols)

    print(f"  总记录数: {len(data):,}  |  房间: {sorted(data['room'].unique())}")
    print(f"  时间范围: {data['时间'].min()} ~ {data['时间'].max()}")
    return data;


# ================================================================================
# 第二步：构造训练样本（时序滑动配对）
# ================================================================================

def build_samples(data):
    """
    将原始时序数据转换为"(特征, 标签)"配对的训练样本。

    【核心思路 - 时序滑动配对】
    对每条 t 时刻的记录，向后查找 x 小时后的记录，配成一对：
        特征：t 时刻的 [车间状态 + 空调设定 + 回风 + 新风 + 时间信息 + x]
        标签：t+x 时刻的 [车间温度, 车间湿度]

    这样模型学到的是：
        "在当前这些条件下，空调开了这么多，x小时后车间会变成什么样"

    【向量化实现】
    用 pandas 的 shift(-x_hours) 将 DataFrame 整体向前偏移 x 行，
    再用时间差检验配对是否有效（允许 ±18 分钟误差），
    远比 for 循环逐行查找快几十倍。

    【时间特征周期编码】
    小时（0~23）和月份（1~12）是周期性的，直接用数字会让模型误以为
    "23点"和"0点"差距很大。用 sin/cos 双特征编码可以正确表达循环关系：
        hour=0  → (sin=0,   cos=1)
        hour=6  → (sin=1,   cos=0)
        hour=12 → (sin=0,   cos=-1)
        hour=18 → (sin=-1,  cos=0)
        hour=23 → (sin≈-0.26, cos≈0.97)  ← 与 hour=0 很接近，符合物理直觉
    """
    print("[2/3] 构造训练样本（时序滑动配对）...")
    all_parts = []

    for room, grp in data.groupby('room'):
        # 每个房间独立处理，避免不同房间的记录互相配对
        grp = grp.sort_values('时间').reset_index(drop=True)

        for x_hours in HOUR_OFFSETS:
            # ── shift 配对 ────────────────────────────────────────────────────
            # shift(-x_hours) 将 DataFrame 向上移动 x_hours 行
            # 即：future.iloc[i] = grp.iloc[i + x_hours]
            # 这样 grp.iloc[i] 和 future.iloc[i] 自然形成"当前 vs x小时后"的配对
            future = grp.shift(-x_hours)

            # ── 时间差验证（过滤无效配对）────────────────────────────────────
            # 数据并非严格整点采集（如"00:02"、"01:02"），
            # 所以 shift(-1) 后时间差不一定恰好是1小时。
            # 允许 ±0.3 小时（约18分钟）的误差，过滤掉跨天/跨文件的错误配对
            time_diff = (future['时间'] - grp['时间']).dt.total_seconds() / 3600
            valid = (time_diff > x_hours - 0.3) & (time_diff < x_hours + 0.3)

            cur = grp[valid].copy()    # 当前时刻（特征来源）
            fut = future[valid].copy() # x小时后时刻（标签来源）

            # ── 组装一批样本 ──────────────────────────────────────────────────
            t = cur['时间']  # 当前时刻，用于提取时间特征

            part = pd.DataFrame({
                # ── 特征：当前车间状态 ──────────────────────────────────────────
                # 模型的"初始条件"，x小时后的结果一定与起始状态有关
                'cur_room_temp': cur['车间温度平均值'].values,
                'cur_room_hum':  cur['车间湿度平均值'].values,

                # ── 特征：空调送风设定（可控变量）──────────────────────────────
                # 这是我们最关心的变量：模型要学会它如何影响最终温湿度
                # 正向预测时作为输入；逆向预测时作为优化搜索的目标
                'supply_temp':   cur['送风温度'].values,
                'supply_hum':    cur['送风湿度'].values,

                # ── 特征：回风状态（辅助）──────────────────────────────────────
                # 回风是从车间吸回空调机组的空气，反映车间整体热量积累情况
                # 能帮助模型区分"车间正在升温"还是"已经稳定"
                'return_temp':   cur['回风温度'].values,
                'return_hum':    cur['回风湿度'].values,

                # ── 特征：新风（外部扰动）────────────────────────────────────
                # 室外引入的新鲜空气温湿度，影响车间热负荷
                # 夏天室外40°C vs 冬天室外5°C，同样的空调设定效果截然不同
                'fresh_temp':    cur['新风温度'].values,
                'fresh_hum':     cur['新风湿度'].values,

                # ── 特征：时间（周期编码）────────────────────────────────────
                # sin/cos 双特征表示周期性，避免数字大小误导模型
                'hour_sin':  np.sin(2 * np.pi * t.dt.hour.values / 24),
                'hour_cos':  np.cos(2 * np.pi * t.dt.hour.values / 24),
                'month_sin': np.sin(2 * np.pi * t.dt.month.values / 12),
                'month_cos': np.cos(2 * np.pi * t.dt.month.values / 12),

                # ── 特征：预测步长 ────────────────────────────────────────────
                # 把 x_hours 作为特征输入，让一个模型同时支持多种预测时长
                # 模型会学到：预测时长越长，系统响应越充分（或不确定性越大）
                'x_hours': x_hours,

                # ── 特征：房间编号（类别编码，训练前会转为整数）────────────────
                # 不同房间的朝向、体积、保温条件不同，对同样空调设定响应不同
                'room': room,

                # ── 标签：x小时后的车间温湿度 ────────────────────────────────
                # 这是模型要预测的目标值
                'future_room_temp': fut['车间温度平均值'].values,
                'future_room_hum':  fut['车间湿度平均值'].values,
            })
            all_parts.append(part)

    samples = pd.concat(all_parts, ignore_index=True)

    # 打印各时长的样本分布，验证数据均衡性
    dist = samples['x_hours'].value_counts().sort_index()
    print(f"  生成样本总数: {len(samples):,}")
    print(f"  各时长样本分布: { {k: v for k, v in dist.items()} }")
    return samples


# ================================================================================
# 第三步：训练 XGBoost 模型
# ================================================================================

# 训练时使用的特征列（顺序需与预测时保持一致）
FEATURE_COLS = [
    'cur_room_temp', 'cur_room_hum',   # 当前车间状态
    'supply_temp',   'supply_hum',     # 空调送风（可控）
    'return_temp',   'return_hum',     # 回风状态
    'fresh_temp',    'fresh_hum',      # 新风/室外
    'hour_sin',      'hour_cos',       # 时刻（周期编码）
    'month_sin',     'month_cos',      # 月份（周期编码）
    'x_hours',                         # 预测步长
    'room_enc',                        # 房间编号（整数编码）
]


def train(samples):
    """
    训练两个独立的 XGBoost 回归模型：
        model_temp：预测 x 小时后的车间温度
        model_hum ：预测 x 小时后的车间湿度

    【为什么训练两个模型而不是一个多输出模型】
    温度和湿度虽然有一定相关性，但影响它们的物理机制略有差异。
    分别训练两个独立模型，各自专注优化一个目标，通常效果更好。
    也便于后续单独调整某一个模型的超参数。

    【为什么用 XGBoost 而不用神经网络（LSTM）】
    本项目数据特点：
    - 特征维度只有 14 维（低维结构化表格数据）
    - 我们手动构造了"x小时配对"样本，已经把时序问题转化为静态回归问题
    - 数据量约 80 万条，XGBoost 足够学到复杂的非线性关系
    在这类场景下，XGBoost 比 LSTM 训练更快、调参更直观、过拟合风险更低。
    """
    print("[3/3] 训练 XGBoost 模型...")

    # ── 房间编号编码 ──────────────────────────────────────────────────────────
    # XGBoost 不能直接处理字符串类别，需要先把 'K18'~'K22' 映射为整数 0~4
    # LabelEncoder 会记住映射关系，预测时也需要用同一个 le 对房间名编码
    le = LabelEncoder()
    samples['room_enc'] = le.fit_transform(samples['room'])
    # 打印编码映射，方便核对
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"  房间编码映射: {mapping}")

    # ── 准备特征矩阵和标签 ────────────────────────────────────────────────────
    X      = samples[FEATURE_COLS]
    y_temp = samples['future_room_temp']  # 温度标签
    y_hum  = samples['future_room_hum']   # 湿度标签

    # ── 划分训练集 / 测试集 ───────────────────────────────────────────────────
    # test_size=0.15：15% 的数据留作测试，不参与训练，用于客观评估模型
    # random_state=42：固定随机种子，确保每次运行划分结果相同
    # 注意：同时对 X、y_temp、y_hum 做一致的划分（索引对齐）
    X_tr, X_te, yt_tr, yt_te, yh_tr, yh_te = train_test_split(
        X, y_temp, y_hum,
        test_size=0.15,
        random_state=42
    )
    print(f"  训练集: {len(X_tr):,} 条  |  测试集: {len(X_te):,} 条")

    # ── 训练温度模型 ──────────────────────────────────────────────────────────
    print("\n  训练温度预测模型...")
    model_temp = XGBRegressor(**XGB_PARAMS)
    model_temp.fit(
        X_tr, yt_tr,
        eval_set=[(X_te, yt_te)],  # 每轮训练后在测试集上评估，用于观察是否过拟合
        verbose=False              # 关闭逐轮打印，保持输出整洁
    )
    # 在测试集上预测并计算指标
    pred_temp = model_temp.predict(X_te)
    mae_temp = mean_absolute_error(yt_te, pred_temp)
    r2_temp  = r2_score(yt_te, pred_temp)
    print(f"  温度模型  →  MAE = {mae_temp:.3f} °C  |  R² = {r2_temp:.4f}")
    # MAE：平均绝对误差，越小越好，单位是°C
    # R²：决定系数，越接近1越好，0.85意味着模型解释了85%的温度变化

    # ── 训练湿度模型 ──────────────────────────────────────────────────────────
    print("\n  训练湿度预测模型...")
    model_hum = XGBRegressor(**XGB_PARAMS)
    model_hum.fit(
        X_tr, yh_tr,
        eval_set=[(X_te, yh_te)],
        verbose=False
    )
    pred_hum = model_hum.predict(X_te)
    mae_hum = mean_absolute_error(yh_te, pred_hum)
    r2_hum  = r2_score(yh_te, pred_hum)
    print(f"  湿度模型  →  MAE = {mae_hum:.3f} %  |  R² = {r2_hum:.4f}")

    # ── 按预测时长分段评估 ────────────────────────────────────────────────────
    # 合理预期：时长越长，误差越大（因为不确定性累积）
    # 这个分析帮助确认模型对不同时长的预测质量
    print("\n  按预测时长分段评估（测试集）:")
    print(f"  {'时长':>4}  {'温度MAE':>8}  {'湿度MAE':>8}  {'样本数':>6}")
    print("  " + "-" * 35)

    # 把预测结果附加回测试集，便于按 x_hours 分组
    eval_df = X_te.copy()
    eval_df['true_temp'] = yt_te.values
    eval_df['pred_temp'] = pred_temp
    eval_df['true_hum']  = yh_te.values
    eval_df['pred_hum']  = pred_hum

    for xh in HOUR_OFFSETS:
        sub = eval_df[eval_df['x_hours'] == xh]
        mt = mean_absolute_error(sub['true_temp'], sub['pred_temp'])
        mh = mean_absolute_error(sub['true_hum'],  sub['pred_hum'])
        print(f"  {xh:>3}h  {mt:>7.3f}°C  {mh:>7.3f}%  {len(sub):>6,}")

    # ── 特征重要性 ────────────────────────────────────────────────────────────
    # XGBoost 内置特征重要性（按每个特征在分裂中的总增益计算）
    # 帮助理解哪些特征对预测贡献最大
    print("\n  温度模型特征重要性（Top 8）:")
    importance = pd.Series(model_temp.feature_importances_, index=FEATURE_COLS)
    importance = importance.sort_values(ascending=False)
    for feat, imp in importance.head(8).items():
        bar = "█" * int(imp * 200)  # 简单可视化
        print(f"  {feat:>16}: {imp:.4f}  {bar}")

    # ── 保存模型 ──────────────────────────────────────────────────────────────
    # 用 pickle 将三个对象打包保存：
    #   model_temp：温度预测模型
    #   model_hum ：湿度预测模型
    #   le        ：房间名→整数的编码器（预测时必须用同一个）
    with open(MODEL_OUTPUT, 'wb') as f:
        pickle.dump({'model_temp': model_temp, 'model_hum': model_hum, 'le': le}, f)
    print(f"\n  ✅ 模型已保存至: {MODEL_OUTPUT}")

    return model_temp, model_hum, le


# ================================================================================
# 主程序入口
# ================================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  空调逆向控制预测系统 — 训练流程")
    print("=" * 60)

    # 步骤 1：加载并清洗数据
    data = load_data()

    # 步骤 2：构造训练样本
    samples = build_samples(data)

    # 步骤 3：训练模型并评估
    model_temp, model_hum, le = train(samples)

    print("\n" + "=" * 60)
    print("  训练完成！使用 ac_inverse_predict.py 进行预测。")
    print("=" * 60)
