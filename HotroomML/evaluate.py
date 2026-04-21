"""
================================================================================
空调预测模型评估脚本
================================================================================

【与 train_model.py 的关系】
  本脚本复用 train_model.py 中的所有配置和数据处理逻辑：
    - DATA_DIR / FILES / HOUR_OFFSETS / XGB_PARAMS / FEATURE_COLS 完全相同
    - load_data() 和 build_samples() 函数完全相同
    - LabelEncoder (le) 直接从 model/models.pkl 加载，不重新 fit
      （train_model.py 的 train() 函数已将 le 一起打包保存）

【输出内容】
  1. 整体指标：MSE / RMSE / MAE / R²（训练集 & 测试集）
  2. 按预测时长分段指标（1h ~ 12h）
  3. evals_result：每50轮的训练/测试 RMSE（同时传入训练集和测试集的 eval_set）
  4. 六张可视化图表，保存为 model_evaluation.png



【前提】
  已运行过 train_model.py，model/models.pkl 存在
================================================================================
"""

import json
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')                     # 无界面环境使用非交互后端
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import rcParams

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ================================================================================
# 配置区 — 与 train_model.py 完全一致，不要单独修改
# ================================================================================

DATA_DIR     = "train_data"           # Excel 数据目录，与 train_model.py 相同
MODEL_PATH   = "model/models.pkl"     # 模型文件路径，与 train_model.py 的 MODEL_OUTPUT 相同
OUTPUT_IMAGE = "model_evaluation.png" # 评估图表保存路径
OUTPUT_JSON  = "evals_result.json"    # evals_result 完整数据保存路径

FILES = [
    ("K18", "K18_24.xlsx"), ("K18", "K18_25.xlsx"), ("K18", "K18_26.xlsx"),
    ("K19", "K19_24.xlsx"), ("K19", "K19_25.xlsx"), ("K19", "K19_26.xlsx"),
    ("K20", "K20_24.xlsx"), ("K20", "K20_25.xlsx"), ("K20", "K20_26.xlsx"),
    ("K21", "K21_24.xlsx"), ("K21", "K21_25.xlsx"), ("K21", "K21_26.xlsx"),
    ("K22", "K22_24.xlsx"), ("K22", "K22_25.xlsx"),
]

HOUR_OFFSETS = [1, 2, 3, 4, 5, 6, 8, 10, 12]

# 与 train_model.py 中的 FEATURE_COLS 完全一致，顺序不能改
FEATURE_COLS = [
    'cur_room_temp', 'cur_room_hum',
    'supply_temp',   'supply_hum',
    'return_temp',   'return_hum',
    'fresh_temp',    'fresh_hum',
    'hour_sin',      'hour_cos',
    'month_sin',     'month_cos',
    'x_hours',
    'room_enc',
]

# 与 train_model.py 中的 XGB_PARAMS 完全一致
XGB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.07,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    random_state=42,
)


# ================================================================================
# 第一步：数据加载与清洗（与 train_model.py 的 load_data() 完全相同）
# ================================================================================

def load_data():
    """
    从多个 Excel 文件中读取数据，合并为一个统一的 DataFrame。
    逻辑与 train_model.py 的 load_data() 完全相同，确保数据一致。
    """
    print("[1/4] 加载 Excel 数据...")
    dfs = []

    for room, fname in FILES:
        path = DATA_DIR + '/' + fname
        try:
            df = pd.read_excel(path)
        except FileNotFoundError:
            print(f"  ⚠️  找不到文件: {path}，跳过")
            continue

        # 过滤末尾"平均值"等非时间行（与 train_model.py 一致）
        df = df[df['时间'].apply(lambda x: isinstance(x, str) and len(str(x)) > 5)]
        df['时间'] = pd.to_datetime(df['时间'], errors='coerce')
        df = df.dropna(subset=['时间'])
        df['room'] = room
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)
    data = data.sort_values(['room', '时间']).reset_index(drop=True)

    num_cols = [
        '车间温度平均值', '车间湿度平均值',
        '送风温度', '送风湿度',
        '回风温度', '回风湿度',
        '新风温度', '新风湿度',
    ]
    for c in num_cols:
        data[c] = pd.to_numeric(data[c], errors='coerce')
    data = data.dropna(subset=num_cols)

    print(f"  总记录数: {len(data):,}  |  房间: {sorted(data['room'].unique())}")
    return data


# ================================================================================
# 第二步：构造训练样本（与 train_model.py 的 build_samples() 完全相同）
# ================================================================================

def build_samples(data):
    """
    时序滑动配对构造训练样本。
    逻辑与 train_model.py 的 build_samples() 完全相同，确保样本一致。
    """
    print("[2/4] 构造训练样本...")
    all_parts = []

    for room, grp in data.groupby('room'):
        grp = grp.sort_values('时间').reset_index(drop=True)

        for x_hours in HOUR_OFFSETS:
            future    = grp.shift(-x_hours)
            time_diff = (future['时间'] - grp['时间']).dt.total_seconds() / 3600
            valid     = (time_diff > x_hours - 0.3) & (time_diff < x_hours + 0.3)

            cur = grp[valid].copy()
            fut = future[valid].copy()
            t   = cur['时间']

            part = pd.DataFrame({
                'cur_room_temp': cur['车间温度平均值'].values,
                'cur_room_hum':  cur['车间湿度平均值'].values,
                'supply_temp':   cur['送风温度'].values,
                'supply_hum':    cur['送风湿度'].values,
                'return_temp':   cur['回风温度'].values,
                'return_hum':    cur['回风湿度'].values,
                'fresh_temp':    cur['新风温度'].values,
                'fresh_hum':     cur['新风湿度'].values,
                'hour_sin':      np.sin(2 * np.pi * t.dt.hour.values  / 24),
                'hour_cos':      np.cos(2 * np.pi * t.dt.hour.values  / 24),
                'month_sin':     np.sin(2 * np.pi * t.dt.month.values / 12),
                'month_cos':     np.cos(2 * np.pi * t.dt.month.values / 12),
                'x_hours':       x_hours,
                'room':          room,
                'future_room_temp': fut['车间温度平均值'].values,
                'future_room_hum':  fut['车间湿度平均值'].values,
            })
            all_parts.append(part)

    samples = pd.concat(all_parts, ignore_index=True)
    print(f"  生成样本总数: {len(samples):,}")
    return samples


# ================================================================================
# 第三步：准备数据集（编码 + 划分）
# ================================================================================

def prepare_datasets(samples):
    """
    对样本做房间编码和训练/测试集划分。

    【le 的来源】
    train_model.py 的 train() 函数中：
        le = LabelEncoder()
        samples['room_enc'] = le.fit_transform(samples['room'])
        pickle.dump({'model_temp': ..., 'model_hum': ..., 'le': le}, f)

    评估时必须加载同一个 le 再 transform，而不能重新 fit_transform。
    原因：重新 fit 可能产生不同的映射（取决于数据中房间出现的顺序），
    导致 room_enc 的含义与模型训练时不一致，特征错位。
    """
    print("[3/4] 准备数据集...")

    # 从已保存的 models.pkl 中加载 le（train_model.py 训练时保存的那个）
    with open(MODEL_PATH, 'rb') as f:
        saved = pickle.load(f)
    le = saved['le']

    print(f"  房间编码映射（来自 models.pkl）: "
          f"{ dict(zip(le.classes_, le.transform(le.classes_))) }")

    # 用训练时的同一个 le 做 transform（不是 fit_transform）
    samples['room_enc'] = le.transform(samples['room'])

    X      = samples[FEATURE_COLS]
    y_temp = samples['future_room_temp']
    y_hum  = samples['future_room_hum']

    # test_size=0.15 / random_state=42 与 train_model.py 完全一致，
    # 保证测试集与训练时评估的是同一批数据
    X_tr, X_te, yt_tr, yt_te, yh_tr, yh_te = train_test_split(
        X, y_temp, y_hum, test_size=0.15, random_state=42
    )
    print(f"  训练集: {len(X_tr):,} 条  |  测试集: {len(X_te):,} 条")

    return X_tr, X_te, yt_tr, yt_te, yh_tr, yh_te


# ================================================================================
# 第四步：重新训练并收集完整 evals_result
# ================================================================================

def train_with_evals(X_tr, X_te, yt_tr, yt_te, yh_tr, yh_te):
    """
    重新训练两个模型，eval_set 同时传入训练集和测试集。

    【与 train_model.py 的区别】
    train_model.py 的 eval_set 只传了测试集：
        eval_set=[(X_te, yt_te)]
    这里额外传入训练集，目的是同时记录训练集 RMSE，
    才能计算过拟合 gap（测试RMSE - 训练RMSE）：
        eval_set=[(X_tr, yt_tr), (X_te, yt_te)]
                   ↑ validation_0    ↑ validation_1

    evals_result() 返回的字典结构：
        {
          'validation_0': {'rmse': [第1轮值, 第2轮值, ..., 第400轮值]},  ← 训练集
          'validation_1': {'rmse': [第1轮值, 第2轮值, ..., 第400轮值]},  ← 测试集
        }
    键名 validation_0 / validation_1 由 eval_set 的传入顺序决定。

    返回:
        model_temp, model_hum   : 重新训练的模型
        ev_temp, ev_hum         : 完整的 evals_result 字典
        pred_t, pred_h          : 测试集预测值（用于计算指标）
        pred_t_tr, pred_h_tr    : 训练集预测值（用于对比，检测过拟合）
    """
    print("[4/4] 重新训练并收集 evals_result...")

    # ── 温度模型 ────────────────────────────────────────────────────────────
    model_temp = XGBRegressor(**XGB_PARAMS)
    model_temp.fit(
        X_tr, yt_tr,
        eval_set=[(X_tr, yt_tr), (X_te, yt_te)],  # 同时监控训练集和测试集
        verbose=False,
    )
    ev_temp = model_temp.evals_result()   # 取出逐轮 RMSE 记录

    # ── 湿度模型 ────────────────────────────────────────────────────────────
    model_hum = XGBRegressor(**XGB_PARAMS)
    model_hum.fit(
        X_tr, yh_tr,
        eval_set=[(X_tr, yh_tr), (X_te, yh_te)],
        verbose=False,
    )
    ev_hum = model_hum.evals_result()

    # 在训练集和测试集分别预测，供后续计算指标
    pred_t    = model_temp.predict(X_te)
    pred_h    = model_hum.predict(X_te)
    pred_t_tr = model_temp.predict(X_tr)
    pred_h_tr = model_hum.predict(X_tr)

    print("  训练完成")
    return model_temp, model_hum, ev_temp, ev_hum, \
           pred_t, pred_h, pred_t_tr, pred_h_tr


# ================================================================================
# 第五步：计算并打印评估指标
# ================================================================================

def compute_and_print_metrics(X_te,
                               yt_tr, yt_te, yh_tr, yh_te,
                               pred_t, pred_h, pred_t_tr, pred_h_tr,
                               ev_temp, ev_hum):
    """
    计算并格式化打印三类指标：
      1. 整体指标（MSE / RMSE / MAE / R²，训练集 & 测试集）
      2. 按预测时长分段指标
      3. evals_result 每50轮摘要

    【MSE / RMSE / MAE / R² 含义】
      MSE  = 均方误差，对大误差惩罚更重，单位是目标量的平方（°C² 或 %²）
      RMSE = MSE 的平方根，单位与目标量相同，更直观
      MAE  = 平均绝对误差，代表"平均偏差多少"，对异常值不敏感
      R²   = 决定系数，越接近1越好
             R²=0.85 → 模型解释了85%的变化，15%来自噪声或未建模因素

    返回: (metrics, seg_metrics) 供绘图使用
    """
    # ── 整体指标 ────────────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  整体评估指标（训练集 & 测试集）")
    print("=" * 64)
    print(f"\n  {'':10} {'MSE':>10} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
    print("  " + "-" * 44)

    rows = [
        ("温度-训练", yt_tr, pred_t_tr),
        ("温度-测试", yt_te, pred_t),
        ("湿度-训练", yh_tr, pred_h_tr),
        ("湿度-测试", yh_te, pred_h),
    ]
    metrics = {}
    for name, y_true, y_pred in rows:
        mse  = mean_squared_error(y_true, y_pred)
        rmse = mse ** 0.5
        mae  = mean_absolute_error(y_true, y_pred)
        r2   = r2_score(y_true, y_pred)
        metrics[name] = dict(mse=mse, rmse=rmse, mae=mae, r2=r2)
        print(f"  {name:10} {mse:>10.4f} {rmse:>10.4f} {mae:>10.4f} {r2:>8.4f}")

    # ── 按时长分段指标 ──────────────────────────────────────────────────────
    print(f"\n{'=' * 64}")
    print("  按预测时长分段评估（测试集）")
    print(f"{'=' * 64}")
    print(f"\n  {'时长':>4}  {'温MSE':>7} {'温MAE':>7} {'温R²':>6}"
          f"  |  {'湿MSE':>8} {'湿MAE':>7} {'湿R²':>6}")
    print("  " + "-" * 58)

    # 将预测结果附加回测试集 DataFrame，便于按 x_hours 分组统计
    eval_df = X_te.copy()
    eval_df['true_temp'] = yt_te.values;  eval_df['pred_temp'] = pred_t
    eval_df['true_hum']  = yh_te.values;  eval_df['pred_hum']  = pred_h

    seg_metrics = {}
    for xh in HOUR_OFFSETS:
        sub = eval_df[eval_df['x_hours'] == xh]
        tm  = dict(
            mse=mean_squared_error(sub['true_temp'], sub['pred_temp']),
            mae=mean_absolute_error(sub['true_temp'], sub['pred_temp']),
            r2 =r2_score(sub['true_temp'], sub['pred_temp']),
        )
        hm  = dict(
            mse=mean_squared_error(sub['true_hum'], sub['pred_hum']),
            mae=mean_absolute_error(sub['true_hum'], sub['pred_hum']),
            r2 =r2_score(sub['true_hum'], sub['pred_hum']),
        )
        seg_metrics[xh] = dict(temp=tm, hum=hm)
        print(f"  {xh:>3}h  "
              f"{tm['mse']:>7.4f} {tm['mae']:>7.4f} {tm['r2']:>6.4f}  |  "
              f"{hm['mse']:>8.4f} {hm['mae']:>7.4f} {hm['r2']:>6.4f}")

    # ── evals_result 摘要 ────────────────────────────────────────────────────
    print(f"\n{'=' * 64}")
    print("  evals_result（每50轮采样，完整数据见 evals_result.json）")
    print(f"{'=' * 64}")

    def print_evals(label, ev):
        """
        打印单个模型的 evals_result 摘要。

        ev 结构（eval_set 传了训练集+测试集两个时）：
            {
              'validation_0': {'rmse': [...]},   ← 对应 eval_set[0] = (X_tr, y_tr)
              'validation_1': {'rmse': [...]},   ← 对应 eval_set[1] = (X_te, y_te)
            }

        gap = 测试RMSE - 训练RMSE：
            gap 接近0          → 训练/测试表现一致，泛化好
            gap 随轮次线性增大  → 模型开始"记忆"训练集，泛化能力下降（过拟合）
            gap 突然大幅跳升    → 模型出现严重过拟合，建议减少 n_estimators
        """
        keys    = list(ev.keys())            # ['validation_0', 'validation_1']
        tr_rmse = ev[keys[0]]['rmse']        # 训练集每轮 RMSE
        te_rmse = ev[keys[1]]['rmse']        # 测试集每轮 RMSE
        n       = len(tr_rmse)

        print(f"\n  [{label}]  共 {n} 轮")
        print(f"  {'轮次':>5}  {'训练RMSE':>10}  {'测试RMSE':>10}  {'gap(过拟合差)':>13}")
        print("  " + "-" * 44)

        milestones = list(range(0, n, 50)) + [n - 1]
        for i in milestones:
            gap = te_rmse[i] - tr_rmse[i]
            print(f"  {i+1:>5}  {tr_rmse[i]:>10.5f}  {te_rmse[i]:>10.5f}  {gap:>13.5f}")

        print(f"\n  收敛 → 训练RMSE={tr_rmse[-1]:.5f}  "
              f"测试RMSE={te_rmse[-1]:.5f}  gap={te_rmse[-1] - tr_rmse[-1]:.5f}")

    print_evals("温度模型", ev_temp)
    print_evals("湿度模型", ev_hum)

    return metrics, seg_metrics


# ================================================================================
# 第六步：保存 evals_result 到 JSON
# ================================================================================

def save_evals_json(ev_temp, ev_hum):
    """
    将完整的逐轮 RMSE 数据保存为 JSON 文件，供外部工具或后续分析使用。

    JSON 结构：
        {
          "temp_train": [轮1RMSE, 轮2RMSE, ..., 轮400RMSE],
          "temp_test":  [...],
          "hum_train":  [...],
          "hum_test":   [...],
        }
    """
    keys_t  = list(ev_temp.keys())   # ['validation_0', 'validation_1']
    keys_h  = list(ev_hum.keys())

    payload = {
        'temp_train': ev_temp[keys_t[0]]['rmse'],  # validation_0 = 训练集
        'temp_test':  ev_temp[keys_t[1]]['rmse'],  # validation_1 = 测试集
        'hum_train':  ev_hum[keys_h[0]]['rmse'],
        'hum_test':   ev_hum[keys_h[1]]['rmse'],
    }
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\n  evals_result 已保存至 {OUTPUT_JSON}")
    return payload


# ================================================================================
# 第七步：生成可视化图表
# ================================================================================

def plot_evaluation(ev_json, seg_metrics):
    """
    生成六张子图并保存为 PNG：
      1. 温度模型学习曲线（Train/Test RMSE vs 轮次）
      2. 湿度模型学习曲线
      3. MSE  随预测时长变化（双Y轴）
      4. R²   随预测时长变化
      5. 过拟合 Gap 随轮次变化
      6. MAE  随预测时长的柱状对比
    """
    print(f"\n  生成可视化图表...")

    temp_mse = [seg_metrics[xh]['temp']['mse'] for xh in HOUR_OFFSETS]
    temp_mae = [seg_metrics[xh]['temp']['mae'] for xh in HOUR_OFFSETS]
    temp_r2  = [seg_metrics[xh]['temp']['r2']  for xh in HOUR_OFFSETS]
    hum_mse  = [seg_metrics[xh]['hum']['mse']  for xh in HOUR_OFFSETS]
    hum_mae  = [seg_metrics[xh]['hum']['mae']  for xh in HOUR_OFFSETS]
    hum_r2   = [seg_metrics[xh]['hum']['r2']   for xh in HOUR_OFFSETS]

    rounds = list(range(1, len(ev_json['temp_train']) + 1))
    C1, C2 = '#2563EB', '#F97316'   # 蓝色 = 温度，橙色 = 湿度

    rcParams['font.family']       = 'DejaVu Sans'
    rcParams['axes.spines.top']   = False
    rcParams['axes.spines.right'] = False

    fig = plt.figure(figsize=(16, 13))
    fig.patch.set_facecolor('#F8FAFC')
    gs  = gridspec.GridSpec(3, 2, figure=fig,
                            hspace=0.42, wspace=0.32,
                            left=0.07, right=0.97, top=0.93, bottom=0.06)

    # ── 图1：温度模型学习曲线 ─────────────────────────────────────────────────
    # 两条线同步下降趋于平稳 → 正常收敛
    # 测试线上翘而训练线继续下降 → 过拟合，应在此轮早停
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(rounds, ev_json['temp_train'], color=C1, lw=1.5, label='Train RMSE')
    ax1.plot(rounds, ev_json['temp_test'],  color=C2, lw=1.5, label='Test  RMSE')
    ax1.fill_between(rounds, ev_json['temp_train'], ev_json['temp_test'],
                     alpha=0.12, color=C2)   # 填充区域大小 = 过拟合程度
    ax1.set_title('Temperature Model — Learning Curve (RMSE)',
                  fontsize=11, fontweight='bold')
    ax1.set_xlabel('Boosting Round'); ax1.set_ylabel('RMSE (°C)')
    ax1.legend(frameon=False); ax1.set_facecolor('#F8FAFC')
    ax1.annotate(
        f"Final Train={ev_json['temp_train'][-1]:.4f}\n"
        f"Final Test ={ev_json['temp_test'][-1]:.4f}",
        xy=(rounds[-1], ev_json['temp_test'][-1]),
        xytext=(280, ev_json['temp_test'][0] * 0.65),
        arrowprops=dict(arrowstyle='->', color='gray'),
        fontsize=8.5, color='gray'
    )

    # ── 图2：湿度模型学习曲线 ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(rounds, ev_json['hum_train'], color=C1, lw=1.5, label='Train RMSE')
    ax2.plot(rounds, ev_json['hum_test'],  color=C2, lw=1.5, label='Test  RMSE')
    ax2.fill_between(rounds, ev_json['hum_train'], ev_json['hum_test'],
                     alpha=0.12, color=C2)
    ax2.set_title('Humidity Model — Learning Curve (RMSE)',
                  fontsize=11, fontweight='bold')
    ax2.set_xlabel('Boosting Round'); ax2.set_ylabel('RMSE (%)')
    ax2.legend(frameon=False); ax2.set_facecolor('#F8FAFC')
    ax2.annotate(
        f"Final Train={ev_json['hum_train'][-1]:.4f}\n"
        f"Final Test ={ev_json['hum_test'][-1]:.4f}",
        xy=(rounds[-1], ev_json['hum_test'][-1]),
        xytext=(280, ev_json['hum_test'][0] * 0.75),
        arrowprops=dict(arrowstyle='->', color='gray'),
        fontsize=8.5, color='gray'
    )

    # ── 图3：MSE 随预测时长变化（双Y轴）─────────────────────────────────────
    # 温度（°C²）和湿度（%²）量纲差异大，用双Y轴分开显示
    # 正常规律：时长越长 MSE 越大，表明不确定性随时间累积
    ax3  = fig.add_subplot(gs[1, 0])
    ax3.plot(HOUR_OFFSETS, temp_mse, 'o-', color=C1, lw=2, ms=7,
             label='Temp MSE (°C²)')
    ax3.set_xlabel('Forecast Horizon (hours)')
    ax3.set_ylabel('MSE (°C²)', color=C1)
    ax3.tick_params(axis='y', labelcolor=C1)
    ax3b = ax3.twinx()
    ax3b.plot(HOUR_OFFSETS, hum_mse, 's--', color=C2, lw=2, ms=7,
              label='Hum  MSE (%²)')
    ax3b.set_ylabel('MSE (%²)', color=C2)
    ax3b.tick_params(axis='y', labelcolor=C2)
    ax3b.spines['top'].set_visible(False)
    ax3.set_title('MSE vs Forecast Horizon', fontsize=11, fontweight='bold')
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=9)
    ax3.set_facecolor('#F8FAFC')

    # ── 图4：R² 随预测时长变化 ────────────────────────────────────────────────
    # R² 下降速率体现模型对长期预测的信心衰减
    # 参考线 R²=0.85：工业场景通常认为 >0.8 可接受
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(HOUR_OFFSETS, temp_r2, 'o-',  color=C1, lw=2, ms=7, label='Temp R²')
    ax4.plot(HOUR_OFFSETS, hum_r2,  's--', color=C2, lw=2, ms=7, label='Hum  R²')
    ax4.axhline(0.85, color='gray', ls=':', lw=1.2, label='R²=0.85 baseline')
    ax4.set_xlabel('Forecast Horizon (hours)'); ax4.set_ylabel('R²')
    ax4.set_ylim(0.70, 0.97)
    ax4.set_title('R² vs Forecast Horizon', fontsize=11, fontweight='bold')
    ax4.legend(frameon=False, fontsize=9); ax4.set_facecolor('#F8FAFC')
    for xh, rt, rh in zip(HOUR_OFFSETS, temp_r2, hum_r2):
        ax4.annotate(f'{rt:.3f}', (xh, rt),
                     textcoords='offset points', xytext=(0,  6),
                     fontsize=7.5, color=C1, ha='center')
        ax4.annotate(f'{rh:.3f}', (xh, rh),
                     textcoords='offset points', xytext=(0, -12),
                     fontsize=7.5, color=C2, ha='center')

    # ── 图5：过拟合 Gap 随轮次变化 ────────────────────────────────────────────
    # gap = 测试RMSE - 训练RMSE
    # gap 持续增大 → 模型在过拟合，可考虑减少 n_estimators 或增大 subsample
    temp_gap = [te - tr for tr, te in zip(ev_json['temp_train'], ev_json['temp_test'])]
    hum_gap  = [te - tr for tr, te in zip(ev_json['hum_train'],  ev_json['hum_test'])]
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(rounds, temp_gap, color=C1, lw=1.5, label='Temp gap')
    ax5.plot(rounds, hum_gap,  color=C2, lw=1.5, label='Hum  gap')
    ax5.set_title('Overfitting Gap  (Test RMSE − Train RMSE)',
                  fontsize=11, fontweight='bold')
    ax5.set_xlabel('Boosting Round'); ax5.set_ylabel('Gap')
    ax5.legend(frameon=False); ax5.set_facecolor('#F8FAFC')

    # ── 图6：MAE 柱状对比 ─────────────────────────────────────────────────────
    # MAE 比 MSE 更直观：代表平均每次预测偏差多少 °C 或 %
    ax6 = fig.add_subplot(gs[2, 1])
    x   = np.arange(len(HOUR_OFFSETS)); w = 0.35
    ax6.bar(x - w/2, temp_mae, w, color=C1, alpha=0.85, label='Temp MAE (°C)')
    ax6.bar(x + w/2, hum_mae,  w, color=C2, alpha=0.85, label='Hum  MAE (%)')
    ax6.set_xticks(x)
    ax6.set_xticklabels([f'{h}h' for h in HOUR_OFFSETS])
    ax6.set_xlabel('Forecast Horizon'); ax6.set_ylabel('MAE')
    ax6.set_title('MAE by Forecast Horizon', fontsize=11, fontweight='bold')
    ax6.legend(frameon=False); ax6.set_facecolor('#F8FAFC')

    fig.suptitle(
        'XGBoost Model Evaluation — Temperature & Humidity Prediction',
        fontsize=14, fontweight='bold', y=0.97
    )
    plt.savefig(OUTPUT_IMAGE, dpi=150, bbox_inches='tight', facecolor='#F8FAFC')
    print(f"  图表已保存至 {OUTPUT_IMAGE}")
    plt.close()


# ================================================================================
# 主程序
# ================================================================================

if __name__ == '__main__':
    print("=" * 64)
    print("  空调预测模型评估")
    print("=" * 64)

    # 步骤 1：加载原始数据（与 train_model.py 一致）
    data = load_data()

    # 步骤 2：构造训练样本（与 train_model.py 一致）
    samples = build_samples(data)

    # 步骤 3：加载 le，做编码和数据集划分
    X_tr, X_te, yt_tr, yt_te, yh_tr, yh_te = prepare_datasets(samples)

    # 步骤 4：重新训练，同时监控训练集和测试集，收集 evals_result
    model_temp, model_hum, ev_temp, ev_hum, \
    pred_t, pred_h, pred_t_tr, pred_h_tr = train_with_evals(
        X_tr, X_te, yt_tr, yt_te, yh_tr, yh_te
    )

    # 步骤 5：计算并打印所有指标
    metrics, seg_metrics = compute_and_print_metrics(
        X_te,
        yt_tr, yt_te, yh_tr, yh_te,
        pred_t, pred_h, pred_t_tr, pred_h_tr,
        ev_temp, ev_hum
    )

    # 步骤 6：保存 evals_result JSON
    ev_json = save_evals_json(ev_temp, ev_hum)

    # 步骤 7：生成可视化图表
    plot_evaluation(ev_json, seg_metrics)

    print("\n" + "=" * 64)
    print("  评估完成！")
    print(f"  图表: {OUTPUT_IMAGE}")
    print(f"  数据: {OUTPUT_JSON}")
    print("=" * 64)
