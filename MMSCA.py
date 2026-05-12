import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from einops import rearrange
from torch.utils.data import Dataset, DataLoader
from scipy.signal import savgol_filter
import warnings

warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import os

# 全局绘图设置
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '-'


# 1. 数据预处理与特征选择模块
def load_and_preprocess_data(data_path):
    """读取数据并进行光谱预处理 (S-G平滑 + SNV + 二阶导数)"""
    df = pd.read_excel(data_path, sheet_name="Sheet1")
    X_raw = df.iloc[:, :-6].values
    y_raw = df.iloc[:, -6:].values

    # 1. Savitzky-Golay smoothing
    data_smoothed = savgol_filter(X_raw, window_length=7, polyorder=2, axis=1)

    # 2. Standard Normal Variate (SNV) transformation
    data_snv = (data_smoothed - np.mean(data_smoothed, axis=1, keepdims=True)) / \
               (np.std(data_smoothed, axis=1, keepdims=True) + 1e-8)

    # 3. 2nd derivative for feature enhancement
    data_deriv = np.gradient(np.gradient(data_snv, axis=1), axis=1)

    return data_deriv, y_raw


def select_features_lasso(X_train, y_train, n_features=50):
    """使用 Lasso 进行多任务特征选择"""
    print(f"\n[Feature Selection] Running Lasso to select top {n_features} wavelengths...")
    n_bands = X_train.shape[1]
    n_tasks = y_train.shape[1]
    importance_scores = np.zeros(n_bands)

    # 根据您提供的逻辑进行 Lasso 筛选
    for j in range(n_tasks):
        lasso = Lasso(alpha=0.001, random_state=42, max_iter=5000)
        lasso.fit(X_train, y_train[:, j])
        importance_scores += np.abs(lasso.coef_)

    # 取绝对重要性最高的前 n_features 个波段，并按波长原始顺序排序
    top_indices = np.argsort(importance_scores)[-n_features:]
    top_indices = np.sort(top_indices)
    print(f"Selected {n_features} wavelengths indices successfully.")
    return top_indices


class SelectedWavelengthDataset(Dataset):
    """提取特征后的轻量级 Dataset"""

    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        spectral = torch.tensor(self.X[idx], dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(self.y[idx], dtype=torch.float32)
        return spectral, label


# 2. 核心模型
class AdaptiveBandAttention(nn.Module):
    def __init__(self, n_bands, hidden_dim=64):
        super().__init__()
        self.n_bands = n_bands
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_bands),
            nn.Sigmoid()
        )

    def forward(self, x):
        f_g = self.conv1d(x)
        f_g = self.gap(f_g).squeeze(-1)
        omega = self.fc(f_g).unsqueeze(1)
        x_w = x * omega
        return x_w


class FeatureTransformationModule(nn.Module):
    def __init__(self, in_channels=1, out_channels=32):
        super().__init__()
        self.in_channels = in_channels
        self.conv1 = nn.Conv1d(in_channels, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels, 8, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels, 8, kernel_size=7, padding=3)

        self.left_branch = nn.Sequential(
            nn.Conv1d(24, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1, groups=16),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=1)
        )

        self.group_num = 4
        self.right_branch = nn.Sequential(
            nn.Conv1d(24, 24, kernel_size=1, groups=self.group_num),
            nn.ReLU(),
            nn.Conv1d(24, 16, kernel_size=1, groups=self.group_num)
        )
        self.final_conv = nn.Conv1d(32, out_channels, kernel_size=1)

    def _channel_shuffle(self, x, group_num):
        batch, c, l = x.shape
        x = rearrange(x, 'b (g c) l -> b g c l', g=group_num)
        x = rearrange(x, 'b g c l -> b c g l')
        x = rearrange(x, 'b c g l -> b (c g) l')
        return x

    def forward(self, x):
        conv1_out = self.conv1(x)
        conv2_out = self.conv2(x)
        conv3_out = self.conv3(x)
        x_m = torch.cat([conv1_out, conv2_out, conv3_out], dim=1)

        x_l = self.left_branch(x_m)
        x_r = self.right_branch(x_m)
        x_lr = torch.cat([x_l, x_r], dim=1)
        x_shuffle = self._channel_shuffle(x_lr, self.group_num)
        x_hsm = self.final_conv(x_shuffle)
        return x_hsm


class ProgressiveChannelAttention(nn.Module):
    def __init__(self, dim, head_num=8, attn_drop_ratio=0.):
        super().__init__()
        self.dim = dim
        self.head_num = head_num
        self.head_dim = dim // head_num
        self.scaler = self.head_dim ** -0.5

        assert self.dim % self.head_num == 0, "dim must be divisible by head_num"
        self.norm = nn.GroupNorm(1, dim)
        self.q = nn.Conv1d(dim, dim, kernel_size=1, bias=False, groups=dim)
        self.k = nn.Conv1d(dim, dim, kernel_size=1, bias=False, groups=dim)
        self.v = nn.Conv1d(dim, dim, kernel_size=1, bias=False, groups=dim)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        temp = x
        x = x.mean(dim=2, keepdim=True)
        x = self.norm(x)
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        q = rearrange(q, 'b (h d) l -> b h d l', h=self.head_num, d=self.head_dim)
        k = rearrange(k, 'b (h d) l -> b h d l', h=self.head_num, d=self.head_dim)
        v = rearrange(v, 'b (h d) l -> b h d l', h=self.head_num, d=self.head_dim)

        attn = q @ k.transpose(-2, -1) * self.scaler
        attn = self.attn_drop(attn.softmax(dim=-1))
        attn = attn @ v

        attn = rearrange(attn, 'b h d l -> b (h d) l', h=self.head_num, d=self.head_dim)
        attn = attn.mean(dim=2, keepdim=True)
        omega = self.sigmoid(attn)
        out = temp * omega
        return out


class MultiScaleChannelAttention(nn.Module):
    def __init__(self, in_channels=32, out_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.scale_conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.scale_conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2)
        self.scale_conv3 = nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3)

        self.pca1 = ProgressiveChannelAttention(dim=out_channels)
        self.pca2 = ProgressiveChannelAttention(dim=out_channels)
        self.pca3 = ProgressiveChannelAttention(dim=out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        f1 = self.relu(self.scale_conv1(x))
        f2 = self.relu(self.scale_conv2(x))
        f3 = self.relu(self.scale_conv3(x))

        cam1 = self.pca1(f1)
        cam2 = self.pca2(f2)
        cam3 = self.pca3(f3)

        x_mscam = torch.cat([cam1, cam2, cam3], dim=1)
        return x_mscam


# 3. 总体 MMSCA 模型
class MMSCA(nn.Module):
    def __init__(self, n_bands, n_tasks=6):
        super().__init__()
        self.n_bands = n_bands
        self.n_tasks = n_tasks
        self.aba = AdaptiveBandAttention(n_bands=n_bands)
        self.hsm = FeatureTransformationModule(in_channels=1, out_channels=32)
        self.mscam = MultiScaleChannelAttention(in_channels=32, out_channels=64)
        self.global_conv = nn.Conv1d(3 * 64, 128, kernel_size=3, padding=1)
        self.global_gap = nn.AdaptiveAvgPool1d(1)

        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            ) for _ in range(n_tasks)
        ])

    def forward(self, x):
        x_aba = self.aba(x)
        x_hsm = self.hsm(x_aba)
        x_mscam = self.mscam(x_hsm)

        x_conv = self.global_conv(x_mscam)
        x_global = self.global_gap(x_conv).squeeze(-1)

        outputs = [head(x_global) for head in self.task_heads]
        outputs = torch.cat(outputs, dim=1)
        return outputs


# 4. 实验结果绘制
def plot_test_scatter(y_true, y_pred, component_names, component_abbr, save_path='./test_scatter_plots/'):
    os.makedirs(save_path, exist_ok=True)

    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    metrics = {}
    for i, comp in enumerate(component_names):
        y_t = y_true[:, i]
        y_p = y_pred[:, i]
        r2 = r2_score(y_t, y_p)
        rmse = np.sqrt(mean_squared_error(y_t, y_p))
        mae = mean_absolute_error(y_t, y_p)
        rpd = np.std(y_t) / rmse if rmse != 0 else 0
        metrics[comp] = {'R²': r2, 'RMSE': rmse, 'MAE': mae, 'RPD': rpd}

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    scatter_color = '#50b860'
    line_color = '#ff8800'
    line_style = '--'
    line_width = 2

    for i, comp in enumerate(component_names):
        ax = axes[i]
        y_t = y_true[:, i]
        y_p = y_pred[:, i]

        ax.scatter(y_t, y_p, s=35, alpha=0.8, c=scatter_color, edgecolors='#339944', linewidth=0.6, label='Test set')

        min_val = min(min(y_t), min(y_p))
        max_val = max(max(y_t), max(y_p))
        ax.plot([min_val, max_val], [min_val, max_val], color=line_color, linestyle=line_style, linewidth=line_width,
                label='Ideal curve (y=x)')

        r2 = metrics[comp]['R²']
        rmse = metrics[comp]['RMSE']
        mae = metrics[comp]['MAE']
        rpd = metrics[comp]['RPD']
        ax.text(0.05, 0.95, f'$R^2$ = {r2:.3f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}\nRPD = {rpd:.4f}',
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='square,pad=0.4', facecolor='white', alpha=0.9, edgecolor='lightgray'))

        title_text = f"({chr(97 + i)}) {component_abbr[i]}"
        ax.set_title(title_text, fontsize=14, pad=10)
        ax.set_xlabel('True Value', fontsize=12)
        ax.set_ylabel('Predicted Value', fontsize=12)

        ax.tick_params(axis='both', direction='in', length=4, labelsize=10)
        ax.legend(fontsize=10, loc='lower right', frameon=False)

        ax.set_xlim([min_val - 0.05 * (max_val - min_val), max_val + 0.05 * (max_val - min_val)])
        ax.set_ylim([min_val - 0.05 * (max_val - min_val), max_val + 0.05 * (max_val - min_val)])

    plt.tight_layout()
    save_file = os.path.join(save_path, 'test_set_prediction_scatter_Lasso.png')
    fig.savefig(save_file, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close()

    metrics_file = os.path.join(save_path, 'test_set_metrics_Lasso.txt')
    with open(metrics_file, 'w', encoding='utf-8') as f:
        f.write('Test Set Evaluation Metrics for 6 Alkaloid Components (Lasso Features)\n')
        for comp, metric in metrics.items():
            f.write(f'{comp}:\n')
            f.write(f'  R²  = {metric["R²"]:.4f}\n')
            f.write(f'  RMSE = {metric["RMSE"]:.4f}\n')
            f.write(f'  MAE  = {metric["MAE"]:.4f}\n')
            f.write(f'  RPD  = {metric["RPD"]:.4f}\n\n')
        f.write(f'Average R²  = {np.mean([m["R²"] for m in metrics.values()]):.4f}\n')
        f.write(f'Average RMSE = {np.mean([m["RMSE"] for m in metrics.values()]):.4f}\n')
        f.write(f'Average MAE  = {np.mean([m["MAE"] for m in metrics.values()]):.4f}\n')
        f.write(f'Average RPD  = {np.mean([m["RPD"] for m in metrics.values()]):.4f}\n')

    print(f"\nTest set scatter plot saved to: {save_file}")
    print(f"Test set metrics saved to: {metrics_file}")
    return metrics


# 5. 训练与测试
def train_and_test_model(data_path, epochs, batch_size, lr, n_features=50):
    # 1. 加载和预处理数据
    X_all, y_all = load_and_preprocess_data(data_path)

    # 2. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.1, random_state=42
    )

    # 3. 数据标准化
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    # 4. 执行 Lasso 特征选择
    top_indices = select_features_lasso(X_train_scaled, y_train, n_features=n_features)

    X_train_selected = X_train_scaled[:, top_indices]
    X_test_selected = X_test_scaled[:, top_indices]

    # 5. 构建 DataLoader
    train_dataset = SelectedWavelengthDataset(X_train_selected, y_train)
    test_dataset = SelectedWavelengthDataset(X_test_selected, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Training set samples: {len(train_dataset)}")
    print(f"Test set samples: {len(test_dataset)}")
    print(f"Number of selected spectral bands: {X_train_selected.shape[1]}")

    # 6. 初始化模型
    model = MMSCA(n_bands=n_features, n_tasks=6)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    # 7. 模型训练
    model.train()
    print("\nStarting model training...")
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_data, batch_labels in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_data.size(0)

        # Print training loss
        avg_loss = total_loss / len(train_loader.dataset)
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Training Loss: {avg_loss:.6f}')

    # 8. 测试集评估
    print("\nStarting model evaluation on test set...")
    model.eval()
    test_loss = 0.0
    all_test_preds = []
    all_test_labels = []

    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            test_loss += loss.item() * batch_data.size(0)
            all_test_preds.extend(outputs.cpu().numpy())
            all_test_labels.extend(batch_labels.cpu().numpy())

    all_test_preds = np.array(all_test_preds)
    all_test_labels = np.array(all_test_labels)

    avg_test_loss = test_loss / len(test_loader.dataset)
    print(f'\nTest set average loss: {avg_test_loss:.6f}')

    # 9. 绘图和计算指标
    component_names = [
        "Berberine(mg/g)",
        "Magnoflorine(mg/g)",
        "Palmatine(mg/g)",
        "Coptisine(mg/g)",
        "Epiberberine(mg/g)",
        "Columbamine(mg/g)"
    ]
    component_abbr = ["Berberine", "Magnoflorine", "Palmatine", "Coptisine", "Epiberberine", "Columbamine"]

    test_metrics = plot_test_scatter(all_test_labels, all_test_preds, component_names, component_abbr)

    print(f"{'Component':<25} | {'R²':<10} | {'RMSE':<12} | {'MAE':<10} | {'RPD':<10}")
    for i, comp in enumerate(component_names):
        r2 = test_metrics[comp]["R²"]
        rmse = test_metrics[comp]["RMSE"]
        mae = test_metrics[comp]["MAE"]
        rpd = test_metrics[comp]["RPD"]
        print(f"{comp:<25} | {r2:<10.4f} | {rmse:<12.4f} | {mae:<10.4f} | {rpd:<10.4f}")

    avg_r2 = np.mean([test_metrics[comp]["R²"] for comp in component_names])
    avg_rmse = np.mean([test_metrics[comp]["RMSE"] for comp in component_names])
    avg_mae = np.mean([test_metrics[comp]["MAE"] for comp in component_names])
    avg_rpd = np.mean([test_metrics[comp]["RPD"] for comp in component_names])
    print(f"{'Average':<25} | {avg_r2:<10.4f} | {avg_rmse:<12.4f} | {avg_mae:<10.4f} | {avg_rpd:<10.4f}")

    return model, test_metrics


# 6. Main Execution
if __name__ == '__main__':
    # 数据路径
    DATA_PATH = r"C:\work\作业\资源项目\黄连\VNIR数据.xlsx"

    trained_model, test_metrics = train_and_test_model(
        data_path=DATA_PATH,
        epochs=300,
        batch_size=16,
        lr=0.001,
        n_features=50
    )

    # Save trained model
    model_save_path = 'MMSCA_huanglian_Lasso_model.pth'
    torch.save(trained_model.state_dict(), model_save_path)
    print(f"\nTrained model saved to: {model_save_path}")