# 华为云平台部署指南（DP-VOXLET）

本目录提供一套**开箱即用、自动适配 CPU / GPU、内置国内镜像加速**的华为云 ECS / 容器部署方案。

---

## 1. 推荐华为云实例规格

| 场景 | 推荐配置 | 说明 |
| :--- | :--- | :--- |
| **经济通用版（推荐，最易申请）** | 华为云 ECS **4 核 8 GB 内存（CPU）**，Ubuntu 22.04，40 GB 系统盘 | OpenVoice / NS3 均支持纯 CPU 推理（单条约 3~8 秒）；若内存仅 4 GB，可开启 `DP_VOXLET_LIGHT_MODE=1` 跳过实时 Whisper/ECAPA 评测 |
| **极速 GPU 版** | 华为云 GPU 加速型（如 T4 / V100 / L4，≥ 4 GB 显存） | 单条推理 < 0.5 秒，全套模型（含实时 ECAPA + Whisper）峰值显存 < 2 GB |

---

## 2. 安全组端口放行（必做！）

在华为云控制台 → **弹性云服务器 ECS** → 点击实例 → **安全组** → **配置规则** → **入方向规则** → 添加规则：
- **协议端口**：TCP `8000`
- **源地址**：`0.0.0.0/0`（演示完毕后可收窄或关闭）

---

## 3. 一键部署步骤（SSH 登录华为云 ECS 后执行）

```bash
# 1. 拉取本项目 GitHub 仓库
git clone https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo.git
cd DP-VOXLET-Sou-Soo

# 2. 执行一键环境安装、国内镜像权重拉取与自检（自动识别 CPU/GPU）
bash deploy/setup_huaweicloud.sh

# 3. 启动 Web 前端与 REST API 服务
# 前台测试运行：
bash deploy/start_server.sh

# 或后台常驻运行（推荐）：
nohup bash deploy/start_server.sh > outputs/server.log 2>&1 &
```

### 可选：注册为 `systemd` 开机自启守护进程
```bash
# 根据实际仓库路径修改 deploy/dp-voxlet.service 中的 WorkingDirectory 与 ExecStart
sudo cp deploy/dp-voxlet.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now dp-voxlet
sudo systemctl status dp-voxlet
```

### 可选：Docker 一键部署
```bash
docker build -f deploy/Dockerfile -t dp-voxlet:latest .
docker run -d --name dp-voxlet -p 8000:8000 --restart unless-stopped dp-voxlet:latest
```

---

## 4. 公网验收验证

部署完成后，在自己电脑浏览器或终端验证：
1. **交互式 Web 页面**：打开 `http://<你的华为云弹性公网IP>:8000`
   - 切换 **NS3 + 拓展 1 改进版** 与 **NS3 官方原版** 对内置样例 `example1` 跑 $\sigma=5.0$，验证音频并排试听、频谱对比图与 ECAPA/Whisper 指标正常返回；
   - 点击顶部 **「复现与拓展实验画廊」** 验证 13 张核心实验图正常展示。
2. **健康检查接口**：
   ```bash
   curl http://<你的华为云弹性公网IP>:8000/api/health
   ```
3. **Swagger API 文档**：打开 `http://<你的华为云弹性公网IP>:8000/docs`

> **浏览器麦克风录音提示**：现代浏览器仅允许在 `localhost` 或 `HTTPS` 页面下调用麦克风；使用 HTTP 公网 IP 访问时，可直接通过「上传任意格式野生音频」或「一键内置样例」进行演示，如需开启公网麦克风录音，可在华为云上配置 Nginx 反向代理 + SSL 证书。
