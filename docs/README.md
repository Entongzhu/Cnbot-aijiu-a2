# A2 艾灸机器人

## 离线视觉

[12 月 15 日实拍复测](12.15实拍复测.md) 记录 25 张照片的前后对比、近照配对方法、白带中心位置和适用限制。

只用手机照片就能检查背部矩形和白带中心。操作步骤、样例、输出含义和限制见 [离线视觉与拍摄指南](离线视觉与拍摄指南.md)。进入项目目录后运行 `python -B -m aijiu vision-test --image 照片.jpg`，这条命令不启动设备或读取机械臂配置。

本项目从旧真机 `cn_xiaokang` 的艾灸链路提取。当前本地交付包括图像接口、运动预演、单窗口中文展厅菜单和两套演示的模拟流程。原真机源码和重构参考版分别保存在同级 `cn_xiaokang` 和 `aijiu_robot_A` 目录。

展厅菜单在板端验收后通过 `~/aijiu-show` 打开。导览员只需在一个 SSH 窗口输入 `1` 按摩、`2` 艾灸演示，或 `0` 请求停止。现场操作见 [操作手册.txt](../操作手册.txt)，停机、部署布局和板端验收见 [代码说明手册.md](代码说明手册.md)。

## 本地检查

```powershell
Set-Location -LiteralPath 'D:\Cnbot\艾灸\aijiu\aijiu_a2'
python -B -m aijiu check
python -B -m aijiu showroom --simulate
python -B -m aijiu massage --dry-run
python -B -m aijiu grab --dry-run
python -B -m unittest discover -s tests -v
```

`check` 检查配置、权重和 ARM SDK 文件，并分组列出机器上缺失的依赖。只检查文件存在和模块可发现性，板端仍需验证原生库加载。两个预演命令只读取配置，打印目标臂和所需示教。测试需要 NumPy 和 OpenCV，图像接口测试使用本机回环地址，识别和机械臂测试使用替身。

`showroom --simulate` 在本地打开与 SSH 版相同的菜单并模拟设备。在菜单中输入 `1` 或 `2` 后观察动作进度，输入 `0` 体验停止及锁定。可以用 `python -B -m aijiu showroom-step scan --simulate` 单独模拟识别，阶段名也可换成 `massage`、`grab` 或 `finish`。当前板端服务的默认配置处于未验收状态，运动入口会说明缺少的现场条件。

## 设备配置和运行入口

| 配置项 | 默认值 |
|---|---|
| 主控和图像服务绑定 | `192.168.10.166:5001` |
| 按摩 | 右臂 `192.168.10.19:8080` |
| 抓桶 | 左臂 `192.168.10.18:8080`，4 号桶 `aijiusi` |
| Orbbec 采集 | `1280 × 720`，6 FPS |

集中配置在 `config/robot.json`。`main_host` 是图像服务的绑定地址和客户端默认目标，`image_port` 是其监听端口。可以用 `python -m aijiu --config <文件> check` 检查另一份配置。左右臂按配置字段确定角色。主控系统负责网关配置。

后续板端安装依赖、接入相机后，可以显式使用 `python -m aijiu camera` 开启 Orbbec 采集和 HTTP 服务。`GET /get_image` 的 JSON 保留 `image` 和 `depth` 字段，分别包含 Base64 JPEG 和 16 位 PNG。成对的彩色帧和深度帧来自同一次采集。暂无有效帧时返回 HTTP 404，帧损坏时返回 HTTP 503。采集使用设备当前曝光设置，调试图不连续写盘。

现场采集需要板端可加载的 `pyorbbecsdk`、NumPy、OpenCV 和设备访问权限。真实模型推理还需要 Torch 与 Ultralytics。后续联调力反馈需 ROS Noetic 与 `geometry_msgs`。板端目标为 Ubuntu 20.04、AArch64 和 Python 3.9，依赖安装和版本匹配随板端联调验证。

## 保留与清理

- `aijiu/camera_stream.py` 和 `aijiu/image_http.py` 保留取帧、对齐及图像服务。`aijiu/back.py` 根据肩髋位置或空床轮廓估计背部。`aijiu/grip.py` 定位整段编织带和白带中心。`aijiu/vision.py` 兼容旧的桶分类与标定投影接口。`models/best.pt` 来自旧真机。
- `aijiu/motion.py` 保留右臂力反馈计算、从 SDK 读取臂状态的接口、左臂目标选择与抓桶、贴背、画圈、退回所需的数据。动作数据由新机显式提供，ROS 力反馈继续使用原有 `WrenchStamped` 消息结构和 `/right_arm/wrench` 话题。当前命令行的运动功能限于离线预演。
- 副本剔除钢琴、乐谱、取水、独立 VR 控制、斗殴识别、旧 TCP 控制、C++ 键盘、闲置 ROS 服务、实验工程和旧构建文件。人体姿态模型的 C++ 诊断实验及旧机示教数据仍可在原目录查阅。
- 随项目保存原样的 AArch64 睿尔曼 SDK。厂商文件内的旧网段常量属于当前未接入的 UDP 实时上报默认值。艾灸项目的地址由 `config/robot.json` 提供。

板端联调前须确认双臂侧装与工具端 24 V，补齐新机坐标系、标定、示教和灵巧手验证。离线视觉只供图像核对，未接入实机运动。
