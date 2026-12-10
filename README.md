# 立定跳远测试系统

一个在 Windows 本机运行的立定跳远测试项目。摄像头记录起跳和落地过程，系统利用跳远垫上的四个 AprilTag 建立长度参考，再结合人体姿态估算跳远距离。一次分析可以输出距离、动作阶段关键帧和动作建议，方便对照视频复盘。

## 准备设备和文件

- Windows 电脑、Python 3.10 或以上版本，以及 Windows 能识别的摄像头。
- 固定摄像头，使起跳线、落地区和四枚 Tag 都在画面内。系统使用 AprilTag 36h11，按页面标定向导布置 ID 0–3，并核对标定距离与实物一致。
- 在项目根目录创建 `models/`，放入与 Ultralytics 兼容的 `yolo26x-pose.pt` 姿态模型。仓库提供源码，模型需单独准备。
- 将支持 DirectShow 的新版 Windows FFmpeg 放到 `tools/ffmpeg/bin/ffmpeg.exe`。后端会优先使用这个位置。

## 启动并完成第一次测试

~~~powershell
git clone https://github.com/Blksj777/Jumping-System.git
cd Jumping-System
.\start_web_portable.bat
~~~

1. 首次启动会创建 Python 环境并联网安装依赖。该启动脚本使用本机端口 8765，并会清理占用该端口的进程。启动前请确认端口可供本项目独占。
2. 在浏览器打开 <http://127.0.0.1:8765>，等分析服务就绪。若页面先于服务打开，稍等片刻后刷新。
3. 选择摄像头，点击 **开始标定**，按页面引导识别四枚 Tag。检查预览中的距离线是否与垫面刻度重合，再保存标定。移动摄像头或垫子后，重新执行这一步。
4. 通过页面录制一次完整跳跃，保持起跳和落地都在画面内。结束录制，等后台分析完成。可在页面查看结果，也可打开 `output/` 下的对应结果目录查看报告与关键帧。

## 定位问题

**首页可以打开，但没有分析结果。** 查看 `logs/web_analyzer_service.log` 确认模型加载成功，再检查本次录制是否完成。**无法标定或录制。** 检查 FFmpeg、摄像头选择和 Tag 可见性。若预览刻度与实物不符，请重新标定后再测量；跨机位测距精度仍需现场验证。

Web 接口在 [后端入口](jumping_web_step1/web_backend/app.py)，录制页面在 [前端目录](jumping_web_step1/web_frontend)，姿态分析和测距分别在 [analyzer.py](code/analyzer.py) 和 [distance_meter.py](code/distance_meter.py)。
