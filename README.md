# 立定跳远测试系统

Windows 本地 Web 应用，使用四个 AprilTag 标定跳远垫，录制跳跃并生成测距结果、关键动作帧和动作建议。

源码部署需要 Python、FFmpeg 和姿态模型。将 yolo26x-pose.pt 放到 models 目录，将 ffmpeg.exe 放到 tools/ffmpeg/bin。准备好依赖后，双击 start_web_portable.bat 打开本地页面。首次使用或更换机位时，先在页面选择摄像头并点击“开始标定”。结果写入 output。
