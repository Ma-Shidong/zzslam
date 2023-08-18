# zzslam
zzslam is means zhazha slam，我写的渣渣SLAM是在高博《视觉SLAM十四讲》CH13工程的基础上改来的，感谢高博。

## 使用说明
目前状态：  
主分支是不依赖g2o、ceres等第三方优化库，仅用eigen完成的vo，PC上处理速度大概10ms一帧。 TODO：把IMU、GPS、WHEEL作为可选输入项  
如果想要使用双目稠密建图，请切换分支到"stereo_dense_mapping"。PC上处理速度大概150ms一帧。  
动态语义分支：请切换分支到"dynamic_vo", 语义感知部分为 yolov8的onnxruntime C++部署，纯CPU，大概200ms一帧。  
![效果]("https://github.com/Skyendless/zzslam/blob/main/data/1.jpg)https://github.com/Skyendless/zzslam/blob/main/data/1.jpg")


## 版本
0.01
