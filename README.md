# zzslam
zzslam is means zhazha slam，我写的渣渣SLAM是在高博《视觉SLAM十四讲》CH13工程的基础上改来的，感谢高博。

## 使用说明
目前状态：  
主分支是不依赖g2o、ceres等第三方优化库，仅用eigen完成的vo，PC上处理速度大概10ms一帧。 TODO：把IMU、GPS、WHEEL作为可选输入项  
如果想要使用双目稠密建图，请切换分支到"stereo_dense_mapping"。PC上处理速度大概150ms一帧。  
动态语义分支：待填坑。。

## 版本
0.01

设想中的大坑：  
主分支：快速定位，支持，双目，双目+IMU，双目+IMU+GPS，双目+IMU+GPS+WHEEL，优化打算Ceres  
建图分支：第一阶，稠密点云地图，第二阶，octomap地图，障碍物地图，可通过区域  
动态语义分支：第一阶段，语义感知动态物体，第二阶段，估计动态物体的状态  
