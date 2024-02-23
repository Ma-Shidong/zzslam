//
// Created by Huws on 2024/01/04, Modified from the code of Dr. Gao Xiang.
//

#ifndef ZZSLAM_STATIC_IMU_INIT_H
#define ZZSLAM_STATIC_IMU_INIT_H

// #include "common/eigen_types.h"
// #include "common/imu.h"
// #include "common/odom.h"
#include "common_include.h"
#include "imu.h"
#include <deque>

namespace myslam {

/**
 * IMU水平静止状态下初始化器
 * 使用方法：调用AddIMU, AddOdom添加数据，使用InitSuccess获取初始化是否成功
 * 成功后，使用各Get函数获取内部参数
 *
 * 初始化器在每次调用AddIMU时尝试对系统进行初始化。在有odom的场合，初始化要求odom轮速读数接近零；没有时，假设车辆初期静止。
 * 初始化器收集一段时间内的IMU读数，按照书本3.5.4节估计初始零偏和噪声参数，提供给ESKF或者其他滤波器
 */
class StaticIMUInit {
   public:
    struct Options {
        Options() {}
        double init_time_seconds_ = 2.0;     // 静止时间
        int init_imu_queue_max_size_ = 200;  // 初始化IMU队列最大长度
        double max_static_gyro_var = 0.5;     // 静态下陀螺测量方差
        double max_static_gyro_mean = 0.05;     // 静态下陀螺测量方差
        double max_static_acce_var = 0.05;    // 静态下加计测量方差
        double gravity_norm_ = 9.7926;          // 重力大小，深圳，北纬22°
        bool use_speed_for_static_checking_ = false;  // 是否使用odom来判断车辆静止（部分数据集没有odom选项）
        int static_odom_pulse_ = 5;           // 静止时轮速计输出噪声
    };

    /// 构造函数
    StaticIMUInit(Options options = Options()) : options_(options) {}

    /// 添加IMU数据
    bool AddIMU(const IMU& imu);

    /// 添加轮速数据
    // bool AddOdom(const Odom& odom);

    /// 判定初始化是否成功
    bool InitSuccess() const { return init_success_; }

    /// 获取各Cov, bias, gravity
    Vec3 GetCovGyro() const { return cov_gyro_; }
    Vec3 GetCovAcce() const { return cov_acce_; }
    Vec3 GetInitBg() const { return init_bg_; }
    Vec3 GetInitBa() const { return init_ba_; }
    Vec3 GetGravity() const { return gravity_; }

   private:
    /// 尝试对系统初始化
    bool TryInit();

    Options options_;                 // 选项信息
    bool init_success_ = false;       // 初始化是否成功
    Vec3 cov_gyro_ = Vec3::Zero();  // 陀螺测量噪声协方差（初始化时评估）
    Vec3 cov_acce_ = Vec3::Zero();  // 加计测量噪声协方差（初始化时评估）
    Vec3 init_bg_ = Vec3::Zero();   // 陀螺初始零偏
    Vec3 init_ba_ = Vec3::Zero();   // 加计初始零偏
    Vec3 gravity_ = Vec3::Zero();   // 重力
    bool is_static_ = false;          // 标志车辆是否静止
    std::deque<IMU> init_imu_deque_;  // 初始化用的数据
    double current_time_ = 0.0;       // 当前时间
    double init_start_time_ = 0.0;    // 静止的初始时间
};

}  // namespace zzslam

#endif  // ZZSLAM_STATIC_IMU_INIT_H
