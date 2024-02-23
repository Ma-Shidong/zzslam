//
// Created by Huws on 2024/01/04, Modified from the code of Dr. Gao Xiang.
//


#include "static_imu_init.h"

// #include "common/math_utils.h"
// #include <glog/logging.h>

namespace myslam {

bool StaticIMUInit::AddIMU(const IMU& imu) {
    if (init_success_) {
        return true;
    }

    // if (options_.use_speed_for_static_checking_ && !is_static_) {
    //     LOG(WARNING) << "等待车辆静止";
    //     init_imu_deque_.clear();
    //     return false;
    // }

    if (init_imu_deque_.empty()) {
        // 记录初始静止时间
        init_start_time_ = imu.timestamp_;
        // LOG(INFO) << "init_start_time_ is : " << init_start_time_;
    }

    // 记入初始化队列
    init_imu_deque_.push_back(imu);

    double init_time = imu.timestamp_ - init_start_time_;  // 初始化经过时间
    if (init_time > options_.init_time_seconds_) {
        // 尝试初始化逻辑
        TryInit();
    }

    // 维持初始化队列长度
    while (init_imu_deque_.size() > options_.init_imu_queue_max_size_) {
        init_imu_deque_.pop_front();
    }

    current_time_ = imu.timestamp_;
    return false;
}

// bool StaticIMUInit::AddOdom(const Odom& odom) {
//     // 判断车辆是否静止
//     if (init_success_) {
//         return true;
//     }
//     if (odom.left_pulse_ < options_.static_odom_pulse_ && odom.right_pulse_ < options_.static_odom_pulse_) {
//         is_static_ = true;
//     } else {
//         is_static_ = false;
//     }
//     current_time_ = odom.timestamp_;
//     return true;
// }

bool StaticIMUInit::TryInit() {
    if (init_imu_deque_.size() < 10) {
        return false;
    }

    // 计算均值
    // Vec3 mean_gyro, mean_acce;
    // math::ComputeMeanAndCovDiag(init_imu_deque_, mean_gyro, cov_gyro_, [](const IMU& imu) { return imu.gyro_; });
    // math::ComputeMeanAndCovDiag(init_imu_deque_, mean_acce, cov_acce_, [this](const IMU& imu) { return imu.acce_; });
    int len = init_imu_deque_.size();
    Vec3 mean_acce = Vec3::Zero();
    Vec3 mean_gyro = Vec3::Zero();
    for (const auto &imu_msg_i_tmp : init_imu_deque_) {
        mean_acce += imu_msg_i_tmp.acce_;
        mean_gyro += imu_msg_i_tmp.gyro_;
    }
    mean_acce = mean_acce/len;
    mean_gyro = mean_gyro/len;

    LOG(INFO) << "去重力之前的 mean acce, 也就是加速度计的原始测量值: " << mean_acce.transpose();
    LOG(INFO) << "mean_acce.norm() is : " << mean_acce.norm();
    LOG(INFO) << "mean_gyro, 也就bg: " << mean_gyro.transpose();
    // 以acce均值为方向，取9.8长度为重力
    gravity_ = -mean_acce / mean_acce.norm() * options_.gravity_norm_;

    // 重新计算加计的均值
    // math::ComputeMeanAndCovDiag(init_imu_deque_, mean_acce, cov_acce_, [this](const IMU& imu) { return imu.acce_ + gravity_; });
    mean_acce = Vec3::Zero();
    for (const auto &imu_msg_i_tmp : init_imu_deque_) {
        mean_acce = imu_msg_i_tmp.acce_ + gravity_;
    }
    mean_acce = mean_acce/len;
    LOG(INFO) << "去重力之后的 mean acce, 也就ba: " << mean_acce.transpose();

    // 计算方差
    cov_acce_ = Vec3::Zero();
    cov_gyro_ = Vec3::Zero();
    for (const auto &imu_msg_i_tmp : init_imu_deque_) {
        cov_acce_ += (imu_msg_i_tmp.acce_ + gravity_ - mean_acce).cwiseAbs2();
        cov_gyro_ += (imu_msg_i_tmp.gyro_ - mean_gyro).cwiseAbs2();
    }
    cov_acce_ = cov_acce_/(len - 1);
    cov_gyro_ = cov_gyro_/(len - 1);


    // 检查IMU噪声
    if (cov_gyro_.norm() > options_.max_static_gyro_var) {
        LOG(ERROR) << "陀螺仪测量噪声太大" << cov_gyro_.norm() << " > " << options_.max_static_gyro_var;
        return false;
    }

    if (cov_acce_.norm() > options_.max_static_acce_var) {
        LOG(ERROR) << "加计测量噪声太大" << cov_acce_.norm() << " > " << options_.max_static_acce_var;
        return false;
    }

    // 检查是否在转动
    if (mean_gyro.norm() > options_.max_static_gyro_mean) {
        LOG(ERROR) << "陀螺仪均值太大，可能小车已经在转动。" << mean_gyro.norm() << " > " << options_.max_static_gyro_mean;
        return false;
    }

    // 估计测量噪声和零偏
    init_bg_ = mean_gyro;
    init_ba_ = mean_acce;

    LOG(INFO) << "IMU 初始化成功，初始化时间= " << current_time_ - init_start_time_ << ", bg = " << init_bg_.transpose()
              << ", ba = " << init_ba_.transpose() << ", gyro sq = " << cov_gyro_.transpose()
              << ", acce sq = " << cov_acce_.transpose() << ", grav = " << gravity_.transpose()
              << ", norm: " << gravity_.norm();
    LOG(INFO) << "mean gyro: " << mean_gyro.transpose() << " acce: " << mean_acce.transpose();
    init_success_ = true;
    return true;
}

}  // namespace sad
