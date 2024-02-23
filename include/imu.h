//
// Created by huws on 2023-08-25.
//
#pragma once

#ifndef MYSLAM_IMU_H
#define MYSLAM_IMU_H

#include "common_include.h"

namespace myslam {

struct IMU {
    IMU() = default;
    IMU(double t, const Vec3& gyro, const Vec3& acce) : timestamp_(t), gyro_(gyro), acce_(acce) {}

    double timestamp_ = 0.0;
    Vec3 gyro_ = Vec3::Zero();
    Vec3 acce_ = Vec3::Zero();
};

class IMUIntegration {
   public:
    IMUIntegration() {}
    IMUIntegration(const Vec3& gravity, const Vec3& init_bg, const Vec3& init_ba)
        : gravity_(gravity), bg_(init_bg), ba_(init_ba) {}

    Eigen::Vector3d calculateMean(const std::vector<Eigen::Vector3d>& data) {
        if (data.empty()) {
            return Eigen::Vector3d::Zero(); // 返回默认值或者适当的值
        }
        
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        for (const auto& vec : data) {
            sum += vec;
        }

        return sum / static_cast<double>(data.size()); // 计算均值
    }

    // init imu
    void InitIMU(const IMU& imu) {
        // check imu is stationary
        // if (imu.acce_.norm() < 0.1 && imu.gyro_.norm() < 0.01)
        // {
        //     /* code */
        // }
        
        static Eigen::Vector3d sum_acc, sum_gyro;
        if (cnt < 200)
        {
            sum_acc += imu.acce_;
            sum_gyro += imu.gyro_;
            cnt++;
            return;
        }

        // ba_ = sum_acc / cnt;
        ba_ = {0,0,0};
        bg_ = sum_gyro / (float)cnt;

        std::cout << "gravity is : " << gravity_.transpose() << std::endl;
        std::cout << "ba_ is : " << ba_.transpose() << std::endl;
        std::cout << "bg_ is : " << bg_.transpose() << std::endl;

        // std::cout << "imu.acce_ is : " << imu.acce_.transpose() << std::endl;

        Eigen::Quaterniond Init_q;
        Init_q = Eigen::Quaterniond::FromTwoVectors( (imu.acce_- ba_) , gravity_);
        Eigen::Matrix3d rotationMatrix = Init_q.toRotationMatrix(); 
        double roll, pitch, yaw; // 定义欧拉角
        // 计算欧拉角，使用 atan2 的原因是为了保证计算的结果在 -pi 到 pi 之间
        pitch = asin(-rotationMatrix(2, 0));
        roll = atan2(rotationMatrix(2, 1), rotationMatrix(2, 2));
        yaw = atan2(rotationMatrix(1, 0), rotationMatrix(0, 0));
        // 输出欧拉角 debug
        std::cout << "init roll is : " << roll*180/CV_PI << std::endl;
        std::cout << ", init pitch is : " << pitch*180/CV_PI << std::endl;
        std::cout << ", init yaw is : " << yaw*180/CV_PI << std::endl;
        // ypr
        Eigen::Matrix3d R_Init;  // Rwc0
        R_Init = Eigen::AngleAxisd(0, Eigen::Vector3d::UnitZ()) *
                Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());

        //
        Eigen::Matrix3d R_tmp;
        R_tmp << 0,-1,0,
            1,0,0,
            0,0,1;
        R_Init = R_tmp*R_Init;
        // R_ = SO3(Init_q); //update R
        R_ = SO3(R_Init); //update R
        // Q_ = Init_q;
        v_ = Vec3::Zero();
        p_ = Vec3::Zero();

        is_Imu_Init = true;
        //
        timestamp_ = imu.timestamp_;
        last_gyro_ = imu.gyro_;
        last_acc_ = imu.acce_;
    }

    void Set_ba_bg(const Vec3 &_ba, const Vec3 &_bg)
    {
        ba_ = _ba;
        bg_ = _bg;
    }

    void Update_Position(const Vec3 &P_up)
    {
        p_ = P_up;
    }

    void Update_Velocty(const Vec3 &V_up)
    {
        v_ = V_up;
    }

    void Update_R(const SO3 &R_up)
    {
        R_ = R_up;
    }

    void Reset_PVQ()
    {
        Eigen::Quaterniond q0(1,0,0,0);
        R_ = SO3(q0);
        v_ = Vec3::Zero();
        p_ = Vec3::Zero();
    }

    // 增加imu读数
    void AddIMU(const IMU& imu) {
        // check
        // if (!is_Imu_Init) {
        //     std::cout << "Please init IMU first!" << std::endl;
        //     return ;
        // }
        
        double dt = imu.timestamp_ - timestamp_;
        if (dt > 0 && dt < 0.1) { 
            // 假设IMU时间间隔在0至0.01以内
            // std::cout << std::fixed << "imu dt is is : " << dt << std::endl;

            Eigen::Vector3d un_gyr = 0.5 * (last_gyro_ + imu.gyro_) - bg_;
            // std::cout << std::fixed << "now un_gyr norm is : " << un_gyr.norm() << std::endl;
            Eigen::Vector3d un_acc_0 = R_ * (last_acc_ - ba_) - gravity_;
            SO3 tmp_R = R_ * Sophus::SO3d::exp((imu.gyro_ - bg_) * dt);
            Eigen::Vector3d un_acc_1 = tmp_R * (imu.acce_ - ba_) - gravity_;
            Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
            // std::cout << std::fixed << "now un_acc norm is : " << un_acc.norm() << std::endl;

            // Eigen::Vector3d un_gyr = 0.5 * (last_gyro_ + imu.gyro_) - bg_;
            // // std::cout << std::fixed << "now un_gyr norm is : " << un_gyr.norm() << std::endl;
            // Eigen::Vector3d un_acc_0 = Q_ * (last_acc_ - ba_) - gravity_;
            // Eigen::Quaterniond tmp_Q;
            // tmp_Q = Q_ * Eigen::Quaterniond(1, un_gyr(0) * dt / 2, un_gyr(1) * dt / 2, un_gyr(2) * dt / 2);
            // tmp_Q.normalize();
            // Eigen::Vector3d un_acc_1 = tmp_Q * (imu.acce_ - ba_) - gravity_;
            // Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
            // std::cout << std::fixed << "now un_acc norm is : " << un_acc.norm() << std::endl;

            if(un_gyr.norm()< 0.01 && un_acc.norm() < 0.1) {
                is_Imu_Stationary = true;
            }
            else{ //imu stand, should calculate pitch and roll from gravity
                is_Imu_Stationary = false;
            }

            if (!is_Imu_Stationary) {
                // Q_ = Q_ * Eigen::Quaterniond(1, un_gyr(0) * dt / 2, un_gyr(1) * dt / 2, un_gyr(2) * dt / 2);
                // Q_.normalize();
                p_ = p_ + dt * v_ + 0.5 * dt * dt * un_acc;
                v_ = v_ + dt * un_acc;
                R_ = R_ * Sophus::SO3d::exp((imu.gyro_ - bg_) * dt);
            }
            else{ //imu stand, should calculate pitch and roll from gravity
                v_ = {0,0,0};
                // bg += un_gyr;
                // ba_ += un_acc;
            }
        }
        else {
            // Q_ = {1,0,0,0};
            // v_ = {0,0,0};
            // p_ = {0,0,0};
            std::cout << "imu dt is error!" << std::endl;
            std::cout << "imu dt is is : " << dt << std::endl;
        }

        // 更新时间
        timestamp_ = imu.timestamp_;
        last_gyro_ = imu.gyro_;
        last_acc_ = imu.acce_ ;
    }

    /// 组成NavState
    // NavStated GetNavState() const { return NavStated(timestamp_, R_, p_, v_, bg_, ba_); }
    bool is_Imu_Init = false;
    bool is_Imu_Stationary = false;

    SO3 GetR() const { return R_; }
    // Eigen::Quaterniond GetQ() const { return Q_; }
    Vec3 GetV() const { return v_; }
    Vec3 GetP() const { return p_; }

   private:
    // 累计量
    SO3 R_;
    // Eigen::Quaterniond Q_;
    Vec3 v_;
    Vec3 p_;

    double timestamp_ = 0.0;
    int cnt = 0;
    //
    Vec3 last_gyro_, last_acc_;
    // 零偏，由外部设定
    Vec3 bg_ = Vec3::Zero();
    Vec3 ba_ = Vec3::Zero();

    Vec3 gravity_ = Vec3(0, 0, 9.8);  // 重力
};

}

#endif  // IMU_H

