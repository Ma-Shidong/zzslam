//
// Created by Huws on 2024/01/04, Modified from the code of Dr. Gao Xiang.
//

#ifndef ZZSLAM_ESKF_HPP
#define ZZSLAM_ESKF_HPP

// #include "common/eigen_types.h"
// #include "common/gnss.h"
// #include "common/imu.h"
// #include "common/math_utils.h"
// #include "common/nav_state.h"
// #include "common/odom.h"

#include "common_include.h"
#include "nav_state.h"
#include "imu.h"
// #include <glog/logging.h>
#include <iomanip>

namespace myslam {

// 常量定义
constexpr double kDEG2RAD = M_PI / 180.0;  // deg->rad
constexpr double kRAD2DEG = 180.0 / M_PI;  // rad -> deg

/**
 * 书本第3章介绍的误差卡尔曼滤波器
 * 可以指定观测GNSS的读数，GNSS应该事先转换到车体坐标系
 *
 * 本书使用15维的ESKF，标量类型可以由S指定，默认取double
 * 变量顺序：p, v, R, bg, ba, grav，与书本对应
 * @tparam S    状态变量的精度，取float或double
 */
template <typename S = double>
class ESKF {
   public:
    /// 类型定义
    using SO3 = Sophus::SO3<S>;                     // 旋转变量类型
    using Vec3T = Eigen::Matrix<S, 3, 1>;            // 向量类型
    using Vec15T = Eigen::Matrix<S, 15, 1>;         // 15维向量类型
    using Mat3T = Eigen::Matrix<S, 3, 3>;           // 3x3矩阵类型
    using MotionNoiseT = Eigen::Matrix<S, 15, 15>;  // 运动噪声类型
    using OdomNoiseT = Eigen::Matrix<S, 3, 3>;      // 里程计噪声类型
    using GnssNoiseT = Eigen::Matrix<S, 6, 6>;      // VO噪声类型
    using Mat15T = Eigen::Matrix<S, 15, 15>;        // 15维方差类型
    using NavStateT = NavState<S>;                  // 整体名义状态变量类型

    struct Options {
        Options() = default;

        /// IMU 测量与零偏参数
        double imu_dt_ = 0.01;  // IMU测量间隔 10ms = 100HZ
        // NOTE IMU噪声项都为离散时间，不需要再乘dt，可以由初始化器指定IMU噪声
        double gyro_var_ = 1e-5;       // 陀螺测量标准差 //都只到数量级
        double acce_var_ = 0.1;       // 加计测量标准差
        double bias_gyro_var_ = 1e-6;  // 陀螺零偏游走标准差
        double bias_acce_var_ = 0.01;  // 加计零偏游走标准差

        /// 里程计参数
        double odom_var_ = 0.5;
        double odom_span_ = 0.1;        // 里程计测量间隔
        double wheel_radius_ = 0.155;   // 轮子半径
        double circle_pulse_ = 1024.0;  // 编码器每圈脉冲数

        /// RTK 观测参数
        double gnss_pos_noise_ = 0.1;                   // GNSS位置噪声
        double gnss_height_noise_ = 0.1;                // GNSS高度噪声
        double gnss_ang_noise_ = 1.0 * kDEG2RAD;  // GNSS旋转噪声

        /// 其他配置
        bool update_bias_gyro_ = true;  // 是否更新陀螺bias
        bool update_bias_acce_ = true;  // 是否更新加计bias

        // bool update_bias_gyro_ = false;  // 是否更新陀螺bias
        // bool update_bias_acce_ = false;  // 是否更新加计bias

    };

    /**
     * 初始零偏取零
     */
    ESKF(Options option = Options()) : options_(option) { BuildNoise(option); }

    /**
     * 设置初始条件
     * @param options 噪声项配置
     * @param init_bg 初始零偏 陀螺
     * @param init_ba 初始零偏 加计
     * @param gravity 重力
     */
    void SetInitialConditions(Options options, const Vec3T& init_bg, const Vec3T& init_ba,
                              const Vec3T& gravity = Vec3T(0, 0, -9.8)) {
        BuildNoise(options);
        options_ = options;
        bg_ = init_bg;
        ba_ = init_ba;
        g_ = gravity;
        cov_ = Mat15T::Identity() * 1e-4;
    }

    /// 使用IMU递推
    bool Predict(const IMU& imu);

    /// 使用轮速计观测
    // bool ObserveWheelSpeed(const Odom& odom);

    /// 使用GPS观测
    // bool ObserveGps(const GNSS& gnss);

    /**
     * 使用SE3进行观测
     * @param pose  观测位姿
     * @param trans_noise 平移噪声
     * @param ang_noise   角度噪声
     * @return
     */
    bool ObserveSE3(const SE3& pose, double trans_noise = 0.1, double ang_noise = 1.0 * kDEG2RAD);

    /// accessors
    /// 获取全量状态
    NavStateT GetNominalState() const { return NavStateT(current_time_, R_, p_, v_, bg_, ba_); }

    /// 获取SE3 状态
    SE3 GetNominalSE3() const { return SE3(R_, p_); }

    /// 设置状态X
    void SetX(const NavStated& x, const Vec3& grav) {
        current_time_ = x.timestamp_;
        R_ = x.R_;
        p_ = x.p_;
        v_ = x.v_;
        bg_ = x.bg_;
        ba_ = x.ba_;
        g_ = grav;
    }


    /// 设置协方差
    void SetCov(const Mat15T& cov) { cov_ = cov; }

    /// 获取重力
    Vec3 GetGravity() const { return g_; }

   private:
    void BuildNoise(const Options& options) {
        double ev = options.acce_var_;  // 加计测量标准差 1e-2
        double et = options.gyro_var_;  // 陀螺测量标准差 1e-5
        double eg = options.bias_gyro_var_;  // 陀螺零偏游走标准差
        double ea = options.bias_acce_var_;  // 加计零偏游走标准差

        double ev2 = ev;  // * ev; // 加计测量标准差 1e-2
        double et2 = et;  // * et;
        double eg2 = eg;  // * eg;
        double ea2 = ea;  // * ea; // 加计零偏游走标准差 1e-4

        // 设置过程噪声
        Q_.diagonal() << 0, 0, 0, ev2, ev2, ev2, et2, et2, et2, eg2, eg2, eg2, ea2, ea2, ea2;

        // 设置里程计噪声
        double o2 = options_.odom_var_ * options_.odom_var_;
        odom_noise_.diagonal() << o2, o2, o2;

        // 设置GNSS状态
        double gp2 = options.gnss_pos_noise_ * options.gnss_pos_noise_;
        double gh2 = options.gnss_height_noise_ * options.gnss_height_noise_;
        double ga2 = options.gnss_ang_noise_ * options.gnss_ang_noise_;
        gnss_noise_.diagonal() << gp2, gp2, gh2, ga2, ga2, ga2;  // tx ty tz rx ry rz 
    }

    /// 更新名义状态变量，重置error state
    void UpdateAndReset() {
        p_ += dx_.template block<3, 1>(0, 0);  //px = px + dx
        v_ += dx_.template block<3, 1>(3, 0);  //pv = pv + dv
        R_ = R_ * SO3::exp(dx_.template block<3, 1>(6, 0));

        if (options_.update_bias_gyro_) {
            bg_ += dx_.template block<3, 1>(9, 0);
        }

        if (options_.update_bias_acce_) {
            ba_ += dx_.template block<3, 1>(12, 0);
        }

        // g_ += dx_.template block<3, 1>(15, 0);

        ProjectCov();
        dx_.setZero();
    }

    /// 对P阵进行投影，参考式(3.63)
    void ProjectCov() {
        Mat15T J = Mat15T::Identity();
        J.template block<3, 3>(6, 6) = Mat3T::Identity() - 0.5 * SO3::hat(dx_.template block<3, 1>(6, 0));
        cov_ = J * cov_ * J.transpose();
    }

    /// 成员变量
    double current_time_ = 0.0;  // 当前时间

    /// 名义状态
    Vec3T p_ = Vec3T::Zero();
    Vec3T v_ = Vec3T::Zero();
    SO3 R_;
    Vec3T bg_ = Vec3T::Zero();
    Vec3T ba_ = Vec3T::Zero();
    Vec3T g_{0, 0, -9.8};

    /// 误差状态
    Vec15T dx_ = Vec15T::Zero();

    /// 协方差阵
    Mat15T cov_ = Mat15T::Identity();

    /// 噪声阵
    MotionNoiseT Q_ = MotionNoiseT::Zero();
    OdomNoiseT odom_noise_ = OdomNoiseT::Zero();
    GnssNoiseT gnss_noise_ = GnssNoiseT::Zero();

    /// 标志位
    bool first_gnss_ = true;  // 是否为第一个gnss数据

    /// 配置项
    Options options_;
};

using ESKFD = ESKF<double>;
using ESKFF = ESKF<float>;

template <typename S>
bool ESKF<S>::Predict(const IMU& imu) {
    assert(imu.timestamp_ >= current_time_);

    double dt = imu.timestamp_ - current_time_;
    if (dt > (5 * options_.imu_dt_) || dt < 0) {
        // 时间间隔不对，可能是第一个IMU数据，没有历史信息
        LOG(INFO) << "skip this imu because dt_ = " << dt;
        current_time_ = imu.timestamp_;
        return false;
    }

    // nominal state 递推 , 改用中值积分
    Vec3T new_p = p_ + v_ * dt + 0.5 * (R_ * (imu.acce_ - ba_)) * dt * dt + 0.5 * g_ * dt * dt;
    Vec3T new_v = v_ + R_ * (imu.acce_ - ba_) * dt + g_ * dt;
    SO3 new_R = R_ * SO3::exp((imu.gyro_ - bg_) * dt);

    R_ = new_R;
    v_ = new_v;
    p_ = new_p;
    // 其余状态维度不变

    // error state 递推
    // 计算运动过程雅可比矩阵 F，见(3.47)
    // F实际上是稀疏矩阵，也可以不用矩阵形式进行相乘而是写成散装形式，这里为了教学方便，使用矩阵形式
    Mat15T F = Mat15T::Identity();                                                 // 主对角线
    F.template block<3, 3>(0, 3) = Mat3T::Identity() * dt;                         // p 对 v
    F.template block<3, 3>(3, 6) = -R_.matrix() * SO3::hat(imu.acce_ - ba_) * dt;  // v对theta
    F.template block<3, 3>(3, 12) = -R_.matrix() * dt;                             // v 对 ba
    // F.template block<3, 3>(3, 15) = Mat3T::Identity() * dt;                        // v 对 g
    F.template block<3, 3>(6, 6) = SO3::exp(-(imu.gyro_ - bg_) * dt).matrix();     // theta 对 theta
    F.template block<3, 3>(6, 9) = -Mat3T::Identity() * dt;                        // theta 对 bg

    // mean and cov prediction
    // dx_ = F * dx_;  // 这行其实没必要算，dx_在重置之后应该为零，因此这步可以跳过，但F需要参与Cov部分计算，所以保留
    dx_ = Vec15T::Zero();
    cov_ = F * cov_.eval() * F.transpose() + Q_;
    // std::cout << "now time is : "  << imu.timestamp_ << std::endl;
    // std::cout << "cov_ is : " <<  cov_ << std::endl;
    current_time_ = imu.timestamp_;
    return true;
}

// template <typename S>
// bool ESKF<S>::ObserveWheelSpeed(const Odom& odom) {
//     assert(odom.timestamp_ >= current_time_);
//     // odom 修正以及雅可比
//     // 使用三维的轮速观测，H为3x15，大部分为零
//     Eigen::Matrix<S, 3, 15> H = Eigen::Matrix<S, 3, 15>::Zero();
//     H.template block<3, 3>(0, 3) = Mat3T::Identity();

//     // 卡尔曼增益
//     Eigen::Matrix<S, 15, 3> K = cov_ * H.transpose() * (H * cov_ * H.transpose() + odom_noise_).inverse();

//     // velocity obs
//     double velo_l = options_.wheel_radius_ * odom.left_pulse_ / options_.circle_pulse_ * 2 * M_PI / options_.odom_span_;
//     double velo_r =
//         options_.wheel_radius_ * odom.right_pulse_ / options_.circle_pulse_ * 2 * M_PI / options_.odom_span_;
//     double average_vel = 0.5 * (velo_l + velo_r);

//     Vec3T vel_odom(average_vel, 0.0, 0.0);
//     Vec3T vel_world = R_ * vel_odom;

//     dx_ = K * (vel_world - v_);

//     // update cov
//     cov_ = (Mat15T::Identity() - K * H) * cov_;

//     UpdateAndReset();
//     return true;
// }

// template <typename S>
// bool ESKF<S>::ObserveGps(const GNSS& gnss) {
//     /// GNSS 观测的修正
//     assert(gnss.unix_time_ >= current_time_);

//     if (first_gnss_) {
//         R_ = gnss.utm_pose_.so3();
//         p_ = gnss.utm_pose_.translation();
//         first_gnss_ = false;
//         current_time_ = gnss.unix_time_;
//         return true;
//     }

//     assert(gnss.heading_valid_);
//     ObserveSE3(gnss.utm_pose_, options_.gnss_pos_noise_, options_.gnss_ang_noise_);
//     current_time_ = gnss.unix_time_;

//     return true;
// }

template <typename S>
bool ESKF<S>::ObserveSE3(const SE3& pose, double trans_noise, double ang_noise) {
    /// 既有旋转，也有平移
    /// 观测状态变量中的p, R，H为6x15，其余为零
    Eigen::Matrix<S, 6, 15> H = Eigen::Matrix<S, 6, 15>::Zero();
    H.template block<3, 3>(0, 0) = Mat3T::Identity();  // P部分
    H.template block<3, 3>(3, 6) = Mat3T::Identity();  // R部分（3.66)

    // 卡尔曼增益和更新过程
    Vec6 noise_vec;
    noise_vec << trans_noise, trans_noise, trans_noise, ang_noise, ang_noise, ang_noise;

    Mat66 V = noise_vec.asDiagonal();
    Eigen::Matrix<S, 15, 6> K = cov_ * H.transpose() * (H * cov_ * H.transpose() + V).inverse();
    // std::cout << "K is : " <<  K << std::endl;

    // 更新x和cov
    Vec6 innov = Vec6::Zero();
    // innov = H*x;
    innov.template head<3>() = (pose.translation() - p_);          // 平移部分
    innov.template tail<3>() = (R_.inverse() * pose.so3()).log();  // 旋转部分(3.67)

    dx_ = K * innov;
    cov_ = (Mat15T::Identity() - K * H) * cov_;

    // std::cout << "now time is : "  << imu.timestamp_ << std::endl;
    // std::cout << "dx_ is : " <<  dx_ << std::endl;

    UpdateAndReset();
    return true;
}

}  // namespace sad

#endif  // ZZSLAM_ESKF_HPP
