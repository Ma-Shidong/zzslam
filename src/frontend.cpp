//
// Created by huws on 23-03-20.
//

#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include "algorithm.h"
// #include "backend.h"
#include "feature.h"
#include "frontend.h"
// #include "ceres_types.h"
// #include "g2o_types.h"
#include "map.h"
#include "viewer.h"
// #include "elas.h"
// #include "imu.h"

#define DEBUG 1
namespace myslam {

Frontend::Frontend() {
    // gftt_ = cv::GFTTDetector::create(num_features_, 0.01, 20);
    // num_features_init_ = Config::Get<int>("num_features_init");
    // num_features_ = Config::Get<int>("num_features");
    // pose_odom.clear();
    // pose_rtk.clear();

    Eigen::Matrix3d R_rc = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_rc; 
    R_rc << 
    0, 0, 1,
    -1, 0, 0,
    0, -1, 0;
    t_rc << 0.2, 0.0, 0.0;  
    T_RC_  = SE3(R_rc, t_rc);
    // R_ic <<  //feyman
    // -1, 0, 0,  //x=-x
    // 0, -1, 0, //y=-y
    // 0, 0, 1; //z=z
    // t_ic << 0.013606, -0.001586, -0.024862;  //feyman
    // SE3 T_ic_tmp(R_ic, t_ic);
    // T_ic_ = T_ic_tmp;
    // std::cout << "T_ci's translation is: " << T_ic_.inverse().translation() << std::endl;

    Vec3 gravity(0, 0, 9.7926);  // 重力方向,大小
    Vec3 init_bg(-0.000637802, 0.00126561, 0.0011152);
    Vec3 init_ba(-0.051374, -0.021086, -0.0403109);

    IMUIntegration imu_integ_tmp(gravity, init_bg, init_ba);
    imu_integ = imu_integ_tmp;
}

void reduceVector(std::vector<std::shared_ptr<Feature>> &v, std::vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

Eigen::Vector3d R2rpy(const Eigen::Matrix3d &R_input)
{
    double roll, pitch, yaw; // 定义欧拉角
    // 计算欧拉角，使用 atan2 的原因是为了保证计算的结果在 -pi 到 pi 之间
    pitch = asin(-R_input(2, 0));
    roll = atan2(R_input(2, 1), R_input(2, 2));
    yaw = atan2(R_input(1, 0), R_input(0, 0));

    return {roll, pitch, yaw};
}

void icp_nonlinear_eigen(const std::vector<Eigen::Vector3d> &pts_odom,
                        const std::vector<Eigen::Vector3d> &pts_rtk,
                        Sophus::SE3d &T_OG_estimate)
{
  const int iterations = 10;
  double cost = 0, lastCost = 0;
  Sophus::SE3d T_OG;
  typedef Eigen::Matrix<double, 6, 1> Vector6d;

  for (int iter = 0; iter < iterations; iter++) {
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Vector6d b = Vector6d::Zero();
    cost = 0;
    // compute cost
    for (size_t i = 0; i < pts_odom.size(); i++)
    {
      Eigen::Vector3d pts2_predict = T_OG * pts_rtk[i];
      Eigen::Vector3d e =  pts_odom[i] - pts2_predict;
      cost += e.squaredNorm();

      Eigen::Matrix<double, 3, 6> J;

      J.block<3, 3>(0, 0) = -Eigen::Matrix3d::Identity();
      J.block<3, 3>(0, 3) = Sophus::SO3d::hat(pts2_predict);

      H += J.transpose() * J;
      b += -J.transpose() * e;
    }
    Vector6d dx;
    dx = H.ldlt().solve(b);
    
    if (isnan(dx[0])) {
      std::cout << "result is nan!" << std::endl;
      break;
    }

    if (iter > 0 && cost >= lastCost) {
      // cost increase, update is not good
      std::cout << "cost: " << cost << ", last cost: " << lastCost << std::endl;
      break;
    }

    // update your estimation
    T_OG = Sophus::SE3d::exp(dx) * T_OG;
    lastCost = cost;

    std::cout << "iteration " << iter << " cost=" << std::setprecision(12) << cost << std::endl;
    if (dx.norm() < 1e-6) {
      // converge
      break;
    }
  }

  T_OG_estimate = T_OG;
}

bool Frontend::inBorder(const cv::Point2f &pt)
{
    int col = current_frame_->left_img_.cols;
    int row = current_frame_->left_img_.rows;
    const int BORDER_SIZE = 1;
    int img_x = cvRound(pt.x);
    int img_y = cvRound(pt.y);
    return BORDER_SIZE <= img_x && img_x < col - BORDER_SIZE && BORDER_SIZE <= img_y && img_y < row - BORDER_SIZE;
}

SE3 Frontend::AddFrame(myslam::Frame::Ptr frame) {
    current_frame_ = frame;

    switch (status_) {
        case FrontendStatus::INITING:
            StereoInit();
            break;
        case FrontendStatus::TRACKING_GOOD:
        case FrontendStatus::TRACKING_BAD:
            Track();
            break;
        case FrontendStatus::LOST:
            Reset();
            break;
    }

    SE3 tcw_ = current_frame_->Pose();

    last_frame_ = current_frame_;
    return tcw_;
}

bool Frontend::Track() {
    // get imu data
    if(USE_IMU)
    {
        // imu_integ.Reset_PVQ();
        if (current_frame_->mvImuDatas.size()>0)  //check there has data
        {
            double imu_img_dt = current_frame_->time_stamp_ - current_frame_->mvImuDatas.back().timestamp_;
            // std::cout << "dt bewteen img time and last imu time is : " << imu_img_dt << std::endl;
            // update and position velocity
            // std::cout << "Twc translation is : " << current_frame_->Pose().inverse().translation().transpose() << std::endl;
            // Vec3 p_up = current_frame_->Pose().inverse().translation() - T_ic_.translation(); //twc  tbc
            // std::cout << "p_up is : " << p_up.transpose() << std::endl;

            // std::cout << "last_imu_p is : " << last_imu_p.transpose() << std::endl;
            imu_integ.Update_Position(last_imu_p);
            // std::cout << "last_imu_v is : " << last_imu_v.transpose() << std::endl;
            imu_integ.Update_Velocty(last_imu_v);

            for(auto imu_tmp : current_frame_->mvImuDatas)
            {
                imu_integ.AddIMU(imu_tmp);
            }
            // SE3 relative_motion_IMU_ij = SE3(deleta_R, delta_p);
            // SE3 relative_motion_ = T_ic_ .inverse() * relative_motion_IMU_ij.inverse() * T_ic_; // Tc2c1 = Tcb * Tb2b1 * Tbc
            is_imu_ok=true;
        }
        else{
            is_imu_ok=false;
            LOG(ERROR) << "This frame imu data is 0, imu data is unstalbe!";
            // 故意让程序崩 segment falut
            double imu_img_dt = current_frame_->time_stamp_ - current_frame_->mvImuDatas.back().timestamp_;
        }
    }

    // prediction
    if (last_frame_) {
        // 使用IMU预测
        if (0 && is_imu_ok)
        {
            // SE3 IMU_T_bi = SE3(last_imu_R, last_imu_p);
            // SE3 IMU_T_bj = SE3(imu_integ.GetR(), imu_integ.GetP());
            // SE3 IMU_T_bij = IMU_T_bi.inverse() * IMU_T_bj;  // Tb1b2 = Tb1w * Twb2
            // SE3 IMU_T_c2c1 = T_ic_ .inverse() * IMU_T_bij.inverse() * T_ic_; // Tc2c1 = Tcb * Tb2b1 * Tbc
            // relative_motion_ = IMU_T_c2c1;
            SO3 Rwi = imu_integ.GetR();

            Eigen::Matrix3d rotationMatrix = Rwi.unit_quaternion().toRotationMatrix();
            double roll, pitch, yaw; // 定义欧拉角
            // 计算欧拉角，使用 atan2 的原因是为了保证计算的结果在 -pi 到 pi 之间
            pitch = asin(-rotationMatrix(2, 0));
            roll = atan2(rotationMatrix(2, 1), rotationMatrix(2, 2));
            yaw = atan2(rotationMatrix(1, 0), rotationMatrix(0, 0));
            // 输出欧拉角 debug
            std::cout << "now roll is : " << roll*180/CV_PI << std::endl;
            std::cout << "now pitch is : " << pitch*180/CV_PI << std::endl;
            std::cout << "now yaw is : " << yaw*180/CV_PI << std::endl;

            SO3 Rcw = T_ic_.so3().inverse() * Rwi.inverse();
            SE3 relative_motion_imu_ = SE3(Rcw, relative_motion_.translation());
            Vec3 precidit_t = (relative_motion_ * last_frame_->Pose()).translation();
            SE3 imu_predict_pose(Rcw, precidit_t);
            current_frame_->SetPose(imu_predict_pose);
            // current_frame_->SetPose(relative_motion_ * last_frame_->Pose());

            // std::cout << "current_frame_ pose use imu to predict:"  << current_frame_->Pose().inverse().translation().transpose() << std::endl;
        }
        // 使用恒速模型预测
        else{
            current_frame_->SetPose(relative_motion_ * last_frame_->Pose());
        }
    }

    num_match_mpts = 0;
    tracking_inliers_ = 0;

    int num_track_last = TrackLastFrame();
    if (num_match_mpts > 12) {
        // TicToc t_1;
        // tracking_inliers_ = EstimateCurrentPose();
        tracking_inliers_ = EstimateCurrentPose_Eigen_GN();
        // tracking_inliers_ = EstimateCurrentPose_WithIMU_Ceres();
        // printf("EstimateCurrentPose cost %f ms.\n", t_1.toc());
    }
    // LOG(INFO) << "tracking_inliers_ is : " << tracking_inliers_;

    //
    mConfidence = tracking_inliers_*0.01;  //10=0.1, 100=1
    if (mConfidence>1.0)
    {
        mConfidence=1.0;
    }
    else if(mConfidence<0.1) {
        mConfidence=0.0;
    }
    
    double img_dt = current_frame_->time_stamp_ - last_frame_->time_stamp_;
    if(USE_IMU && is_imu_ok) {
        // if (img_dt > 0.05) //50ms
        // {
        //     std::cout << "img_dt is : " << img_dt << std::endl;
        // }

        SE3 IMU_T_bi = SE3(last_imu_R, last_imu_p);
        SE3 IMU_T_bj = SE3(imu_integ.GetR(), imu_integ.GetP());
        SE3 IMU_T_bij = IMU_T_bi.inverse() * IMU_T_bj;  // Tb1b2 = Tb1w * Twb2
        SE3 IMU_T_c2c1 = T_ic_ .inverse() * IMU_T_bij.inverse() * T_ic_; // Tc2c1 = Tcb * Tb2b1 * Tbc

        Eigen::Vector3d Imu_V = imu_integ.GetV();  //
        // std::cout << "IMU velocity in world frame is : " << Imu_V.transpose() << std::endl;
        
        // camera delta pvq  // Tcw
        SE3 Camera_T_c2c1 = current_frame_->Pose() * last_frame_->Pose().inverse();  // Tc2c1 = Tc2w * Twc1;
        // Eigen::Quaterniond Camera_Q_c2c1 = Camera_delta_c2c1.unit_quaternion();
        // SE3 Camera_delta_b1b2 = T_ic_ * Camera_delta_c2c1.inverse() * T_ic_.inverse();  // Tb1b2 = Tic * Tc1c2 * Tci 
        // std::cout << "Camera_delta_c2c1 xyz is : " << Camera_delta_c2c1.translation().transpose() << std::endl;
        // Eigen::Quaterniond Camera_Q = current_frame_->Pose().unit_quaternion();
        Vec3 Camera_delta_tw12 = current_frame_->Pose().inverse().translation() - last_frame_->Pose().inverse().translation();
        Vec3 Camera_V = Camera_delta_tw12/img_dt;
        // std::cout << "Camera velocity in world frame is : " << (Camera_delta_tw12/img_dt).transpose() << std::endl;
        // Vec3 Camera_P = Camera_T_c2c1.translation();
        
        // fuse R
        Eigen::Quaterniond Camera_Q_c2c1 = Camera_T_c2c1.unit_quaternion() ;
        Eigen::Quaterniond IMU_Q_c2c1 = IMU_T_c2c1.unit_quaternion();
        Eigen::Quaterniond fuse_Q_c2c1;
        fuse_Q_c2c1 = IMU_Q_c2c1.slerp(mConfidence, Camera_Q_c2c1);
        // fuse_Q_c2c1 = IMU_T_c2c1.unit_quaternion();

        // fuse V
        Eigen::Vector3d fuse_V;
        if(mConfidence > 0.4 && Camera_V.norm()<0.8) {
            fuse_V = Camera_V;
        }
        else{
            fuse_V = mConfidence*Camera_V + (1-mConfidence)*Imu_V;
        }
        // std::cout << "fuse velocity in world frame is : " << fuse_V.transpose() << std::endl;
        // fuse P
        Eigen::Vector3d fuse_P_c2c1;
        Vec3 IMU_P_c2c1 = IMU_T_c2c1.translation();
        Vec3 Camera_P_c2c1 = Camera_T_c2c1.translation();
        if (!imu_integ.is_Imu_Stationary)
        {
            fuse_P_c2c1 = mConfidence*Camera_P_c2c1 + (1-mConfidence)*IMU_P_c2c1;
        }
        else{
            fuse_P_c2c1 = IMU_P_c2c1;
        }

        SE3 fuse_Tc2c1(fuse_Q_c2c1, fuse_P_c2c1);
        SE3 fuse_pose = fuse_Tc2c1 * last_frame_->Pose();  //Tc2w = Tc2c1 * Tc1w
        // SE3 fuse_pose = T_ic_ .inverse() * IMU_T_bj;
        current_frame_->SetPose(fuse_pose);

        // update pvq
        last_imu_p = (current_frame_->Pose().inverse()*T_ic_.inverse()).translation();  //Twi = Twc * Tci
        last_imu_v = fuse_V;
        last_imu_R = imu_integ.GetR();
    }

    if (USE_GNSS)
    {
        // static int rtk_cnt = 0 ; 
        static bool is_rtk_init = false;
        Eigen::Vector3d t_wrc;
        double deleta_yaw = 0;

        if (is_rtk_init)
        {
            // predict 
            // tc1c2 = twc2 - twc1 //高中向量的减法
            Vec3 delta_X = current_frame_->Pose().inverse().translation() - last_frame_->Pose().inverse().translation();

            // Rc1c2 = Rc1w * Rwc2
            // SO3 delta_Rc1c2 = last_frame_->Pose().so3() * current_frame_->Pose().so3().inverse();  
            // SO3 delta_Rr1r2 = T_RC_.so3() * delta_Rc1c2 * T_RC_.so3().inverse();
            SO3 Rwr1 = last_frame_->Pose().so3().inverse() * T_RC_.so3().inverse(); //Rwr，这里认为 Rwc 就是 Rwr
            SO3 Rwr2 = current_frame_->Pose().so3().inverse() * T_RC_.so3().inverse(); //Rwr，这里认为 Rwc 就是 Rwr

            Vec3 last_rpy = R2rpy(Rwr1.matrix());
            Vec3 cur_rpy = R2rpy(Rwr2.matrix());
            double last_camera_yaw = last_rpy[2]; //Rwr1
            double cur_camera_yaw = cur_rpy[2]; //Rwr2
            deleta_yaw = cur_camera_yaw - last_camera_yaw;
            // printf("deleta_yaw is %f, last_camera_yaw is %f, cur_camera_yaw is %f.\n", 
            //         deleta_yaw*180/CV_PI, 
            //         last_camera_yaw*180/CV_PI, 
            //         cur_camera_yaw*180/CV_PI);
            
            yaw_ += deleta_yaw;
            X_ += delta_X;
            // X_[0] += delta_x_norm * cos(yaw_);
            // X_[1] += delta_x_norm * sin(yaw_);
            // X_[2] = delta_X[2];

        }

        //check gnss data is ok , check rkt status and obeserverd statelite number
        if (current_frame_->GPS_msg[3] == 4)
        {
            // // debug
            // printf("RTK msg x: %f, y: %f, z: %f, pose_type: %f.\n",
            //     current_frame_->GPS_msg[0],
            //     current_frame_->GPS_msg[1],
            //     current_frame_->GPS_msg[2],
            //     current_frame_->GPS_msg[3]);
            
            // if gnss is ok
            if (is_rtk_aligen) 
            {
                static double rtk_init_h = 0;
                // static SE3 Last_Twc_of_Rtk;
                static Eigen::Vector3d last_twrc;
                if (!is_rtk_init)
                {
                    rtk_init_h = current_frame_->GPS_msg[2] - current_frame_->Pose().inverse().translation()[2];
                    is_rtk_init = true;

                    // Eigen::Vector3d last_rtk_pose = {last_frame_->GPS_msg[0], last_frame_->GPS_msg[1], last_frame_->GPS_msg[2] - rtk_init_h};
                    Eigen::Vector3d rtk_pose = {current_frame_->GPS_msg[0], current_frame_->GPS_msg[1], current_frame_->GPS_msg[2] - rtk_init_h};
                    Eigen::Vector3d t_wr =  T_OG_ * rtk_pose; //twc //把rtk的ntr数据转换到local W下
                    SO3 Rwc = current_frame_->Pose().inverse().so3(); //Rwc
                    SO3 Rwr = Rwc * T_RC_.so3().inverse(); //Rwr，这里认为 Rwc 就是 Rwr
                    SE3 Twr = SE3(Rwr, t_wr);
                    SE3 Firsr_Twc_of_Rtk = Twr * T_RC_;
                    // Last_Twc_of_Rtk = Firsr_Twc_of_Rtk;
                    last_twrc = Firsr_Twc_of_Rtk.translation();
                    //init X
                    X_ = Firsr_Twc_of_Rtk.translation();
                    // init R
                    Vec3 init_rpy = R2rpy(Rwr.matrix());
                    yaw_ = init_rpy[2];
                    printf("rtk init rpy is : %f %f %f.\n", init_rpy[0], init_rpy[1], init_rpy[2]);
                }
                else
                {
                    // fuse pvq
                    Eigen::Vector3d rtk_pose = {current_frame_->GPS_msg[0], current_frame_->GPS_msg[1], current_frame_->GPS_msg[2] - rtk_init_h};
                    Eigen::Vector3d t_wr =  T_OG_ * rtk_pose; //twc //把rtk的ntr数据转换到local W下

                    SO3 Rwc = current_frame_->Pose().inverse().so3(); //Rwc
                    SO3 Rwr = Rwc * T_RC_.so3().inverse(); // Rwr = Rwc* Rcr
                    SE3 Twr = SE3(Rwr, t_wr);
                    SE3 Twc_of_Rtk = Twr * T_RC_; //Twc2
                    t_wrc = Twc_of_Rtk.translation();
                    
                    // error state from vio_pose and rtk pose
                    // 观测 - 预测  y = z - h(x)
                    Vec3 RTK_error = Twc_of_Rtk.translation() - X_;
                    double rtk_t_conf = 0.5*RTK_error.norm();
                    if(rtk_t_conf > 1.0) {
                        rtk_t_conf = 1;
                    }
                    else if(rtk_t_conf < 0.0) {
                        rtk_t_conf = 0;
                    }
                    // std::cout << "rtk_conf is : " << rtk_conf << std::endl;
                    
                    // update x = x + K(z-h(x))
                    X_ = X_ + rtk_t_conf*RTK_error;
                    // Vec3 fuse_twc = rtk_conf*RTK_error + current_frame_->Pose().inverse().translation();
                    // SE3 fuse_pose_Twc = SE3(Rwc, X);

                    // 计算观测角度 ，delta = cur - last
                    // Eigen::Vector3d delta_s = t_wrc - last_twrc;
                    double delta_x = t_wrc[0] - last_twrc[0];
                    double delta_y = t_wrc[1] - last_twrc[1];
                    double delta_z = t_wrc[2] - last_twrc[2];
                    double delta_xy_norm = sqrt(delta_x*delta_x + delta_y*delta_y);

                    // double rtk_roll = 0;
                    // double rtk_pitch = std::atan2(delta_z, delta_xy_norm);
                    double rtk_yaw = std::atan2(delta_y, delta_x); // arc -3.14 ~ 3.14
                    
                    // SO3 R_error;
                    double yaw_error = rtk_yaw - yaw_;

                    // 根据线速度和角速度来确定rtk观测的q的置信度
                    double rtk_q_conf = 0;
                    // double angluar_z; // 角速度可以从 deleta_yaw / t得到
                    // double linaer_x;  //线速度可以从 deleta_xy_norm / t得到
                    // 根RTK跳变时不能用
                    if (delta_xy_norm > 0.02 && delta_xy_norm < 0.2)
                    {
                        double delta_yaw_degree = deleta_yaw * 180 / CV_PI; //vio deleta yaw
                        // rtk_q_conf = 0.1 * fabs(yaw_error_degree); //5° 对应0.5权重，10°对应1权重
                        if(fabs(delta_yaw_degree) < 0.066) {
                            rtk_q_conf = 1;
                        }
                    }
                    else
                    {
                        rtk_q_conf = 0;
                    }
                    
                    if(rtk_q_conf > 1.0) {
                        rtk_q_conf = 1;
                    }
                    else if(rtk_q_conf < 0.0) {
                        rtk_q_conf = 0;
                    }
                    std::cout << "rtk_q_conf is : " << rtk_q_conf << std::endl;
                    // yaw_ = yaw_ + rtk_q_conf * yaw_error;
                    
                    last_twrc = t_wrc;
                }
            }
            //gnss is not aligen yet
            else
            {   
                static std::vector<Eigen::Vector3d> pose_odom, pose_rtk;
                static bool is_fisrt_rtk=true;
                static Eigen::Vector3d first_rtk_pose, first_odom_pose;
                // try to aligen
                // Eigen::Vector3d cur_odom_t = {current_frame_->Pose().inverse().translation()[0], current_frame_->Pose().inverse().translation()[1], 0};
                // cur_odom_t = cur_odom_t + T_RC_.translation();
                SE3 Twr = current_frame_->Pose().inverse() * T_RC_.inverse(); // Twr = Twc * Tcr;
                Eigen::Vector3d cur_odom_t = Twr.translation();
                cur_odom_t = {cur_odom_t[0], cur_odom_t[1], 0};
                pose_odom.push_back(cur_odom_t);
                Eigen::Vector3d cur_rtk_t = {current_frame_->GPS_msg[0], current_frame_->GPS_msg[1], 0};
                // Eigen::Vector3d cur_rtk_t = {current_frame_->GPS_msg[0], current_frame_->GPS_msg[1], current_frame_->GPS_msg[2]};
                pose_rtk.push_back(cur_rtk_t);

                if (is_fisrt_rtk)
                {
                    first_rtk_pose = cur_rtk_t;
                    first_odom_pose = cur_odom_t;
                    is_fisrt_rtk = false;
                }

                if (cur_odom_t.norm() > 1.1)
                {
                    std::cout << "pose_odom size is : " << pose_odom.size() << std::endl;
                    std::cout << "pose_rtk size is : " << pose_rtk.size() << std::endl;

                    std::cout << "(cur_rtk_t - first_rtk_pose).norm() is : " << (cur_rtk_t - first_rtk_pose).norm() << std::endl;
                    std::cout << "(cur_odom_t - first_odom_pose).norm() is : " << (cur_odom_t - first_odom_pose).norm() << std::endl;
                    // there should be to do a init optimation

                    // ICP 对齐算法
                    icp_nonlinear_eigen(pose_odom, pose_rtk, T_OG_);
                    Eigen::Matrix3d R = T_OG_.rotationMatrix();
                    Eigen::Vector3d t = T_OG_.translation();
                    std::cout << "ICP via icp_nonlinear_eigen results: " << std::endl;
                    std::cout << "R = " << R << std::endl;
                    std::cout << "t = " << t << std::endl;
                    
                    std::cout << "pose_odom[0] = " << pose_odom[0].transpose() << std::endl;
                    std::cout << "pose_rtk[0] = " << pose_rtk[0].transpose() << std::endl;
                    std::cout << "after aligen pose_rtk[0] = " << (T_OG_*pose_rtk[0]).transpose() << std::endl;

                    // std::cout << "pose_odom[100] = " << pose_odom[100].transpose() << std::endl;
                    // std::cout << "pose_rtk[100] = " << pose_rtk[100].transpose() << std::endl;
                    // std::cout << "after aligen pose_rtk[100] = " << (T_OG_*pose_rtk[100]).transpose() << std::endl;

                    is_rtk_aligen = true;
                    //释放内存
                    pose_odom.clear();
                    pose_rtk.clear();
                }
            }
        }

        if(viewer_) {
            viewer_->AddRTKPose(t_wrc);
            // viewer_->AddRTKPose(t_wr);
            if (is_rtk_init) {
                viewer_->AddFusePose(X_);
            }
        }
    }
    
    // LOG(INFO) << "Current Pose = \n" << current_frame_->Pose().matrix();

    if (tracking_inliers_ > num_features_tracking_) {
        // tracking good
        status_ = FrontendStatus::TRACKING_GOOD;
    } else if (tracking_inliers_ > num_features_tracking_bad_) {
        // tracking bad
        status_ = FrontendStatus::TRACKING_BAD;
    } else {
        LOG(WARNING) << "tracked map point num < 12 , track is very bad!";
        status_ = FrontendStatus::TRACKING_BAD;
        // lost
        // status_ = FrontendStatus::LOST;
        // 丢了以后靠IMU+轮子支撑，
        // 视觉这时候需要尝试恢复追踪，1，尝试提取足够的点，2，尝试三角化这些点，重新建立地图
    }
    // generateStereoPointCloud
    // cv::Mat dmap_tmp = generateDisparityMap(current_frame_->left_img_, current_frame_->right_img_);
    // generateStereoPointCloud(current_frame_->left_img_, dmap_tmp);
    //
    if (!imu_integ.is_Imu_Stationary)
    {
        InsertKeyframe();
    }
    // Tc2c1 = Tc2w * Twc1
    relative_motion_ = current_frame_->Pose() * last_frame_->Pose().inverse();

    if (viewer_) viewer_->AddCurrentFrame(current_frame_);
    return true;
}

bool Frontend::InsertKeyframe() {
    if (tracking_inliers_ >= num_features_needed_for_keyframe_) {
        // still have enough features, don't insert keyframe
        return false;
    }
    // current frame is a new keyframe
    current_frame_->SetKeyFrame();
    map_->InsertKeyFrame(current_frame_);

    LOG(INFO) << "Set frame " << current_frame_->id_ << " as keyframe " << current_frame_->keyframe_id_;

    // SetObservationsForKeyFrame();
    // detect new features
    DetectFeatures();  
    // track in right image
    FindFeaturesInRight();
    // triangulate map points
    TriangulateNewPoints();
    // todo:fuse mappoint , culling bad mappoint,and update mapponint

    // update backend because we have a new keyframe
    // backend_->UpdateMap();

    if (viewer_) viewer_->UpdateMap();
    return true;
}

// 为老的特征点添加观测
void Frontend::SetObservationsForKeyFrame() {
    for (auto &feat : current_frame_->features_left_) {
        auto mp = feat->map_point_.lock();
        if (mp) {
            mp->AddObservation(feat);
        }
    }
}

int Frontend::TriangulateNewPoints() 
{
    if (current_frame_->features_left_.size()==0) {
        return 0;
    }
    // std::vector<SE3> poses{camera_left_->pose(), camera_right_->pose()};
    //
    SE3 current_pose_Twc = current_frame_->Pose().inverse();
    int cnt_triangulated_pts = 0;
    for (size_t i = 0; i < current_frame_->features_left_.size(); ++i) {
        if (current_frame_->features_left_[i]->map_point_.expired() &&
            current_frame_->features_right_[i] != nullptr) 
        {    
            if (current_frame_->features_left_[i]->track_cnt<4)  //不稳定的点不三角化
                continue;
            //  计算深度
            float disparity = current_frame_->features_left_[i]->position_.pt.x -
                    current_frame_->features_right_[i]->position_.pt.x;
            if (disparity < 2.2f) 
                continue;
            double depth = camera_left_->fx_ * camera_left_->baseline_ / disparity;
            // if(depth > 60*camera_left_->baseline_ ) {
            //     continue;
            // }
            Vec3 pworld = camera_left_->pixel2camera(
                Vec2(current_frame_->features_left_[i]->position_.pt.x,
                    current_frame_->features_left_[i]->position_.pt.y),
                    depth);

            // Vec3 pworld = Vec3::Zero();
            // if (triangulation(poses, points, pworld) && pworld[2] > 0) {
            if(pworld[2] > 0.1) {
                auto new_map_point = MapPoint::CreateNewMappoint();
                pworld = current_pose_Twc * pworld;
                new_map_point->SetPos(pworld);
                new_map_point->AddObservation(current_frame_->features_left_[i]); //新点加观测
                // new_map_point->AddObservation(current_frame_->features_right_[i]);

                current_frame_->features_left_[i]->map_point_ = new_map_point;
                // current_frame_->features_right_[i]->map_point_ = new_map_point;
                map_->InsertMapPoint(new_map_point);
                cnt_triangulated_pts++;
            }
        }
    }
    // todo: try to triangulate far away point by find more match in active frame
    // std::unordered_map<unsigned long, MapPoint::Ptr> akf = map_->GetActiveMapPoints();
    // std::cout << "ActiveMapPoints size is : " << akf.size() << std::endl;

    LOG(INFO) << "new landmarks: " << cnt_triangulated_pts;
    return cnt_triangulated_pts;
}

int Frontend::EstimateCurrentPose_Eigen_GN()
{
    const int iterations = 10;
    const double eps = 1e-6;
    double cost = 0, lastCost = 0;
    //prepare data
    SE3 pose = current_frame_->Pose();
    Mat33 cam_K = camera_left_->K();
    double fx = cam_K(0, 0);
    double fy = cam_K(1, 1);
    double cx = cam_K(0, 2);
    double cy = cam_K(1, 2);
    //
    std::vector<Eigen::Vector3d> VecPoints_3d;
    std::vector<Eigen::Vector2d> VecPoints_2d;
    int mp_matched_cnt = 0;
    int inner_cnt = 0;
    for (auto& fea: current_frame_->features_left_) {
        if (fea->is_outlier_) {
            continue;
        }
        auto mp = fea->map_point_.lock();
        if (mp) { // if this point has been triangulated
            Eigen::Vector3d pt3d = mp->pos_;
            Eigen::Vector2d pt2d = Eigen::Vector2d(fea->position_.pt.x, fea->position_.pt.y);
            VecPoints_3d.emplace_back(pt3d);
            VecPoints_2d.emplace_back(pt2d);
            mp_matched_cnt++;
        }
    }
    // check
    // if(mp_matched_cnt < 12) {
    //     LOG(WARNING) << "mp_matched_cnt is not enough!" ;
    //     return 1;
    // }
    //iteration optimation begin
    for (int iter = 0; iter < iterations; iter++) {
        Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
        Vec6 g = Vec6::Zero();
        cost = 0;
        // compute cost,计算所有点的重投影误差
        for (int i = 0; i < VecPoints_3d.size(); i++) {
            //先把3D点变换到当前相机坐标系下
            Eigen::Vector3d pc = pose * VecPoints_3d[i]; // Pc = Tcw × Pw
            double inv_z = 1.0 / pc[2];
            double inv_z2 = inv_z * inv_z; //1/z^2
            //然后把当前坐标系下的3D点投影到2D像素平面
            Eigen::Vector2d proj(fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy);
            //重投影误差
            Eigen::Vector2d e = VecPoints_2d[i] - proj;
            //todo:对重投影误差做Huber鲁棒核函数的操作
            //累加每个点的重投影误差
            cost += e.squaredNorm();
            //计算这个点的 重投影误差 对 位姿T 的雅科比矩阵，比如 J11 是在位姿1看到了路标点P1,
            //J11=e11/x=(e11/T1,0,e11/P1,0,0,0,0),这个是二元优化的雅科比,大小和参与优化的位姿和看到的路标点数据有关
            //但在这里我们只需要优化一个位姿，那就是当前位姿，
            //e11=e1/T1,这个矩阵大小固定 2x6 ，这个是一元优化的雅科比
            Eigen::Matrix<double, 2, 6> J;
            J << -fx * inv_z,
                0,
                fx * pc[0] * inv_z2,
                fx * pc[0] * pc[1] * inv_z2,
                -fx - fx * pc[0] * pc[0] * inv_z2,
                fx * pc[1] * inv_z,
                0,
                -fy * inv_z,
                fy * pc[1] * inv_z2,
                fy + fy * pc[1] * pc[1] * inv_z2,
                -fy * pc[0] * pc[1] * inv_z2,
                -fy * pc[0] * inv_z;
            // H * delta_x = g
            // J(x).transpose * J(x) * delta_x = -J(x).transpose * error
            H += J.transpose() * J;
            g += -J.transpose() * e;
        }
        // dx是这次迭代计算的增量，也是我们根据李代数扰动模型计算的雅科比，得到的李代数增量
        Vec6 dx;
        dx = H.ldlt().solve(g);
        // check
        if (isnan(dx[0])) {
            // std::cout << "result is nan!" << std::endl;
            LOG(ERROR)<< "result is nan!" ;
            break;
        }
        // check
        if (iter > 0 && cost >= lastCost) {
            // cost increase, update is not good
            LOG(ERROR)<< "cost increase, update is not good!" ;
            // std::cout << "cost: " << cost << ", last cost: " << lastCost << std::endl;
            break;
        }
        // update your estimation
        pose = Sophus::SE3d::exp(dx) * pose;
        lastCost = cost;
        // cout
        // std::cout << "iteration " << iter << " cost=" << std::setprecision(12) << cost << std::endl;
        // printf("dx.norm() is %f.\n", dx.norm());
        if (dx.norm() < eps) {
            // 当增量几乎不再变化的时候，converge
            break;
        }
    }

    // outliner rejection
    const double chi2_th = 5.991; //卡方检验
    for (auto& fea: current_frame_->features_left_) {
        auto mp = fea->map_point_.lock();
        if(mp) {
            Eigen::Vector2d pt2d_obs = Eigen::Vector2d(fea->position_.pt.x, fea->position_.pt.y);
            Eigen::Vector2d pt2d_reproject = camera_left_->world2pixel(mp->pos_, pose);
            Eigen::Vector2d delta = ( pt2d_reproject - pt2d_obs );
            // A*A = |A|*|A|*cos(0) = |A|^2 = (x^2 + y^2)
            double error2 = delta.dot ( delta );
            if ( error2 > chi2_th ) {
                fea->is_outlier_ = true;
                fea->map_point_.reset();
            }
            else{
                fea->is_outlier_ = false;
                inner_cnt++;
            }
        }
    }
    LOG(INFO) << "mp_matched_cnt is : " << mp_matched_cnt << ". inner_cnt is : " << inner_cnt;
    //update current pose
    current_frame_->SetPose(pose);
    //TODO:其实可以对内点进行一次优化，改善一下点的位置，或者考虑做一个深度滤波器？
    return inner_cnt;
}

int Frontend::EstimateCurrentPose_Eigen_LM()
{
    const int iterations = 10;
    const double eps = 1e-6;
    double cost = 0, new_cost = 0;
    double currentLambda = 0.01, tau = 0.00001;
    double maxDiagonal = 0;
    static double ni_ = 2.0;
    //prepare data
    SE3 pose = current_frame_->Pose();
    Mat33 cam_K = camera_left_->K();
    double fx = cam_K(0, 0);
    double fy = cam_K(1, 1);
    double cx = cam_K(0, 2);
    double cy = cam_K(1, 2);
    //
    std::vector<Eigen::Vector3d> VecPoints_3d;
    std::vector<Eigen::Vector2d> VecPoints_2d;
    int mp_matched_cnt = 0;
    int inner_cnt = 0;
    for (auto& fea: current_frame_->features_left_) {
        if(fea->is_outlier_)
            continue;
        auto mp = fea->map_point_.lock();
        if (mp) { // if this point has been triangulated
            Eigen::Vector3d pt3d = mp->pos_;
            Eigen::Vector2d pt2d = Eigen::Vector2d(fea->position_.pt.x, fea->position_.pt.y);
            VecPoints_3d.emplace_back(pt3d);
            VecPoints_2d.emplace_back(pt2d);
            mp_matched_cnt++;
        }
    }
    // check
    // if(mp_matched_cnt < 12) {
    //     LOG(WARNING) << "mp_matched_cnt is not enough!" ;
    //     return 1;
    // }
    // init LM
    // make Hessian_Init
    Eigen::Matrix<double, 6, 6> Hessian_Init = Eigen::Matrix<double, 6, 6>::Zero();
    for (int i = 0; i < VecPoints_3d.size(); i++) {
        //先把3D点变换到当前相机坐标系下
        Eigen::Vector3d pc = pose * VecPoints_3d[i]; // Pc = Tcw × Pw
        double inv_z = 1.0 / pc[2];
        double inv_z2 = inv_z * inv_z;
        Eigen::Vector2d proj(fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy);
        Eigen::Vector2d e = VecPoints_2d[i] - proj;
        cost += e.squaredNorm();
        Eigen::Matrix<double, 2, 6> J;
        J << -fx * inv_z,
            0,
            fx * pc[0] * inv_z2,
            fx * pc[0] * pc[1] * inv_z2,
            -fx - fx * pc[0] * pc[0] * inv_z2,
            fx * pc[1] * inv_z,
            0,
            -fy * inv_z,
            fy * pc[1] * inv_z2,
            fy + fy * pc[1] * pc[1] * inv_z2,
            -fy * pc[0] * pc[1] * inv_z2,
            -fy * pc[0] * inv_z;
        // J(x).transpose * J(x) * delta_x = -J(x).transpose * error
        Hessian_Init += J.transpose() * J;
    }
    //find maxDiagonal
    int size = Hessian_Init.cols();
    for (int i = 0; i < size; i++)
    {
        maxDiagonal = std::max(fabs(Hessian_Init(i, i)), maxDiagonal);
    }
    maxDiagonal = std::min(5e10, maxDiagonal);
    currentLambda = tau * maxDiagonal;
    // std::cout << "Init currentLambda is : " << currentLambda << std::endl;

    //iteration optimation begin
    for(int iter = 0; iter < iterations; iter++) {
        Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
        Vec6 g = Vec6::Zero();
        cost = 0;
        new_cost = 0;
        // compute cost,计算所有点的重投影误差
        for (int i = 0; i < VecPoints_3d.size(); i++) {
            //先把3D点变换到当前相机坐标系下
            Eigen::Vector3d pc = pose * VecPoints_3d[i]; // Pc = Tcw × Pw
            double inv_z = 1.0 / pc[2];
            double inv_z2 = inv_z * inv_z; //1/z^2
            //然后把当前坐标系下的3D点投影到2D像素平面
            Eigen::Vector2d proj(fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy);
            //重投影误差
            Eigen::Vector2d e = VecPoints_2d[i] - proj;
            //todo:对重投影误差做Huber鲁棒核函数的操作
            //累加每个点的重投影误差
            cost += e.squaredNorm();
            //计算这个点的 重投影误差 对 位姿T 的雅科比矩阵，比如 J11 是在位姿1看到了路标点P1,
            //J11=e11/x=(e11/T1,0,e11/P1,0,0,0,0),这个是二元优化的雅科比,大小和参与优化的位姿和看到的路标点数据有关
            //但在这里我们只需要优化一个位姿，那就是当前位姿，
            //e11=e1/T1,这个矩阵大小固定 2x6 ，这个是一元优化的雅科比
            Eigen::Matrix<double, 2, 6> J;
            J << -fx * inv_z,
                0,
                fx * pc[0] * inv_z2,
                fx * pc[0] * pc[1] * inv_z2,
                -fx - fx * pc[0] * pc[0] * inv_z2,
                fx * pc[1] * inv_z,
                0,
                -fy * inv_z,
                fy * pc[1] * inv_z2,
                fy + fy * pc[1] * pc[1] * inv_z2,
                -fy * pc[0] * pc[1] * inv_z2,
                -fy * pc[0] * inv_z;
            // H * delta_x = g
            // J(x).transpose * J(x) * delta_x = -J(x).transpose * error
            H += J.transpose() * J + currentLambda * Eigen::MatrixXd::Identity(6, 6);
            g += -J.transpose() * e;
        }
        // dx是这次迭代计算的增量，也是我们根据李代数扰动模型计算的雅科比，得到的李代数增量
        Vec6 dx;
        dx = H.ldlt().solve(g);
        // check dx
        if (isnan(dx[0])) {
            // std::cout << "result is nan!" << std::endl;
            LOG(ERROR)<< "result is nan!" ;
            break;
        }
        // check
        // if (iter > 0 && cost >= lastCost) {
        //     // cost increase, update is not good
        //     LOG(ERROR)<< "cost increase, update is not good!" ;
        //     // std::cout << "cost: " << cost << ", last cost: " << lastCost << std::endl;
        //     break;
        // }
        // 调整LM算法的参数lambda, Nielsen 策略
        double scale = 0;
        scale = 0.5* dx.transpose() * (currentLambda * dx + g);
        scale += 1e-6;    // make sure it's non-zero :)
        // compute new cost
        SE3 pose_tmp = Sophus::SE3d::exp(dx) * pose;
        for (int i = 0; i < VecPoints_3d.size(); i++) {
            Eigen::Vector3d pc = pose_tmp * VecPoints_3d[i]; // Pc = Tcw × Pw
            double inv_z = 1.0 / pc[2];
            double inv_z2 = inv_z * inv_z;
            Eigen::Vector2d proj(fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy);
            //重投影误差
            Eigen::Vector2d e = VecPoints_2d[i] - proj;
            new_cost += e.squaredNorm();
        }
        cost *= 0.5;
        new_cost *= 0.5;
        double rho = (cost - new_cost) / scale;
        if (rho > 0 && isfinite(new_cost))   // last step was good, 误差在下降
        {
            double alpha = 1. - pow((2 * rho - 1), 3);
            alpha = std::min(alpha, 2. / 3.);
            double scaleFactor = (std::max)(1. / 3., alpha);
            currentLambda *= scaleFactor;
            ni_ = 2;
            // currentChi_ = tempChi;
            // return true;
        } else {
            currentLambda *= ni_;
            ni_ *= 2;
            // return false;
            LOG(ERROR)<< "cost increase, update is not good!" ;
            std::cout << "new cost: " << new_cost << ", last cost: " << cost << std::endl;
            continue;
        }
        // printf("after opt newcost is %f.\n", new_cost);
        // printf("after adjust currentLambda is %f.\n", currentLambda);
        // update your estimation
        pose = Sophus::SE3d::exp(dx) * pose;
        // lastCost = cost;
        // cout
        // std::cout << "iteration " << iter << " cost=" << std::setprecision(12) << cost << std::endl;
        // printf("dx.norm() is %f.\n", dx.norm());
        if (dx.norm() < eps) {
            // 当增量几乎不再变化的时候，converge
            // std::cout << "iteration " << iter << " final cost=" << std::setprecision(12) << new_cost << std::endl;
            break;
        }
    }

    // outliner rejection
    const double chi2_th = 5.991; //卡方检验
    for (auto& fea: current_frame_->features_left_) {
        auto mp = fea->map_point_.lock();
        if(mp) {
            Eigen::Vector2d pt2d_obs = Eigen::Vector2d(fea->position_.pt.x, fea->position_.pt.y);
            Eigen::Vector2d pt2d_reproject = camera_left_->world2pixel(mp->pos_, pose);
            Eigen::Vector2d delta = ( pt2d_reproject - pt2d_obs );
            // A*A = |A|*|A|*cos(0) = |A|^2 = (x^2 + y^2)
            double error2 = delta.dot ( delta );
            if ( error2 > chi2_th ) {
                fea->is_outlier_ = true;
                fea->map_point_.reset();
            }
            else{
                fea->is_outlier_ = false;
                inner_cnt++;
            }
        }
    }
    LOG(INFO) << "mp_matched_cnt is : " << mp_matched_cnt << ". inner_cnt is : " << inner_cnt;
    map_->CleanMap();
    //update current pose
    current_frame_->SetPose(pose);
    //TODO:其实可以对内点进行一次优化，改善一下点的位置，或者考虑做一个深度滤波器？
    return inner_cnt;
}

// int Frontend::EstimateCurrentPose() {
//     // setup g2o
//     typedef g2o::BlockSolver_6_3 BlockSolverType;
//     typedef g2o::LinearSolverDense<BlockSolverType::PoseMatrixType>
//         LinearSolverType;
//     auto solver = new g2o::OptimizationAlgorithmLevenberg(
//         g2o::make_unique<BlockSolverType>(
//             g2o::make_unique<LinearSolverType>()));
//     g2o::SparseOptimizer optimizer;
//     optimizer.setAlgorithm(solver);
//     // vertex
//     VertexPose *vertex_pose = new VertexPose();  // camera vertex_pose
//     vertex_pose->setId(0);
//     vertex_pose->setEstimate(current_frame_->Pose());
//     optimizer.addVertex(vertex_pose);
//     // K
//     Mat33 K = camera_left_->K();
//     // edges
//     int index = 1;
//     std::vector<EdgeProjectionPoseOnly *> edges;
//     std::vector<Feature::Ptr> features;
//     for (size_t i = 0; i < current_frame_->features_left_.size(); ++i) {
//         auto mp = current_frame_->features_left_[i]->map_point_.lock();
//         if (mp) {
//             features.push_back(current_frame_->features_left_[i]);
//             EdgeProjectionPoseOnly *edge =
//                 new EdgeProjectionPoseOnly(mp->pos_, K);
//             edge->setId(index);
//             edge->setVertex(0, vertex_pose);
//             edge->setMeasurement(
//                 toVec2(current_frame_->features_left_[i]->position_.pt));
//             edge->setInformation(Eigen::Matrix2d::Identity());
//             edge->setRobustKernel(new g2o::RobustKernelHuber);
//             edges.push_back(edge);
//             optimizer.addEdge(edge);
//             index++;
//         }
//     }
//     // estimate the Pose the determine the outliers
//     const double chi2_th = 5.991;
//     int cnt_outlier = 0;
//     for (int iteration = 0; iteration < 4; ++iteration) {
//         vertex_pose->setEstimate(current_frame_->Pose());
//         optimizer.initializeOptimization();
//         optimizer.optimize(10);
//         cnt_outlier = 0;
//         // count the outliers
//         for (size_t i = 0; i < edges.size(); ++i) {
//             auto e = edges[i];
//             if (features[i]->is_outlier_) {
//                 e->computeError();
//             }
//             if (e->chi2() > chi2_th) {
//                 features[i]->is_outlier_ = true;
//                 e->setLevel(1);
//                 cnt_outlier++;
//             } else {
//                 features[i]->is_outlier_ = false;
//                 e->setLevel(0);
//             };
//             if (iteration == 2) {
//                 e->setRobustKernel(nullptr); //为什么第二次迭代要去掉鲁棒核函数？
//             }
//         }
//     }
//     LOG(INFO) << "Outlier/Inlier in pose estimating: " << cnt_outlier << "/"
//               << features.size() - cnt_outlier;
//     // Set pose and outlier
//     current_frame_->SetPose(vertex_pose->estimate());
//     for (auto &feat : features) {
//         if (feat->is_outlier_) {
//             feat->map_point_.reset();
//             // feat->is_outlier_ = false;  // maybe we can still use it in future
//         }
//     }
//     return features.size() - cnt_outlier;
// }

// use LK flow to estimate points in the last image
int Frontend::TrackLastFrame() 
{
    // LOG(INFO) << "Now tracking frame id : " << current_frame_->id_ <<" ." 
    //     << " And now stamp is : " << current_frame_->time_stamp_;

    // Step 0 准备匹配点
    std::vector<cv::Point2f> kps_last, kps_current;
    if (last_frame_->features_left_.size()>0) {
        for (auto &kp : last_frame_->features_left_) {
        // if (kp->map_point_.lock()) {
        //     // use project point
        //     auto mp = kp->map_point_.lock();
        //     auto px =
        //         camera_left_->world2pixel(mp->pos_, current_frame_->Pose());
        //     kps_last.push_back(kp->position_.pt);
        //     kps_current.push_back(cv::Point2f(px[0], px[1]));
        // } else {
            kps_last.push_back(kp->position_.pt);
            kps_current.push_back(kp->position_.pt);
        // }
        }
    }
    else{
        LOG(WARNING) << "Last frame have 0 feature, just try to detect new features.";
        DetectFeatures();
        return 0;
    }
    // Step 1 计算光流
    // TicToc t_1;
    std::vector<uchar> status;
    Mat error;
    cv::calcOpticalFlowPyrLK(
        last_frame_->left_img_, current_frame_->left_img_, kps_last, kps_current, 
        status, error, cv::Size(15, 15), 5,
        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
        cv::OPTFLOW_USE_INITIAL_FLOW);
    // LOG(INFO) << "tracker calcOpticalFlowPyrLK cost : " << t_1.toc() << " ms.";
    
    // Step 2 匹配点极限约束剔除outlier ,  opencv接口计算本质矩阵，某种意义也是一种对级约束的outlier剔除
    std::vector<uchar> status_2;
    cv::findFundamentalMat(kps_last, kps_current, cv::FM_RANSAC, 1.0, 0.99, status_2);
    for (size_t i = 0; i < status_2.size(); i++) {
        if (status[i] && !status_2[i]) {
            status[i] = 0;
        }
    }
    // step 3 
    int num_good_pts = 0;
    // int num_match_mpts = 0;
    cv::Mat kp_im_show = current_frame_->left_img_.clone();
    cv::cvtColor(kp_im_show, kp_im_show, cv::COLOR_GRAY2BGR);
    for (size_t i = 0; i < status.size(); i++) {
        if (status[i] && inBorder(kps_current[i])) {
            cv::KeyPoint kp(kps_current[i], 7);
            Feature::Ptr feature(new Feature(current_frame_, kp));
            feature->id_ = last_frame_->features_left_[i]->id_;  //把追踪到的上一帧特征点ID给到当前帧
            feature->track_cnt = last_frame_->features_left_[i]->track_cnt + 1;  //追踪次数+1
            if ( last_frame_->features_left_[i]->map_point_.lock()) {
                feature->map_point_ = last_frame_->features_left_[i]->map_point_;  //匹配上了就直接把上一帧的地图点拿过来
                // num_match_mpts++;
            }
            current_frame_->features_left_.push_back(feature);
            // num_good_pts++;
        }
    }
    // step 4 mask剔除点,优先保留观测次数多的点
    cv::Mat mask_for_redu_feat(current_frame_->left_img_.size(), CV_8UC1, cv::Scalar(255));
    // 根据追踪次数给特征点重新排个序 , 利用光流特点，追踪多的稳定性好，排前面
    std::vector< std::pair<int, Feature::Ptr>> cnt_pts_id;
    for (int i = 0; i < current_frame_->features_left_.size(); i++) {
        cnt_pts_id.push_back(std::make_pair(current_frame_->features_left_[i]->track_cnt, current_frame_->features_left_[i]));
    }
    sort(cnt_pts_id.begin(), cnt_pts_id.end(),
    [](const std::pair<int, Feature::Ptr> &a, const std::pair<int, Feature::Ptr> &b){
        return a.first > b.first;
    });
    //清除原来的feat
    current_frame_->features_left_.clear();
    //重新塞
    for (auto &it : cnt_pts_id) {
        if (mask_for_redu_feat.at<uchar>(it.second->position_.pt) == 255) {
            // opencv函数，把周围一个圆内全部置0,这个区域不允许别的特征点存在，避免特征点过于集中
            cv::circle(mask_for_redu_feat, it.second->position_.pt, MIN_DIS, 0, -1);
            num_good_pts++;
            current_frame_->features_left_.push_back(it.second);
            if ( it.second->map_point_.lock()) {
                num_match_mpts++;
            }
        }
    }
    #if DEBUG
    // draw optical tracker result
    std::vector<cv::Point2f> Last_kps_pt, Current_kps_pt;
    std::vector<int> Last_frame_matched_index;
    std::vector<int> Cur_frame_matched_index;
    int cnt_match = 0;
    cnt_match = FindMatch(last_frame_, current_frame_, 
        Last_kps_pt, Current_kps_pt,
        Last_frame_matched_index, Cur_frame_matched_index);
    for (size_t i = 0; i < Current_kps_pt.size(); i++)
    {
        double len = std::min(1.0, 1.0 * current_frame_->features_left_[Cur_frame_matched_index[i]]->track_cnt / 7);
        cv::circle(kp_im_show, Current_kps_pt.at(i), 3, cv::Scalar(255 * (1 - len), 0, 255 * len), cv::FILLED); //BGR
        cv::line(kp_im_show, Last_kps_pt.at(i), Current_kps_pt.at(i), cv::Scalar(0, 255, 0), 1);
    }
    LOG(INFO) << "CalcOpticalFlowPyrLK has tracked " << num_good_pts << " last frame feature point." 
            << " And matchd " << num_match_mpts << " Map Point.";
    cv::imshow("kp_im_show",kp_im_show);
    #endif
    // step 5 detect new feature point
    if(num_good_pts < 150) {
        DetectFeatures();
    }
    return num_good_pts;
}

bool Frontend::StereoInit() {
    if (USE_IMU && current_frame_->mvImuDatas.size()<3)
    {
        LOG(INFO) << "wait IMU data to stable";
        return false;
    }
    
    int num_features_left = DetectFeatures();
    int num_coor_features = FindFeaturesInRight();
    if (num_coor_features < num_features_init_) {
        return false;
    }

    bool build_map_success = BuildInitMap();
    if (build_map_success) {
        status_ = FrontendStatus::TRACKING_GOOD;
        if (viewer_) {
            viewer_->AddCurrentFrame(current_frame_);
            viewer_->UpdateMap();
        }
        LOG(INFO) << "StereoInit Sccuess!";
        return true;
    }
    LOG(INFO) << "StereoInit failed!";
    return false;
}

int Frontend::DetectFeatures() {
    cv::Mat mask(current_frame_->left_img_.size(), CV_8UC1, 255);
    for (auto &feat : current_frame_->features_left_) {
        cv::circle(mask, feat->position_.pt, MIN_DIS, 0, cv::FILLED);
    }
    // cv::imshow("mask",mask);
    std::vector<cv::Point2f> keypoints;
    keypoints.clear();
    // Eigen::Vector2d th(40, 20);
    // GridFastDetector(current_frame_->left_img_, keypoints, mask, th, 30);
    int feat_num = 200 - current_frame_->features_left_.size();
    // if (feat_num<0) {
    //     LOG(ERROR) << "current_frame_->features_left_.size() is : " << current_frame_->features_left_.size();
    //     LOG(ERROR) << "feat_num<0!";
    //     feat_num=1;
    // }
    if (feat_num>0)
    {
        cv::goodFeaturesToTrack(current_frame_->left_img_, keypoints, feat_num, 0.01, MIN_DIS, mask);
    }
    
    int cnt_detected = 0;
    for (auto &kp : keypoints) {
        cv::KeyPoint kp_tmp(kp, 7);
        Feature::Ptr feature_new = Feature::CreateFeature();
        feature_new->frame_ = current_frame_;
        feature_new->position_ = kp_tmp;
        current_frame_->features_left_.push_back(feature_new);
        cnt_detected++;
    }
    LOG(INFO) << "Detect " << cnt_detected << " new features";
    return cnt_detected;
}

void Frontend::GridFastDetector(
    const cv::Mat& image_input, 
    std::vector<cv::Point2f>& kps, 
    const cv::Mat& mask,
    Eigen::Vector2d& GaryThreshold, 
    int blockSize)
{
    // TicToc t_1;
    const int Border = 3;

    int gridWidth = blockSize;
    int gridHeight = blockSize;

    int numCols = image_input.cols / gridWidth;
    int numRows = image_input.rows / gridHeight;

    int cnt = 0;
    std::vector<cv::KeyPoint> init_Pixels;
    init_Pixels.clear();
    cv::Mat img_show;
    cv::cvtColor(image_input, img_show, cv::COLOR_GRAY2BGR);
    //todo: paraller for, maybe use tbb
    for (int row = 0; row < numRows; row++)
    {
        for (int col = 0; col < numCols; col++)
        {
            if(col * gridWidth + Border + blockSize > image_input.cols-1) continue;
            if(row * gridHeight + Border + blockSize > image_input.rows-1) continue;

            cv::Rect patchROI(col * gridWidth + Border, row * gridHeight + Border, gridWidth, gridHeight);

            // 绘制矩形框
            // cv::rectangle(img_show, patchROI, cv::Scalar(0, 255, 0), 1);  // 使用绿色绘制矩形框，线宽为1
            // cv::waitKey(0);
            //
            std::vector<cv::KeyPoint> patchKeypoints;
            cv::FAST(image_input(patchROI), patchKeypoints, GaryThreshold(0), true);

            if(patchKeypoints.empty()) {
                cv::FAST(image_input(patchROI), patchKeypoints, GaryThreshold(1), true);
            }

            if(!patchKeypoints.empty()) {
                // 找到具有最大响应值的关键点
                cv::KeyPoint maxResponseKeypoint;
                float maxResponse = 0.0;
                for (const auto& kp : patchKeypoints)
                {
                    if (kp.response > maxResponse)
                    {
                        maxResponse = kp.response;
                        maxResponseKeypoint = kp;
                    }
                }
                maxResponseKeypoint.pt.x += col * blockSize + Border;
                maxResponseKeypoint.pt.y += row * blockSize + Border;
                if(mask.at<uchar>(maxResponseKeypoint.pt) > 0) {
                    cnt++;
                    init_Pixels.emplace_back(maxResponseKeypoint);
                }
            }
        }
    }

    cv::Size win_size = cv::Size(5, 5);
    cv::Size zero_zone = cv::Size(-1, -1);
    cv::TermCriteria term_crit = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.001);
    for (size_t i = 0; i < init_Pixels.size(); i++) {
        kps.push_back(init_Pixels.at(i).pt);
    }
    // Finally get sub-pixel for all extracted features
    if(!kps.empty()) {
        cv::cornerSubPix(image_input, kps, win_size, zero_zone, term_crit);
    }

    // printf("GridFastDetector cost %f ms.\n",t_1.toc());
    // cv::Mat img_show;
    // cv::cvtColor(current_frame_->left_img_, img_show, cv::COLOR_GRAY2BGR);
    // for (size_t i = 0; i < kps.size(); i++) {
    //     cv::circle(img_show, kps[i], 2, cv::Scalar(0,255,0), -1);
    // }
    // cv::imshow("tracked ", img_show);
    // cv::waitKey(0);
}

// use LK flow to estimate points in the right image
int Frontend::FindFeaturesInRight() 
{
    std::vector<cv::Point2f> kps_left, kps_right;
    if (current_frame_->features_left_.size()>0)
    {
        for (auto &kp : current_frame_->features_left_) {
            kps_left.push_back(kp->position_.pt);
            kps_right.push_back(kp->position_.pt);
            // auto mp = kp->map_point_.lock();
            // if (mp) {
            //     // use projected points as initial guess
            //     auto px = camera_right_->world2pixel(mp->pos_, current_frame_->Pose());
            //     kps_right.push_back(cv::Point2f(px[0], px[1]));
            // } else {
            //     // use same pixel in left iamge
            //     kps_right.push_back(kp->position_.pt);
            // }
        }
    }
    else{
        return 0;
    }

    std::vector<uchar> status;
    Mat error;
    cv::calcOpticalFlowPyrLK(
        current_frame_->left_img_, current_frame_->right_img_, kps_left,
        kps_right, status, error, cv::Size(15, 15), 5,
        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
        cv::OPTFLOW_USE_INITIAL_FLOW);

    // 是否可以用更简单的方式，直接默认极线是水平的
    for (size_t i = 0; i < status.size(); i++) {
        if (status[i]) {
            if (fabs(kps_left[i].y - kps_right[i].y)>2.0f) {
                status[i] = 0;
            }
            if( kps_left[i].x < kps_right[i].x ) {
                status[i] = 0;
            }
        }
    }
    // todo : 学VINS ，双向光流验证？ 不过要考虑时间效率问题

    reduceVector(current_frame_->features_left_, status); //删除左目没匹配上的特征，但有没有可能这特征关联了上一帧的某一个特征？完全有可能

    int num_good_pts = 0;
    for (size_t i = 0; i < status.size(); ++i) {
        if (status[i]) {
            cv::KeyPoint kp(kps_right[i], 7);
            Feature::Ptr feat(new Feature(current_frame_, kp));
            feat->is_on_left_image_ = false;
            current_frame_->features_right_.push_back(feat);
            num_good_pts++;
        }
        // else {
        //     current_frame_->features_right_.push_back(nullptr);
        // }
    }

    #if DEBUG
    // show stereo match result
    cv::Mat stereo_match_show = current_frame_->right_img_.clone();
    cv::cvtColor(stereo_match_show, stereo_match_show, cv::COLOR_GRAY2BGR);
    for(size_t i = 0; i < current_frame_->features_right_.size(); ++i) {
        if (current_frame_->features_right_[i] != nullptr)
        {
            cv::circle(stereo_match_show,
                current_frame_->features_right_[i]->position_.pt,
                3, cv::Scalar(0,0,255), -1);
            cv::line(stereo_match_show, 
            current_frame_->features_right_[i]->position_.pt,
            current_frame_->features_left_[i]->position_.pt,
            cv::Scalar(0,255,0),2, -1);
        }
    }
    cv::imshow("stereo_match_show", stereo_match_show);
    #endif
    LOG(INFO) << "Find " << num_good_pts << " in the right image.";
    return num_good_pts;
}

// cv::Mat Frontend::generateDisparityMap(const cv::Mat& left, const cv::Mat& right)
// {
//     const cv::Size imsize = left.size();
//     // out_img_size = imsize;
//     const int32_t dims[3] = {imsize.width, imsize.height, imsize.width}; // bytes per line = width
//     cv::Mat leftdpf = Mat::zeros(imsize, CV_32F);
//     cv::Mat rightdpf = Mat::zeros(imsize, CV_32F);
//     // process
//     Elas::parameters param(Elas::ROBOTICS);
//     param.postprocess_only_left = true;
//     // param.disp_min = 5;
//     // param.disp_max = 64;
//     Elas elas(param);
//     TicToc t_1;
//     elas.process(left.data, right.data, leftdpf.ptr<float>(0), rightdpf.ptr<float>(0), dims);
//     printf("elas cost %f ms.\n", t_1.toc());
//     cv::Mat dmap = cv::Mat(imsize, CV_8U, cv::Scalar(0));
//     leftdpf.convertTo(dmap, CV_8U, 1.);
//     cv::imshow("dmap", dmap);
//     // cv::waitKey(0);
//     return leftdpf;
// }

// bool Frontend::generateStereoPointCloud(const cv::Mat& left, const cv::Mat& dis)
// {
//     std::vector<Eigen::Vector4d> pointcloud;
//     // 内参
//     Mat33 K = camera_left_->K();
//     for (int v = 0; v < left.rows; v++) {
//         for (int u = 0; u < left.cols; u++) {
//             if (dis.at<float>(v, u) <= 8.0 || dis.at<float>(v, u) >= 96.0) continue;
//             // 前三维为xyz,第四维为颜色
//             Eigen::Vector4d point(0, 0, 0, left.at<uchar>(v, u) / 255.0); 
//             // 根据双目模型计算 point 的位置
//             double x = (u - K(0,2)) / K(0,0);
//             double y = (v - K(1,2)) / K(1,1);
//             double depth = K(0,0) * camera_left_->baseline_ / (dis.at<float>(v, u));
//             point[0] = x * depth;
//             point[1] = y * depth;
//             point[2] = depth;
//             //
//             pointcloud.push_back(point);
//         }
//     }
//     current_frame_->stereo_pcl = pointcloud;
//     return true;
// }

bool Frontend::BuildInitMap() {
    // std::vector<SE3> poses{camera_left_->pose(), camera_right_->pose()};
    // if (!imu_integ.is_Imu_Init)
    // {
    if (USE_IMU)
    {
        if (!imu_integ.is_Imu_Init)
        {
            for(auto imu_tmp : current_frame_->mvImuDatas){
                imu_integ.InitIMU(imu_tmp);
            }
            std::cout << "wait imu init." << std::endl;
            return false;
        }
        
        // imu_integ.InitIMU(current_frame_->mvImuDatas.back()); //this will be ok?
        Vec3 Init_t = imu_integ.GetP();
        Vec3 Init_V = imu_integ.GetV();
        SO3 Init_imu_R = imu_integ.GetR();
        SE3 Init_IMU_pose(Init_imu_R, Init_t);
        SE3 Init_Camera_pose = T_ic_.inverse() * Init_IMU_pose.inverse();  // Tc0w = Tci * Ti0iw
        current_frame_->SetPose(Init_Camera_pose);
        std::cout << "Twc0 translation is : " << current_frame_->Pose().inverse().translation().transpose() << std::endl;
        // current_frame_->Velocity = Init_V;

        last_imu_p = Init_t;
        last_imu_v = Init_V;
        last_imu_R = Init_imu_R;
    }

    int cnt_init_landmarks = 0;
    SE3 current_pose_Twc = current_frame_->Pose().inverse();
    for (size_t i = 0; i < current_frame_->features_left_.size(); ++i) {
        if (current_frame_->features_right_[i] == nullptr) continue;

        // create map point from triangulation
        // std::vector<Vec3> points{
        //     camera_left_->pixel2camera(
        //         Vec2(current_frame_->features_left_[i]->position_.pt.x,
        //              current_frame_->features_left_[i]->position_.pt.y)),
        //     camera_right_->pixel2camera(
        //         Vec2(current_frame_->features_right_[i]->position_.pt.x,
        //              current_frame_->features_right_[i]->position_.pt.y))};

        float disparity = current_frame_->features_left_[i]->position_.pt.x -
                        current_frame_->features_right_[i]->position_.pt.x;
        // there shoule be consider cos angle
        if (disparity < 2) {
            continue;
        }
        
        double depth = camera_left_->fx_ * camera_left_->baseline_ / disparity;
        // Vec3 pworld = Vec3::Zero();
        Vec3 pworld = camera_left_->pixel2camera(
                Vec2(current_frame_->features_left_[i]->position_.pt.x,
                     current_frame_->features_left_[i]->position_.pt.y),
                     depth);

        // if (triangulation(poses, points, pworld) && pworld[2] > 0) {
        if (pworld[2] > 0.1) {
            auto new_map_point = MapPoint::CreateNewMappoint();
            pworld = current_pose_Twc * pworld;
            new_map_point->SetPos(pworld);
            new_map_point->AddObservation(current_frame_->features_left_[i]);
            // new_map_point->AddObservation(current_frame_->features_right_[i]);
            current_frame_->features_left_[i]->map_point_ = new_map_point;
            // current_frame_->features_right_[i]->map_point_ = new_map_point;
            cnt_init_landmarks++;
            map_->InsertMapPoint(new_map_point);
        }
    }
    LOG(INFO) << "Initial map created with " << cnt_init_landmarks << " map points";
    // 
    if (cnt_init_landmarks > 80) {
        current_frame_->SetKeyFrame();
        map_->InsertKeyFrame(current_frame_);
        // backend_->UpdateMap();
        // LOG(INFO) << "Initial map created with " << cnt_init_landmarks << " map points";
        LOG(INFO) << "Initial map success!";
    }
    else {
        map_->RetMap();
        LOG(INFO) << "Initial map failed!";
        return false;
    }

    return true;
}

//功能：找任意两帧之间的匹配点（或者说共视点），咳咳，注意特征点多的放img1
//参数：（上一帧，当前帧，上一帧特征点位置，当前帧特征点位置，上一帧特征点下标, 是否是正常匹配模式）如果为false,则是找新地图点
//返回：匹配点个数
int Frontend::FindMatch(const Frame::Ptr &image_last, const Frame::Ptr &image_cur,
    std::vector<cv::Point2f> &imgLast_feat_pt, std::vector<cv::Point2f> &imgCur_feat_pt, 
    std::vector<int> &imgLast_matched_index, std::vector<int> &imgCur_matched_index,
    bool is_find_mappoint)
{
    int match_cnt = 0;
    for (int i = 0; i < image_cur->features_left_.size(); i++){
        if ( image_cur->features_left_[i]->map_point_.lock() && is_find_mappoint) { 
            continue; // 当前的特征点已经关联地图点
        }
        else
        {
            for (int j = 0; j < image_last->features_left_.size(); j++) {
                if (image_cur->features_left_[i]->id_ == image_last->features_left_[j]->id_) {
                    imgLast_feat_pt.emplace_back(image_last->features_left_[j]->position_.pt);
                    imgCur_feat_pt.emplace_back(image_cur->features_left_[i]->position_.pt);
                    imgLast_matched_index.emplace_back(j);
                    imgCur_matched_index.emplace_back(i);
                    match_cnt++;
                    break;
                }
            }
        }
    }
    return match_cnt;
}

bool Frontend::Reset() {
    LOG(INFO) << "Reset is not implemented. ";
    return true;
}

}  // namespace myslam