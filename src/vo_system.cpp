//
// Created by huws on 23-03-19.
//
#include "vo_system.h"
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <chrono>

namespace myslam {

static cv::Mat NewCameraMatrix;
static cv::Mat map1, map2;
static const double alpha = 0;

VisualOdometry::VisualOdometry(std::string &config_path)
    : config_file_path_(config_path) {}

bool VisualOdometry::Init() 
{
    // create components and links
    frontend_ = Frontend::Ptr(new Frontend);
    // backend_ = Backend::Ptr(new Backend);
    map_ = Map::Ptr(new Map);
    // viewer_ = Viewer::Ptr(new Viewer);
    //loop

    // read from config file
    bool success = ParameterSet();
    if(!success) {
        return false;
    }

    frontend_->SetBackend(backend_);
    frontend_->SetMap(map_);
    // frontend_->SetViewer(viewer_);
    frontend_->SetCameras(cameras_[0]);

    // backend_->SetMap(map_);
    // backend_->SetCameras(cameras_[0]);

    // viewer_->SetMap(map_);

    return true;
}

SE3 VisualOdometry::TrackStereo(Multi_Sensor_Data data_input_)
{
    TicToc t1;
    // check data 
    if (data_input_.left_img.empty() ||
        data_input_.right_img.empty()) {
        LOG(ERROR) << "left or right image is empty!!!";
        SE3 empty_pose;
        return empty_pose;
    }

    cv::Mat left_image_undistored, right_image_undistored;
    //去畸变
    if (0) {
        remap(data_input_.left_img, left_image_undistored, map1, map2, cv::INTER_LINEAR);  
        remap(data_input_.right_img, right_image_undistored, map1, map2, cv::INTER_LINEAR); 
    }
    else{
        left_image_undistored = data_input_.left_img.clone();
        right_image_undistored = data_input_.right_img.clone();
    }

    //图像锐化
    if(1) {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
	    clahe->apply(left_image_undistored, left_image_undistored);  
        clahe->apply(right_image_undistored, right_image_undistored);  
    }

    // 创建帧
    auto new_frame = Frame::CreateFrame();
    new_frame->time_stamp_ = data_input_.time_stamp_;
    new_frame->left_img_   = left_image_undistored;
    new_frame->right_img_  = right_image_undistored;
    new_frame->mvImuDatas  = data_input_.ImuDatas;
    new_frame->mWheelOdom  = data_input_.Wheel_Odom_data;
    new_frame->wheel_velocity  = data_input_.wheel_velocity;
    new_frame->GPS_msg     = data_input_.GPS_Pose;

    // track
    SE3 tcw_ = frontend_->AddFrame(new_frame);

    // double cost_time = t1.toc();
    // static int cnt = 0;
    // static double acc_time = 0;
    // double average_time = 0;
    // static double max_time = -9999;
    // cnt++;
    // acc_time += cost_time;
    // average_time = acc_time/cnt;
    // if (cost_time>max_time)
    // {
    //     max_time=cost_time;
    // }
    // LOG(INFO) << "vo cost : " << cost_time << "ms";
    // LOG(INFO) << "vo max_time : " << max_time << "ms";
    // LOG(INFO) << "vo average_time : " << average_time << "ms";
    // cv::waitKey(0);
    return tcw_;
} 

bool VisualOdometry::ParameterSet()
{
    cv::FileStorage fsSettings(config_file_path_, cv::FileStorage::READ);
    if(!fsSettings.isOpened())
    {
        std::cerr << "ERROR: Wrong path to settings" << std::endl;
    }
    
    Mat33 K;
    K.setIdentity();
    fsSettings["Camera.fx"] >> K(0, 0);
    fsSettings["Camera.fy"] >> K(1, 1);
    fsSettings["Camera.cx"] >> K(0, 2);
    fsSettings["Camera.cy"] >> K(1, 2);

    double k1,k2,p1,p2,k3;
    fsSettings["Camera.k1"] >> k1;
    fsSettings["Camera.k2"] >> k2;
    fsSettings["Camera.p1"] >> p1;
    fsSettings["Camera.p2"] >> p2;
    fsSettings["Camera.k3"] >> k3;

    double base_line;
    fsSettings["Camera.baseline"] >> base_line;

    int img_row, img_col;
    fsSettings["Camera.width"] >> img_col;
    fsSettings["Camera.height"] >> img_row;

    Camera::Ptr new_camera(new Camera(K(0, 0), K(1, 1), K(0, 2), K(1, 2), base_line));
    new_camera->set_D(k1, k2, p1, p2, k3);
    cameras_.push_back(new_camera);

    cv::Mat cv_K, cv_D;
    cv::eigen2cv(cameras_[0]->K() , cv_K);
    cv::eigen2cv(cameras_[0]->D() , cv_D);

    cv::Size imageSize(img_col, img_row);
    NewCameraMatrix = getOptimalNewCameraMatrix(cv_K, cv_D, imageSize, alpha, imageSize, 0);
    initUndistortRectifyMap(cv_K, cv_D, cv::Mat(), NewCameraMatrix, imageSize, CV_16SC2, map1, map2);

    std::cout<< "Camera K is: " << cv_K << std::endl;
    std::cout<< "Camera D is: " << cv_D << std::endl;
    std::cout<< "Camera baseline is: " << base_line << std::endl;

    int USE_ODOM_tmp = fsSettings["wheelodom"];
    printf("USE_WHEEL_ODOM: %d\n", USE_ODOM_tmp);
    frontend_->SetUseOdom(USE_ODOM_tmp);

    int use_imu = fsSettings["imu"];
    printf("USE_IMU: %d\n", use_imu);
    if (use_imu)
    {
        cv::Mat cv_T;
        fsSettings["imu_T_cam0"] >> cv_T;
        Eigen::Matrix4d T;
        cv::cv2eigen(cv_T, T);
        Eigen::Matrix3d RIC;
        Eigen::Vector3d TIC;
        RIC = (T.block<3, 3>(0, 0));
        TIC = (T.block<3, 1>(0, 3));
        std::cout<< "imu to camera RIC is: " << RIC << std::endl;
        std::cout<< "imu to camera TIC is: " << TIC.transpose() << std::endl;

        frontend_->SetUseIMU(use_imu);
        frontend_->SetTic(RIC, TIC);
    }

    fsSettings.release();
    printf("Parameter Set success. \n");
    return true;
}

// void VisualOdometry::SaveKeyFrameTrajectory(const std::string &path)
// {
//     char *filename = const_cast<char *>(path.c_str());
//     std::cout << path << std::endl;
//     FILE *fd;
//     /*! check if exist */
//     if(access(filename,F_OK) == 0)
//     {
//         remove(filename);
//     }
//     /*! creat and opne */
//     fd = fopen(filename,"a+");
//     if(fd == NULL)
//     {
//         std::cout << "open file error" << std::endl;
//         return;
//     }
//     std::unordered_map<unsigned long, Frame::Ptr> vKeyFramePoses;
//     vKeyFramePoses = map_->GetAllKeyFrames();
//     std::ofstream f;
//     f.open(path.c_str(), std::ios_base::app);
//     std::cout << " vecVIO_Poses.size() is : " << vecVIO_Poses.size() << std::endl;
//     for(auto it : vecVIO_Poses)
//     {
//         // Frame::Ptr pKF_pose_ = it->second;
//         double time_stamp = it.time;
//         // SE3 Twc = it.second; //Twc
//         Eigen::Vector3d twc = it.vio_twc;
//         Eigen::Quaterniond q = it.vio_qwc;
//         // Eigen::Matrix3d Rwc = Twc.rotationMatrix();
//         // Eigen::Vector3d RPY = Converter::RotationToEuler(Rwc)*ARC_TO_DEG;
//         f << std::fixed <<std::setprecision(6) << time_stamp << " " <<twc(0) << " " << twc(1) << " " << twc(2) << " " 
//                         << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
//     }
//     f.close();
//     std::cout << "SaveKeyFrameTrajectory Done!" << std::endl;
// } 


}  // namespace myslam
