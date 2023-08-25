//
// Created by huws on 23-03-23.
//

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include "frontend.h"

using namespace std;

const cv::Mat K = ( cv::Mat_<double> ( 3,3 ) << 
    286.636688232422, 0.0, 417.037506103516,
    0.0, 287.085205078125, 394.165802001953,
    0.0, 0.0, 1.0 );
const cv::Mat D = ( cv::Mat_<double> ( 4,1 ) << -0.0100656999275088, 0.0458546504378319, -0.0424848385155201, 0.00752639910206199);

void GridFastDetector(
    const cv::Mat& image_input, 
    std::vector<cv::Point2f>& kps, 
    const cv::Mat& mask,
    Eigen::Vector2d& GaryThreshold, 
    int blockSize);

int FindFeaturesInRight(
    const cv::Mat& left_image_input, 
    const cv::Mat& right_image_input, 
    std::vector<cv::Point2f>& kps_left,
    std::vector<cv::Point2f>& kps_right
    );

int SSD(const cv::Mat& left_image_input, 
    const cv::Mat& right_image_input, 
    std::vector<cv::Point2f>& kps_left,
    std::vector<cv::Point2f>& kps_right); 

int main(int argc, char **argv) 
{
    if (argc != 3) {
        cout << "usage: ../bin/test_triangulation image0_path image1_path" << endl;
        return -1;
    }
    
    cv::Mat left_img, right_img;
    left_img = cv::imread(string(argv[1]), cv::IMREAD_GRAYSCALE);
    right_img = cv::imread(string(argv[2]), cv::IMREAD_GRAYSCALE);

    std::vector<cv::Point2f> vLeft_kpts;
    std::vector<cv::Point2f> vRight_kpts;
    
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
    clahe->apply(left_img, left_img);  
    clahe->apply(right_img, right_img);  

    // int cx = left_img.cols/2 -1;
    // int cy = left_img.rows/2 -1;
    // int half_rect_size = 255;
    cv::Mat mask;
    mask.create(left_img.rows, left_img.cols, CV_8UC1);
    mask.setTo(255);
    // cv::rectangle(mask, cv::Point(cx-half_rect_size, cy-half_rect_size), cv::Point(cx+half_rect_size, cy+half_rect_size), 255, -1);
    // cv::rectangle(mask, cv::Point2f(10,10), cv::Point2f(left_img.cols-10, left_img.rows-10), 255, -1);
    cv::imshow("mask",mask);
    Eigen::Vector2d th(38, 19);
    GridFastDetector(left_img, vLeft_kpts, mask, th, 30);

    // SSD(left_img, right_img, left_fpts, right_fpts);
    // right_fpts.clear();
    FindFeaturesInRight(left_img, right_img, vLeft_kpts, vRight_kpts);

    cv::Mat R = cv::Mat::eye(3, 3, CV_32F);
    cv::fisheye::undistortPoints(vLeft_kpts,vLeft_kpts,K,D,R,K);

    cv::Mat img_show2;
    cv::cvtColor(left_img, img_show2, cv::COLOR_GRAY2BGR);
    for (size_t i = 0; i < vLeft_kpts.size(); i++) {
        cv::circle(img_show2, vLeft_kpts[i], 2, cv::Scalar(255,0,0), -1);
    }
    cv::imshow("undistort left kps", img_show2);

    cv::waitKey(0);
    return 0;
}


int FindFeaturesInRight(
    const cv::Mat& left_image_input, 
    const cv::Mat& right_image_input, 
    std::vector<cv::Point2f>& kps_left,
    std::vector<cv::Point2f>& kps_right
    ) {
    // 光流匹配
    for (auto &kp : kps_left) {
        // kps_left.push_back(kp);
        kps_right.push_back(kp);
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

    std::vector<uchar> status;
    Mat error;
    cv::calcOpticalFlowPyrLK(
        left_image_input, right_image_input, kps_left,
        kps_right, status, error, cv::Size(21, 21), 3,
        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
        cv::OPTFLOW_USE_INITIAL_FLOW);

    // 是否可以用更简单的方式，直接默认极线是水平的
    for (size_t i = 0; i < status.size(); i++) {
        if (status[i]) {
            float left_high = kps_left[i].y;
            float right_high = kps_right[i].y;
            if (abs(left_high - right_high)>2) {
                status[i] = 0;
            }
        }
    }
    // todo : 学VINS ，双向光流验证？ 不过要考虑时间效率问题

    // int num_good_pts = 0;
    // for (size_t i = 0; i < status.size(); ++i) {
    //     if (status[i]) {
    //         cv::KeyPoint kp(kps_right[i], 7);
    //         Feature::Ptr feat(new Feature(current_frame_, kp));
    //         feat->is_on_left_image_ = false;
    //         current_frame_->features_right_.push_back(feat);
    //         num_good_pts++;
    //     } else {
    //         current_frame_->features_right_.push_back(nullptr);
    //     }
    // }

    int num_good_pts = 0;
    //show stereo match result
    cv::Mat stereo_match_show;
    cv::cvtColor(left_image_input, stereo_match_show, cv::COLOR_GRAY2BGR);
    for(size_t i = 0; i < kps_left.size(); ++i) {
        if (status[i])
        {
            cv::circle(stereo_match_show, kps_left[i], 3, cv::Scalar(0,0,255), -1);
            cv::line(stereo_match_show, kps_left[i], kps_right[i], cv::Scalar(0,255,0), 2, -1);
            num_good_pts++;
        }
    }
    cv::imshow("stereo_match_show", stereo_match_show);
    cv::imshow("right img",right_image_input);
    LOG(INFO) << "Find " << num_good_pts << " in the right image.";

    return num_good_pts;
}

// SSD 匹配
int SSD(const cv::Mat& left_image_input, 
    const cv::Mat& right_image_input, 
    std::vector<cv::Point2f>& kps_left,
    std::vector<cv::Point2f>& kps_right) 
{
    
    int num_good_pts = 0;
    //show stereo match result
    cv::Mat stereo_match_show;
    cv::cvtColor(left_image_input, stereo_match_show, cv::COLOR_GRAY2BGR);


    int dmax = 64;
    std::vector<bool> status;
    int WINDOW_SIZE = 8;
    // 遍历所有特征点
    for (int i = 0; i < kps_left.size(); ++i)
    {
        Mat patchL = left_image_input(cv::Rect(kps_left[i].x - WINDOW_SIZE, kps_left[i].y - WINDOW_SIZE, 2*WINDOW_SIZE, 2*WINDOW_SIZE));
        // cv::circle(stereo_match_show, kps_left[i], 1, cv::Scalar(0,255,0),-1);
        // cv::rectangle(stereo_match_show, 
        //     cv::Point2f(kps_left[i].x - WINDOW_SIZE, kps_left[i].y - WINDOW_SIZE),
        //     cv::Point2f(kps_left[i].x + WINDOW_SIZE, kps_left[i].y + WINDOW_SIZE),
        //     cv::Scalar(0,0,255), 1);
        // cv::imshow("stereo_match_show", stereo_match_show);
        // cv::imshow("patchL",patchL);

        double best_ssd = 99999;
        cv::Point2f best_px_cur;
        //沿着极线进行SSD搜索
        for (int d = 0 ; d < dmax ; d++)
        {
            int search_x = kps_left[i].x - d;
            if (search_x < 1+WINDOW_SIZE) continue;
            cv::Point2f tmp_pt(search_x, kps_left[i].y);
            Mat patchR = right_image_input(cv::Rect(search_x - WINDOW_SIZE, kps_left[i].y - WINDOW_SIZE, 2*WINDOW_SIZE, 2*WINDOW_SIZE));
            double ssd = (patchL - patchR).dot(patchL - patchR);
            if (ssd < best_ssd)
            {
                best_ssd = ssd;
                best_px_cur = tmp_pt;
            }
        }
        //
        printf("best_ssd is : %f. \n", best_ssd);
        kps_right.emplace_back(best_px_cur);
        if (best_ssd < 999) {
            status.push_back(true);
        }
        else{
            status.push_back(false);
        }

        // cv::waitKey(0);
    }
    
    for(size_t i = 0; i < kps_left.size(); ++i) {
        if (status[i])
        {
            cv::circle(stereo_match_show, kps_left[i], 2, cv::Scalar(0,0,255), -1);
            cv::line(stereo_match_show, kps_left[i], kps_right[i], cv::Scalar(0,255,0), 2, -1);
            num_good_pts++;
        }
    }
    cv::imshow("stereo_ssd_match_show", stereo_match_show);

    return num_good_pts;
}

void GridFastDetector(
    const cv::Mat& image_input, 
    std::vector<cv::Point2f>& kps, 
    const cv::Mat& mask,
    Eigen::Vector2d& GaryThreshold, 
    int blockSize)
{
    TicToc t_1;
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
            cv::rectangle(img_show, patchROI, cv::Scalar(0, 255, 0), 1);  // 使用绿色绘制矩形框，线宽为1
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
    printf("GridFastDetector cost %f ms.\n",t_1.toc());
    // cv::Mat img_show;
    // cv::cvtColor(current_frame_->left_img_, img_show, cv::COLOR_GRAY2BGR);
    for (size_t i = 0; i < kps.size(); i++) {
        cv::circle(img_show, kps[i], 2, cv::Scalar(255,0,0), -1);
    }
    cv::imshow("tracked ", img_show);
    cv::waitKey(0);
}



