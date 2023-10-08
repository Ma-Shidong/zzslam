//
// Created by huws on 23-08-24.
//

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>

#include <eigen3/Eigen/Dense>
#include "tic_toc.h"

using namespace std;

// const cv::Mat K = ( cv::Mat_<double> ( 3,3 ) << 
//     286.636688232422, 0.0, 417.037506103516,
//     0.0, 287.085205078125, 394.165802001953,
//     0.0, 0.0, 1.0 );
// const cv::Mat D = ( cv::Mat_<double> ( 4,1 ) << -0.0100656999275088, 0.0458546504378319, -0.0424848385155201, 0.00752639910206199);

// const cv::Mat K = ( cv::Mat_<double> ( 3,3 ) << 
//     287.282409667969, 0.0, 422.424896240234,
//     0.0, 287.519989013672, 393.297210693359,
//     0.0, 0.0, 1.0 );
// const cv::Mat D = ( cv::Mat_<double> ( 4,1 ) << -0.012823180295527, 0.0542213916778564, -0.0505035482347012, 0.0101318396627903);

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
    cv::TermCriteria term_crit = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 10, 0.01);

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


int main(int argc, char **argv) 
{
    if (argc != 2) {
        cout << "usage: ../bin/grad_fast image_path" << endl;
        return -1;
    }
    
    cv::Mat orin_img, out_img;
    orin_img = cv::imread(string(argv[1]), cv::IMREAD_GRAYSCALE);

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
    clahe->apply(orin_img, out_img);  

    cv::Mat mask;
    mask.create(orin_img.rows, orin_img.cols, CV_8UC1);
    mask.setTo(255);
    Eigen::Vector2d th(40, 20);
    std::vector<cv::Point2f> img_kps;
    GridFastDetector(out_img, img_kps, mask, th, 30);

    // 1，在初始化的时候，先分好格子，grid_init();  这个只需要运行一次
    // 2, 写好对每个格子的处理函数
    // 3，parrale_for
    // 4, 后处理

    cv::imshow("orin_img", orin_img);
    cv::imshow("out_img", out_img);
    // cv::imwrite("../data/roi_img.png", roi_img);
    cv::waitKey(0);
    return 0;
}