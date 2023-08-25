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
#include <eigen3/Eigen/Dense>
#include "tic_toc.h"

using namespace std;

// const cv::Mat K = ( cv::Mat_<double> ( 3,3 ) << 
//     286.636688232422, 0.0, 417.037506103516,
//     0.0, 287.085205078125, 394.165802001953,
//     0.0, 0.0, 1.0 );
// const cv::Mat D = ( cv::Mat_<double> ( 4,1 ) << -0.0100656999275088, 0.0458546504378319, -0.0424848385155201, 0.00752639910206199);

const cv::Mat K = ( cv::Mat_<double> ( 3,3 ) << 
    287.282409667969, 0.0, 422.424896240234,
    0.0, 287.519989013672, 393.297210693359,
    0.0, 0.0, 1.0 );
const cv::Mat D = ( cv::Mat_<double> ( 4,1 ) << -0.012823180295527, 0.0542213916778564, -0.0505035482347012, 0.0101318396627903);

int main(int argc, char **argv) 
{
    if (argc != 2) {
        cout << "usage: ../bin/image_undistort image_path" << endl;
        return -1;
    }
    
    cv::Mat orin_img, out_img;
    orin_img = cv::imread(string(argv[1]), cv::IMREAD_GRAYSCALE);

    int ImgWidth = orin_img.cols;
    int ImgHeight = orin_img.rows;
    cv::Mat map1, map2;
    cv::Size imageSize(ImgWidth, ImgHeight);
    const double alpha = 1;
    cv::Mat R = cv::Mat::eye(3, 3, CV_32F);
    // cv::Mat NewCameraMatrix = getOptimalNewCameraMatrix(K, D, imageSize, alpha, imageSize);
    // initUndistortRectifyMap(K, D, cv::Mat(), NewCameraMatrix, imageSize, CV_16SC2, map1, map2); //for pinhole
    // cv::fisheye::initUndistortRectifyMap(K, D, R, K, imageSize, CV_32FC1, map1, map2); //for fisheye
    // remap(orin_img, out_img, map1, map2, cv::INTER_LINEAR);

    // int cx = orin_img.cols/2 -1;
    // int cy = orin_img.rows/2 -1;
    // int half_rect_size = 255;

    // cv::cvtColor(orin_img, out_img, cv::COLOR_GRAY2BGR);
    // cv::rectangle(out_img, cv::Point(cx-half_rect_size, cy-half_rect_size), cv::Point(cx+half_rect_size, cy+half_rect_size), cv::Scalar(0,255,0), 2);
    // cv::circle(out_img, cv::Point(cx,cy), 300, cv::Scalar(0,255,255), 2);

    // cv::Rect roi_win(cx-half_rect_size, cy-half_rect_size, 2*half_rect_size, 2*half_rect_size);
    // cv::Mat roi_img = orin_img(roi_win);

    
    cv::imshow("orin_img", orin_img);
    cv::imshow("out_img", out_img);
    // cv::imwrite("../data/outimg1.png", out_img);
    cv::waitKey(0);
    return 0;
}

