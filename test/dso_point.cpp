//
// Created by huws on 23-07-23.
//

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui.hpp>
#include "tic_toc.h"

#include <Eigen/Core>
#include <pangolin/pangolin.h>
#include <unistd.h>

using namespace std;
using namespace Eigen;

double Compute_ZNCC(const cv::Mat &window1,  const cv::Mat &window2);
void showPointCloud(const vector<Vector4d, Eigen::aligned_allocator<Vector4d>> &pointcloud);

int min_grad = 6;
float min_ratio = 0.4;
float max_ratio = 0.6;

int main(int argc, char **argv) 
{
    if (argc != 3) {
        cout << "usage: ../bin/dso_point image0_path image1_path" << endl;
        return -1;
    }
    
    cv::Mat left_img, right_img;
    left_img = cv::imread(string(argv[1]), cv::IMREAD_GRAYSCALE);
    right_img = cv::imread(string(argv[2]), cv::IMREAD_GRAYSCALE);
    std::cout << "image cols is : " << left_img.cols << std::endl;
    std::cout << "image rows is : " << left_img.rows << std::endl;

    std::vector<cv::Point2f> left_fpts;
    std::vector<cv::Point2f> right_fpts;

    TicToc t_1;
    // make blur the first image
    cv::GaussianBlur(left_img, left_img, {3, 3}, 0);

    cv::Mat image = left_img;

    // MakeGradImage
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat grad_img;
    // const double scale = 1.0 / 4.0 / 255.0;
    cv::Sobel(image, gx, CV_32FC1, 1, 0, 3);
    cv::Sobel(image, gy, CV_32FC1, 0, 1, 3);
    cv::magnitude(gx, gy, grad_img);

    // 
    int gridWidth = 16;
    int gridHeight = 16;

    int numCols = image.cols / gridWidth;
    int numRows = image.rows / gridHeight;
    int grid_size_area = numCols*numRows;
    std::cout << "numCols is : " << numCols << std::endl;
    std::cout << "numRows is : " << numRows << std::endl;

    cv::Mat img_show;
    cv::cvtColor(left_img, img_show, cv::COLOR_GRAY2BGR);
    int cnt = 0;
    std::vector<cv::Point2f> vGrad_Pixels;
    vGrad_Pixels.clear();
    for (int row = 1; row < numRows-1; row++)
    {
        for (int col = 1; col < numCols-1; col++)
        {
            cv::Rect roi(col * gridWidth, row * gridHeight, gridWidth, gridHeight);

            // 绘制矩形框
            // cv::rectangle(img_show, roi, cv::Scalar(0, 255, 0), 1);  // 使用绿色绘制矩形框，线宽为1

            // 处理每个小图像
            // 找到梯度子图像中的最大梯度像素点
            // 提取小图像对应的梯度子图像
            cv::Point2f maxLoc;
            float max_grad = 0;
            for (int wr = 0; wr < roi.height; ++wr) {
                for (int wc = 0; wc < roi.width; ++wc) {
                    const cv::Point2i px{wc + roi.x, wr + roi.y};
                    float grad_v = grad_img.at<float>(px);
                    if (grad_v < max_grad) continue;
                    // otherwise save max grad
                    maxLoc = px;
                    max_grad = grad_v;
                    // if grad is big enough in either direction then we can stop early
                    if(grad_v > 128)
                        break;
                }
            }
            // 在大图像上绘制梯度最大的像素点位置
            const int min_grad2 = min_grad*min_grad;
            if(max_grad > min_grad2) {
                // cv::Point pixelLoc(col * gridWidth + maxLoc.x, row * gridHeight + maxLoc.y);
                cv::circle(img_show, maxLoc, 2, cv::Scalar(255, 0, 0), -1);  // 使用蓝色绘制圆点
                vGrad_Pixels.push_back(maxLoc);
                cnt++;
            }
        }
    }

    printf("pixel select %d points.\n", cnt);
    const double ratio1 = static_cast<double>(cnt) / grid_size_area;
    printf("pixel ratio1 is %f .\n", ratio1);
    printf("pixel select cose %f ms.\n", t_1.toc());

    cv::imshow("img_show", img_show);
    // cv::imshow("smallImage", smallImage);
    cv::waitKey(0);

    TicToc t_2;
    std::vector<cv::Point2f> kps_left;
    std::vector<cv::Point2f> kps_right;
    for (auto &kp : vGrad_Pixels) {
        kps_left.push_back(kp);
        kps_right.push_back(kp);
    }
    std::vector<uchar> status;
    cv::Mat error;
    cv::calcOpticalFlowPyrLK(
        left_img, right_img, kps_left,
        kps_right, status, error, cv::Size(21, 21), 3,
        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
        cv::OPTFLOW_USE_INITIAL_FLOW);
    //
    for (size_t i = 0; i < status.size(); i++) {
        if (status[i]) {
            if (abs(kps_left[i].y - kps_right[i].y)>2) {
                status[i] = 0;
            }
            if( kps_left[i].x < kps_right[i].x ) {
                status[i] = 0;
            }
        }
    }
    int num_good_pts = 0;
    //show stereo match result
    cv::Mat stereo_match_show;
    cv::cvtColor(left_img, stereo_match_show, cv::COLOR_GRAY2BGR);
    for(size_t i = 0; i < kps_left.size(); ++i) {
        if (status[i])
        {
            cv::circle(stereo_match_show, kps_left[i], 2, cv::Scalar(0,0,255), -1);
            cv::line(stereo_match_show, kps_left[i], kps_right[i], cv::Scalar(0,255,0), 1);
            num_good_pts++;
        }
    }
    printf("num_good_pts is : %d.\n", num_good_pts);
    printf("sterero match cost %f ms .\n", t_2.toc());
    cv::imshow("stereo_match_show", stereo_match_show);
    cv::imshow("right_img",right_img);

    cv::waitKey(0);

    // SHOW POINT CLOUD
    // 内参
    double fx = 718.856, fy = 718.856, cx = 607.1928, cy = 185.2157;
    // 基线
    double b = 0.53717;
    vector<Vector4d, Eigen::aligned_allocator<Vector4d>> pointcloud;
    for(size_t i = 0; i < kps_left.size(); ++i) {
        if (status[i])
        {
            double disparity = kps_left[i].x - kps_right[i].x;
            if(disparity<8) continue;

            Vector4d point(0, 0, 0, left_img.at<uchar>(kps_left[i]) / 255.0);

            double x = (kps_left[i].x - cx) / fx;
            double y = (kps_left[i].y - cy) / fy;
            double depth = fx * b / disparity;
            point[0] = x * depth;
            point[1] = y * depth;
            point[2] = depth;
            pointcloud.push_back(point);
        }
    }
    showPointCloud(pointcloud);

    cv::waitKey(0);
    return 0;
}

double Compute_ZNCC(const cv::Mat &window1, const cv::Mat &window2)
{
    // 计算窗口内像素的均值
    cv::Scalar mean1 = cv::mean(window1);
    cv::Scalar mean2 = cv::mean(window2);
    double meanVal1 = mean1[0];
    double meanVal2 = mean2[0];
    // 计算归一化零均值互相关（ZNCC）
    double numerator = 0.0;
    double denominator1 = 0.0;
    double denominator2 = 0.0;
    for (int i = 0; i < window1.rows; i++)
    {
        for (int j = 0; j < window1.cols; j++)
        {
            double pixel1 = window1.at<uchar>(i, j);
            double pixel2 = window2.at<uchar>(i, j);

            numerator += (pixel1 - meanVal1) * (pixel2 - meanVal2);
            denominator1 += std::pow(pixel1 - meanVal1, 2);
            denominator2 += std::pow(pixel2 - meanVal2, 2);
        }
    }
    double zncc = numerator / (std::sqrt(denominator1) * std::sqrt(denominator2));
    return zncc;
}

void showPointCloud(const vector<Vector4d, Eigen::aligned_allocator<Vector4d>> &pointcloud) 
{
    if (pointcloud.empty()) {
        cerr << "Point cloud is empty!" << endl;
        return;
    }

    pangolin::CreateWindowAndBind("Point Cloud Viewer", 1024, 768);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(1024, 768, 500, 500, 512, 389, 0.1, 1000),
        pangolin::ModelViewLookAt(0, -0.1, -1.8, 0, 0, 0, 0.0, -1.0, 0.0)
    );

    pangolin::View &d_cam = pangolin::CreateDisplay()
        .SetBounds(0.0, 1.0, pangolin::Attach::Pix(175), 1.0, -1024.0f / 768.0f)
        .SetHandler(new pangolin::Handler3D(s_cam));

    int startColor[3] = {0,0,255};
    int endColor[3] = {255,0,0};

    while (pangolin::ShouldQuit() == false) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        d_cam.Activate(s_cam);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);

        glPointSize(2);
        int max_dis = 40;
        glBegin(GL_POINTS);
        for (auto &p: pointcloud) {
            // int z = p[2];
            // int r = startColor[2] * (max_dis - z) / max_dis + endColor[2] * z / max_dis;
            // int g = startColor[1] * (max_dis - z) / max_dis + endColor[1] * z / max_dis;
            // int b = startColor[0] * (max_dis - z) / max_dis + endColor[0] * z / max_dis;
            // float r_f = (float)r/255.0;
            // float g_f = (float)g/255.0;
            // float b_f = (float)b/255.0;
            // glColor3f(r_f, g_f, b_f);
            glColor3f(p[3], p[3], p[3]);
            glVertex3d(p[0], p[1], p[2]);
        }
        glEnd();
        pangolin::FinishFrame();
        usleep(5000);   // sleep 5 ms
    }
    return;
}

    // // try to match stereo , ZNCC
    // std::vector<uchar> status;
    // status.clear();
    // std::vector<cv::Point2f> vBest_Right_Matchs;
    // vBest_Right_Matchs.clear();
    // int patchHeight = 5;
    // int patchWidth = 7;
    // for (auto tmp_pixel : vGrad_Pixels)
    // {
    //     // if(tmp_pixel.x-3<0 || tmp_pixel.x+3 > image.cols-1) continue;
    //     // if(tmp_pixel.y-2<0 || tmp_pixel.x+2 > image.rows-1) continue;

    //     cv::Rect left_win(tmp_pixel.x-3, tmp_pixel.y-2<0, patchWidth, patchHeight);

    //     double maxNCC = 0.0;
    //     cv::Point maxLoc;
    //     int min_dis = 2;
    //     int mix_dis = 128;
    //     // 在极线上进行搜索
    //     for (int u = tmp_pixel.x-min_dis; u > tmp_pixel.x-mix_dis; u--)
    //     {
    //         if( u-3 < 0) break;
    //         int v = tmp_pixel.y;
    //         cv::Rect right_win(u-3, v-2, patchWidth, patchHeight);

    //         // cv::Mat img_show_right;
    //         // cv::cvtColor(right_img, img_show_right, cv::COLOR_GRAY2BGR);
    //         // cv::circle(img_show_right, cv::Point(u,v), 2, cv::Scalar(0, 0, 255), -1);
    //         // cv::rectangle(img_show_right, right_win, cv::Scalar(0, 255, 0), 1);  // 使用绿色绘制矩形框，线宽为1
    //         // cv::imshow("img_show_right", img_show_right);
    //         // cv::waitKey(10);

    //         // 提取左右窗口
    //         cv::Mat leftWindow = left_img(left_win);
    //         cv::Mat rightWindow = right_img(right_win);

    //         double zncc_value = Compute_ZNCC(leftWindow, rightWindow);
    //         if(zncc_value > maxNCC) {
    //             maxNCC = zncc_value;
    //             maxLoc = cv::Point(u,v);
    //         }
    //     }
    //     std::cout << "maxNCC is : " << maxNCC << std::endl;
    //     vBest_Right_Matchs.push_back(maxLoc);
    //     // check 
    //     if (maxNCC >= 0.5) {
    //         status.push_back(1);
    //     }
    //     else{
    //         status.push_back(0);
    //     }
    // }
    
    // int num_good_pts = 0;
    // cv::Mat stereo_match_show;
    // cv::cvtColor(left_img, stereo_match_show, cv::COLOR_GRAY2BGR);
    // for(size_t i = 0; i < vGrad_Pixels.size(); ++i) {
    //     if (status[i])
    //     {
    //         cv::circle(stereo_match_show, vGrad_Pixels[i], 2, cv::Scalar(0,0,255), -1);
    //         cv::line(stereo_match_show, vGrad_Pixels[i], vBest_Right_Matchs[i], cv::Scalar(0,255,0), 1);
    //         num_good_pts++;
    //     }
    // }
    // printf("num_good_pts is : %d.\n", num_good_pts);
    // cv::imshow("stereo_match_show", stereo_match_show);
    // cv::imshow("right_img",right_img);
