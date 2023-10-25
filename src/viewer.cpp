//
// Created by huws on 23-03-20.
//

#include "viewer.h"
#include "feature.h"
#include "frame.h"

#include <pangolin/pangolin.h>
#include <opencv2/opencv.hpp>

namespace myslam {

const float blue[3] = {0, 0, 1};
const float green[3] = {0, 1, 0};
const float red[3] = {1.0, 0, 0};
const float black[3] = {0, 0, 0};

Viewer::Viewer() {
    viewer_thread_ = std::thread(std::bind(&Viewer::ThreadLoop, this));
}

void Viewer::Close() {
    viewer_running_ = false;
    viewer_thread_.join();
}

void Viewer::AddCurrentFrame(Frame::Ptr current_frame) {
    std::unique_lock<std::mutex> lck(viewer_data_mutex_);
    current_frame_ = current_frame;
}

void Viewer::UpdateMap() {
    std::unique_lock<std::mutex> lck(viewer_data_mutex_);
    assert(map_ != nullptr);
    active_keyframes_ = map_->GetActiveKeyFrames();
    active_landmarks_ = map_->GetActiveMapPoints();
    all_keyframes_ = map_->GetAllKeyFrames();
    all_landmarks_ = map_->GetAllMapPoints();
    map_updated_ = true;
}

void Viewer::ThreadLoop() {
    pangolin::CreateWindowAndBind("ZZSLAM", 1024, 768);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    //
    pangolin::CreatePanel("menu").SetBounds(0.0,1.0,0.0,pangolin::Attach::Pix(175));
    pangolin::Var<bool> menuFollowCamera("menu.Follow Camera",true,true);
    pangolin::Var<bool> menuCamView("menu.Camera View",false,false);
    pangolin::Var<bool> menuTopView("menu.Top View",false,false);
    pangolin::Var<bool> menuShowPoints("menu.Show Points",true,true);

    pangolin::OpenGlRenderState vis_camera(
        pangolin::ProjectionMatrix(1024, 768, 500, 500, 512, 384, 0.1, 1000),
        pangolin::ModelViewLookAt(-3, -2, -1, 0, 0, 0, 0.0, -1.0, 0.0)
        );    

    // Add named OpenGL viewport to window and provide 3D Handler
    pangolin::View& vis_display = pangolin::CreateDisplay()
        .SetBounds(0.0, 1.0, pangolin::Attach::Pix(175), 1.0, -1024.0f/768.0f)
        .SetHandler(new pangolin::Handler3D(vis_camera));

    // pangolin::OpenGlMatrix Twc, Ow;
    // Twc.SetIdentity();
    // Ow.SetIdentity();

    while (!pangolin::ShouldQuit() && viewer_running_) {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        vis_display.Activate(vis_camera);

        // 绘制原点坐标系
        glLineWidth(5);
        glBegin (GL_LINES);
        glColor3f ( 0.8f,0.f,0.f );  //red
        glVertex3f(0,0,0);
        glVertex3f(1,0,0); //x
        glColor3f( 0.f,0.8f,0.f);  //green
        glVertex3f(0,0,0);
        glVertex3f(0,1,0); //y
        glColor3f( 0.2f,0.2f,1.f);  //bule
        glVertex3f(0,0,0);
        glVertex3f(0,0,1); //z
        glEnd();

        std::unique_lock<std::mutex> lock(viewer_data_mutex_);
        if (current_frame_) {
            for (auto& kf : all_keyframes_) {
                DrawFrame(kf.second, blue);
            }
            DrawCurrentFrame(current_frame_, green);
            //
            FollowCurrentFrame(vis_camera, menuFollowCamera);

            // cv::Mat img = PlotFrameImage();
            // cv::imshow("image", img);
            // cv::waitKey(1);

            // if (current_frame_->GPS_msg[3]==4) //rtk
            // {
            //     rtk_pose.push_back(Eigen::Vector3d(
            //         current_frame_->GPS_msg[0], 
            //         current_frame_->GPS_msg[1], 
            //         current_frame_->GPS_msg[2]));
            // }
            
        }
        //draw trajectory
        // static Eigen::Vector3d last_xyz = {0,0,0}; 
        // for (auto kfp: all_keyframes_)
        // {
        //     Eigen::Vector3d cur_xyz = kfp.second->Pose().inverse().translation();
        //     glColor3f(0,1,0);
        //     glLineWidth(2);
        //     glBegin(GL_LINES);
        //     glVertex3f(last_xyz.x(), last_xyz.y(), last_xyz.z());
        //     glVertex3f(cur_xyz.x(), cur_xyz.y(), cur_xyz.z());
        //     glEnd();
        //     last_xyz = cur_xyz;
        // }

        // draw rtk pose
        if(1)
        {
            glPointSize(4);
            glBegin(GL_POINTS);
            for (auto rtk_tmp : rtk_pose)
            {
                glColor3f(green[0], green[1], green[2]);
                glVertex3d(rtk_tmp[0], rtk_tmp[1], rtk_tmp[2]);
            }
            glEnd();
        }
        
        // draw fuse pose
        if(1)
        {
            glPointSize(4);
            glBegin(GL_POINTS);
            for (auto fuse_tmp : fuse_pose)
            {
                glColor3f(red[0], red[1], red[2]);
                glVertex3d(fuse_tmp[0], fuse_tmp[1], fuse_tmp[2]);
            }
            glEnd();
        }

        if (map_ && menuShowPoints) {
            DrawMapPoints();
        }
        pangolin::FinishFrame();
        usleep(5000);
    }

    LOG(INFO) << "Stop viewer";
}

cv::Mat Viewer::PlotFrameImage() {
    cv::Mat img_out;
    cv::cvtColor(current_frame_->left_img_, img_out, cv::COLOR_GRAY2BGR);
    for (size_t i = 0; i < current_frame_->features_left_.size(); ++i) {
        if (current_frame_->features_left_[i]->map_point_.lock()) {
            auto feat = current_frame_->features_left_[i];
            cv::circle(img_out, feat->position_.pt, 2, cv::Scalar(0, 250, 0), 2);
        }
    }
    return img_out;
}

void Viewer::FollowCurrentFrame(pangolin::OpenGlRenderState& vis_camera, bool follow) {
    Eigen::Matrix4d Twc;
    Twc = current_frame_->Pose().inverse().matrix();
    pangolin::OpenGlMatrix M;
    static double last_follow_x = 0, last_follow_y = 0, last_follow_z = 0;
    if(follow) {
        for (int i = 0; i<4; i++) {
            M.m[4*i] = Twc(0,i);
            M.m[4*i+1] = Twc(1,i);
            M.m[4*i+2] = Twc(2,i);
            M.m[4*i+3] = Twc(3,i);
        }
        last_follow_x = Twc(0,3); //tx
        last_follow_y = Twc(1,3); //ty
        last_follow_z = Twc(2,3); //tz
    }
    else {
        M.SetIdentity();
        M.m[12] = last_follow_x; //tx
        M.m[13] = last_follow_y; //ty
        M.m[14] = last_follow_z; //tz
    }
    vis_camera.Follow(M);
}

void Viewer::DrawCurrentFrame(Frame::Ptr frame, const float* color) {
    SE3 Twc = frame->Pose().inverse();
    const float sz = 0.11;
    const int line_width = 4.0;
    const float fx = 500;
    const float fy = 500;
    const float cx = 512;
    const float cy = 384;
    const float width = 1080;
    const float height = 768;

    glPushMatrix();

    Sophus::Matrix4f m = Twc.matrix().template cast<float>();
    glMultMatrixf((GLfloat*)m.data());

    if (color == nullptr) {
        glColor3f(1, 0, 0);
    } else
        glColor3f(color[0], color[1], color[2]);

    glLineWidth(line_width);
    glBegin(GL_LINES);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (0 - cx) / fx, sz * (0 - cy) / fy, sz);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (0 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (0 - cy) / fy, sz);

    glVertex3f(sz * (width - 1 - cx) / fx, sz * (0 - cy) / fy, sz);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (height - 1 - cy) / fy, sz);

    glVertex3f(sz * (width - 1 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(sz * (0 - cx) / fx, sz * (height - 1 - cy) / fy, sz);

    glVertex3f(sz * (0 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(sz * (0 - cx) / fx, sz * (0 - cy) / fy, sz);

    glVertex3f(sz * (0 - cx) / fx, sz * (0 - cy) / fy, sz);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (0 - cy) / fy, sz);

    glEnd();

    // 绘制坐标系
    float aixs_length = 0.2;
    glLineWidth(5);
    glBegin (GL_LINES);
    glColor3f ( 0.8f,0.f,0.f );
    glVertex3f(0,0,0);
    glVertex3f(aixs_length,0,0);
    glColor3f( 0.f,0.8f,0.f);
    glVertex3f(0,0,0);
    glVertex3f(0,aixs_length,0);
    glColor3f( 0.2f,0.2f,1.f);
    glVertex3f(0,0,0);
    glVertex3f(0,0,aixs_length);
    glEnd();

    glPopMatrix();
}

void Viewer::DrawFrame(Frame::Ptr frame, const float* color) {
    SE3 Twc = frame->Pose().inverse();
    const float sz = 0.1;
    const int line_width = 2.0;
    const float fx = 500;
    const float fy = 500;
    const float cx = 512;
    const float cy = 384;
    const float width = 1080;
    const float height = 768;

    glPushMatrix();

    Sophus::Matrix4f m = Twc.matrix().template cast<float>();
    glMultMatrixf((GLfloat*)m.data());

    if (color == nullptr) {
        glColor3f(1, 0, 0);
    } else
        glColor3f(color[0], color[1], color[2]);

    glLineWidth(line_width);
    glBegin(GL_LINES);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (0 - cx) / fx, sz * (0 - cy) / fy, sz);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (0 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(0, 0, 0);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (0 - cy) / fy, sz);

    glVertex3f(sz * (width - 1 - cx) / fx, sz * (0 - cy) / fy, sz);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (height - 1 - cy) / fy, sz);

    glVertex3f(sz * (width - 1 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(sz * (0 - cx) / fx, sz * (height - 1 - cy) / fy, sz);

    glVertex3f(sz * (0 - cx) / fx, sz * (height - 1 - cy) / fy, sz);
    glVertex3f(sz * (0 - cx) / fx, sz * (0 - cy) / fy, sz);

    glVertex3f(sz * (0 - cx) / fx, sz * (0 - cy) / fy, sz);
    glVertex3f(sz * (width - 1 - cx) / fx, sz * (0 - cy) / fy, sz);

    glEnd();

    // 绘制坐标系
    // glLineWidth(3);
    // glBegin (GL_LINES);
    // glColor3f ( 0.8f,0.f,0.f );
    // glVertex3f(0,0,0);
    // glVertex3f(0.5,0,0);
    // glColor3f( 0.f,0.8f,0.f);
    // glVertex3f(0,0,0);
    // glVertex3f(0,0.5,0);
    // glColor3f( 0.2f,0.2f,1.f);
    // glVertex3f(0,0,0);
    // glVertex3f(0,0,0.5);
    // glEnd();

    glPopMatrix();
}

void Viewer::DrawMapPoints() {
    glPointSize(2);
    glBegin(GL_POINTS);
    for (auto& landmark : all_landmarks_) {
        auto pos = landmark.second->Pos();
        glColor3f(black[0], black[1], black[2]);
        glVertex3d(pos[0], pos[1], pos[2]);
    }
    glEnd();
    // draw active landmarks
    // glPointSize(3);
    // glBegin(GL_POINTS);
    // for (auto& landmark : active_landmarks_) {
    //     auto pos = landmark.second->Pos();
    //     glColor3f(red[0], red[1], red[2]);
    //     glVertex3d(pos[0], pos[1], pos[2]);
    // }
    // glEnd();
}

}  // namespace myslam
