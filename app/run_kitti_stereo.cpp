//
// Created by huws on 23-03-19.
//

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <sys/stat.h>
#include <glog/logging.h>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include "vo_system.h"

using namespace std;

bool LoadImages(const string &strPathToSequence, vector<string> &vstrImageLeft,
                vector<string> &vstrImageRight, vector<double> &vTimestamps);
bool FileExists(const string& path);
bool DirExists(const string& path);
bool MakeDirIfNeeded(const string& path);
string JoinPath(const string& lhs, const string& rhs);
string BaseDir(const string& path);
string BaseName(const string& path);
string ResolveDefaultConfig(const string& argv0);
void PrintUsage(const char* program);

int main(int argc, char **argv) 
{
    if (argc < 2) {
        PrintUsage(argv[0]);
        return -1;
    }

    string data_path;
    string config_file_path;
    bool enable_viewer = true;
    bool show_debug_images = true;
    bool wait_at_end = false;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_file_path = argv[++i];
        } else if (arg == "--no-viewer") {
            enable_viewer = false;
            show_debug_images = false;
        } else if (arg == "--no-debug-images") {
            show_debug_images = false;
        } else if (arg == "--wait-at-end") {
            wait_at_end = true;
        } else if (arg == "-h" || arg == "--help") {
            PrintUsage(argv[0]);
            return 0;
        } else if (data_path.empty()) {
            data_path = arg;
        } else if (config_file_path.empty()) {
            config_file_path = arg;
        } else {
            cerr << "Unknown argument: " << arg << endl;
            PrintUsage(argv[0]);
            return -1;
        }
    }

    if (data_path.empty()) {
        PrintUsage(argv[0]);
        return -1;
    }

    if (config_file_path.empty()) {
        config_file_path = ResolveDefaultConfig(argv[0]);
    }
    if (!FileExists(config_file_path)) {
        cerr << "Config file not found: " << config_file_path << endl;
        return -1;
    }

    if (!show_debug_images) {
        setenv("ZZSLAM_SHOW_DEBUG_IMAGES", "0", 1);
    }

    const string log_dir = JoinPath(JoinPath(BaseDir(argv[0]), ".."), "logs");
    MakeDirIfNeeded(log_dir);

    google::InitGoogleLogging(argv[0]);
    google::SetLogDestination(google::GLOG_INFO, (log_dir + "/").c_str());
    google::SetStderrLogging(google::INFO);  
    FLAGS_logbufsecs = 0;  

    vector<string> vstrImageLeft;
    vector<string> vstrImageRight;
    vector<double> vTimestamps;
    if (!LoadImages(data_path, vstrImageLeft, vstrImageRight, vTimestamps)) {
        LOG(ERROR) << "Failed to load stereo image list from: " << data_path;
        return -1;
    }

    const int nImages = vstrImageLeft.size();
    LOG(INFO) << "Loaded " << nImages << " stereo frames from " << data_path;
    LOG(INFO) << "Using config: " << config_file_path;

    // vo init here
    myslam::VisualOdometry::Ptr vo(new myslam::VisualOdometry(config_file_path, enable_viewer));
    bool init_success = vo->Init();
    if(!init_success) {
        LOG(FATAL) << "VO init failed!,please check.";
        return -1;
    }
    // vector<float> vTimesTrack;
    // vTimesTrack.resize(nImages);

    cv::Mat imLeft, imRight;
    //main loop
    for(int ni=0; ni<nImages; ni++)
    {
        // Read left and right images from file
        imLeft = cv::imread(vstrImageLeft[ni], cv::IMREAD_UNCHANGED);
        imRight = cv::imread(vstrImageRight[ni], cv::IMREAD_UNCHANGED);
        double tframe = vTimestamps[ni];

        if(imLeft.empty()) 
        {
            LOG(ERROR) << "Failed to load image at: "
                 << string(vstrImageLeft[ni]) << endl;
            return -1;
        }
        if(imRight.empty())
        {
            LOG(ERROR) << "Failed to load image at: "
                 << string(vstrImageRight[ni]) << endl;
            return -1;
        }
        // cv::imshow("curren frame", imLeft);
        
        myslam::Multi_Sensor_Data data_input;
        data_input.time_stamp_ = tframe;
        data_input.left_img = imLeft;
        data_input.right_img = imRight;

        SE3 tcw_now = vo->TrackStereo(data_input);

        if (show_debug_images) {
            int k = cv::waitKey(1);
            if (k==27)
                break;
        }
        
    }

    LOG(INFO) << "the dataset is run out.";
    if (wait_at_end) {
        LOG(INFO) << "Press ESC or q in an OpenCV window to exit.";
        while (true) {
            int key = cv::waitKey(30);
            if (key == 27 || key == 'q' || key == 'Q') {
                break;
            }
        }
    }
    // myslam::VisualOdometry::Ptr vo(
    //     new myslam::VisualOdometry(FLAGS_config_file));
    // assert(vo->Init() == true);
    // vo->Run();

    return 0;
}


bool LoadImages(const string &strPathToSequence, vector<string> &vstrImageLeft,
                vector<string> &vstrImageRight, vector<double> &vTimestamps)
{
    vstrImageLeft.clear();
    vstrImageRight.clear();
    vTimestamps.clear();

    string left_dir = JoinPath(strPathToSequence, "image_0");
    string right_dir = JoinPath(strPathToSequence, "image_1");
    if (!DirExists(left_dir) || !DirExists(right_dir))
    {
        left_dir = JoinPath(strPathToSequence, "left");
        right_dir = JoinPath(strPathToSequence, "right");
    }

    if (!DirExists(left_dir) || !DirExists(right_dir)) {
        cerr << "Dataset should contain image_0/image_1 or left/right directories." << endl;
        return false;
    }

    vector<cv::String> left_files;
    cv::glob(JoinPath(left_dir, "*.png"), left_files, false);
    sort(left_files.begin(), left_files.end());
    if (left_files.empty()) {
        cerr << "No png images found in: " << left_dir << endl;
        return false;
    }

    string strPathTimeFile = JoinPath(strPathToSequence, "times.txt");
    ifstream fTimes(strPathTimeFile.c_str());
    if (fTimes.is_open())
    {
        while(!fTimes.eof())
        {
            string s;
            getline(fTimes,s);
            if(!s.empty())
            {
                stringstream ss;
                ss << s;
                double t;
                ss >> t;
                vTimestamps.push_back(t);
            }
        }
    }

    for(size_t i=0; i<left_files.size(); i++)
    {
        string left_path = string(left_files[i]);
        string right_path = JoinPath(right_dir, BaseName(left_path));
        if (!FileExists(right_path)) {
            cerr << "Missing right image for: " << left_path << endl;
            return false;
        }
        vstrImageLeft.push_back(left_path);
        vstrImageRight.push_back(right_path);
        if (i >= vTimestamps.size()) {
            vTimestamps.push_back(static_cast<double>(i) * 0.1);
        }
    }

    if (vTimestamps.size() > vstrImageLeft.size()) {
        vTimestamps.resize(vstrImageLeft.size());
    }
    return !vstrImageLeft.empty();
}

bool FileExists(const string& path) {
    struct stat buffer;
    return stat(path.c_str(), &buffer) == 0 && S_ISREG(buffer.st_mode);
}

bool DirExists(const string& path) {
    struct stat buffer;
    return stat(path.c_str(), &buffer) == 0 && S_ISDIR(buffer.st_mode);
}

bool MakeDirIfNeeded(const string& path) {
    if (DirExists(path)) return true;
    return mkdir(path.c_str(), 0755) == 0;
}

string JoinPath(const string& lhs, const string& rhs) {
    if (lhs.empty()) return rhs;
    if (lhs.back() == '/') return lhs + rhs;
    return lhs + "/" + rhs;
}

string BaseDir(const string& path) {
    size_t pos = path.find_last_of('/');
    if (pos == string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

string BaseName(const string& path) {
    size_t pos = path.find_last_of('/');
    if (pos == string::npos) return path;
    return path.substr(pos + 1);
}

string ResolveDefaultConfig(const string& argv0) {
    vector<string> candidates;
    candidates.push_back("./config/default.yaml");
    candidates.push_back("../config/default.yaml");
    candidates.push_back(JoinPath(JoinPath(BaseDir(argv0), ".."), "config/default.yaml"));
    for (auto& path : candidates) {
        if (FileExists(path)) return path;
    }
    return "../config/default.yaml";
}

void PrintUsage(const char* program) {
    cout << "usage: " << program << " data_path [config_path] [--no-viewer] [--no-debug-images] [--wait-at-end]\n"
         << "  data_path may contain KITTI image_0/image_1 or simple left/right folders.\n";
}
