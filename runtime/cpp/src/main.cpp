/*******************************************************************************
 * Copyright(c) Black Sesame Technologies Inc., All right reserved.
 *
 * YOLOV9 all-tasks deployment demo for BST A2000 (U/L).
 *   det / seg / pose / obb / cls — task auto-detected from the compiled model.
 ******************************************************************************/

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "bsnn_model_load.h"
#include "image_process.h"

using namespace std;

struct RunStats {
    double resize_ms      = 0.0;
    double pad_ms         = 0.0;
    double convert_ms     = 0.0;
    double model_io_ms    = 0.0;
    double infer_ms       = 0.0;
    double postprocess_ms = 0.0;
    double draw_ms        = 0.0;
    double total_ms       = 0.0;
    int    obj_count      = 0;
};

static const char* dtype_name(int dtype)
{
    switch (dtype) {
        case BSNN_TENSOR_INT8:   return "INT8";
        case BSNN_TENSOR_INT16:  return "INT16";
        case BSNN_TENSOR_FP16:   return "FP16";
        case BSNN_TENSOR_UINT8:  return "UINT8";
        case BSNN_TENSOR_UINT16: return "UINT16";
        case BSNN_TENSOR_INT32:  return "INT32";
        case BSNN_TENSOR_UINT32: return "UINT32";
        case BSNN_TENSOR_FP32:   return "FP32";
        default:                 return "UNKNOWN";
    }
}

static const char* ctype_name(int ctype)
{
    switch (ctype) {
        case BSNN_TENSOR_DEFAULT: return "DEFAULT";
        case BSNN_TENSOR_RGB888:  return "RGB888";
        case BSNN_TENSOR_RGB888P: return "RGB888P";
        case BSNN_TENSOR_RGBD:    return "RGBD";
        case BSNN_TENSOR_RGBA:    return "RGBA";
        case BSNN_TENSOR_YUYV:    return "YUYV";
        case BSNN_TENSOR_UYVY:    return "UYVY";
        case BSNN_TENSOR_NV12:    return "NV12";
        case BSNN_TENSOR_NV21:    return "NV21";
        case BSNN_TENSOR_YUV420P: return "YUV420P";
        case BSNN_TENSOR_MULTI_PD:return "MULTI_PD";
        default:                  return "UNKNOWN";
    }
}

static void print_tensor_attr(const char* tag, const bsnn_tensor_attr& attr)
{
    printf("[yolov9] %s name=%s dims=[", tag, attr.name ? attr.name : "?");
    for (int i = 0; i < attr.dims_size; ++i) {
        printf("%s%u", (i == 0) ? "" : ",", attr.dims[i]);
    }
    printf("] dtype=%s ctype=%s dorder=%s size=%zu\n", dtype_name(attr.dtype),
           ctype_name(attr.ctype),
           (attr.dorder == BSNN_TENSOR_NHWC) ? "NHWC" : "NCHW",
           static_cast<size_t>(attr.size));
}

static bool dump_raw_output(const BSNN_MODEL& model, const string& path)
{
    // dump output0 as raw fp16 bytes for PC-side comparison
    const auto& attrs = model.GetOutputAttrs();
    const auto& outs  = model.GetOutputs();
    if (attrs.empty() || !outs[0]) {
        return false;
    }
    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outs[0]);
    if (!mem || !mem->va) {
        return false;
    }

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(mem->va), mem->size);
    ofs.close();
    printf("-> Raw output dumped (%zu bytes) -> %s\n",
           static_cast<size_t>(mem->size), path.c_str());
    return true;
}

static void print_det(const vector<ObjInfo>& result, float conf, bool obb = false)
{
    printf("-> The number of objects detected: %zu (conf>=%.2f)\n", result.size(),
           static_cast<double>(conf));
    for (size_t i = 0; i < result.size(); ++i) {
        const ObjInfo& obj = result[i];
        const string name = obb ? dota_name(obj.classId) : class_name(obj.classId);
        printf("  [%2zu] %-18s conf=%.3f  box=(%d,%d,%d,%d)\n",
               i + 1, name.c_str(), static_cast<double>(obj.score),
               static_cast<int>(lround(obj.x1)), static_cast<int>(lround(obj.y1)),
               static_cast<int>(lround(obj.x2)), static_cast<int>(lround(obj.y2)));
    }
}

static void print_cls(const vector<pair<int, float>>& top5)
{
    printf("-> Classification top5:\n");
    for (const auto& pr : top5) {
        printf("  %-30s id=%3d  p=%.4f\n", imagenet_name(pr.first).c_str(),
               pr.first, static_cast<double>(pr.second));
    }
}

BSNN_RET run_inference(cv::Mat& img, BSNN_MODEL& bsnn_model, YoloV9Task task,
                       Timer& fps, float conf_threshold, float iou_threshold,
                       const string& dump_raw_path, RunStats* stats = nullptr)
{
    cv::Mat input_image;

    const auto& in_attrs = bsnn_model.GetInputAttrs();
    if (in_attrs.empty()) {
        fprintf(stderr, "[yolov9] model has no input tensor\n");
        return BSNN_ERR_INVALID;
    }
    const bool is_nv12 = (in_attrs[0].ctype == BSNN_TENSOR_NV12);

    // Camera-like test data: BGR->NV12 is NOT timed.
    cv::Mat i420;
    if (is_nv12) {
        i420 = bgr_to_yuv420(img);
    }

    fps.reset();

    vector<uint8_t> input_buf;
    size_t input_img_len = 0;
    PreprocessInfo geom;
    double convert_ms = 0.0;

    if (is_nv12) {
        geom = preprocess_nv12(i420, img.size(),
                               static_cast<size_t>(in_attrs[0].size), input_buf);
        input_img_len = input_buf.size();
        convert_ms = geom.pack_ms;
    } else {
        geom = preprocess(img, input_image);

        Timer convert_timer;
        convert_timer.reset();

        if (!input_image.isContinuous()) {
            input_image = input_image.clone();
        }
        if (!fill_model_input(input_image, in_attrs[0], input_buf, input_img_len)) {
            return BSNN_ERR_INVALID;
        }
        convert_ms = convert_timer.elapsed_micro() / 1000.0;
    }

    // step 2: inference
    Timer run_timer;
    run_timer.reset();
    if (!bsnn_model.Run(input_buf.data(), input_img_len)) {
        return BSNN_NOK;
    }
    const double run_total_ms = run_timer.elapsed_micro() / 1000.0;
    const double infer_ms     = bsnn_model.GetLastInferMs();
    const double model_io_ms  = run_total_ms - infer_ms;

    // step 3: postprocess per task
    Timer post_timer;
    post_timer.reset();

    vector<ObjInfo> result;
    vector<cv::Mat> masks;
    vector<vector<cv::Point2f>> keypoints;
    vector<float> angles;
    vector<pair<int, float>> top5;
    int cls_id = -1;
    float cls_score = 0.0f;

    switch (task) {
        case YoloV9Task::DETECT:
            yolov9_det_postprocess(bsnn_model, geom, img.size(), conf_threshold,
                                   iou_threshold, result);
            break;
        case YoloV9Task::SEG:
            yolov9_seg_postprocess(bsnn_model, geom, img.size(), conf_threshold,
                                   iou_threshold, result, masks);
            break;
        case YoloV9Task::POSE:
            yolov9_pose_postprocess(bsnn_model, geom, img.size(), conf_threshold,
                                    iou_threshold, result, keypoints);
            break;
        case YoloV9Task::OBB:
            yolov9_obb_postprocess(bsnn_model, geom, img.size(), conf_threshold,
                                   result, angles);
            break;
        case YoloV9Task::CLS:
            yolov9_cls_postprocess(bsnn_model, cls_id, cls_score, top5);
            break;
        default:
            fprintf(stderr, "[yolov9] unknown task\n");
            return BSNN_ERR_INVALID;
    }

    const double postprocess_ms = post_timer.elapsed_micro() / 1000.0;

    if (!dump_raw_path.empty()) {
        dump_raw_output(bsnn_model, dump_raw_path);
    }

    if (task == YoloV9Task::CLS) {
        print_cls(top5);
    } else {
        print_det(result, conf_threshold, task == YoloV9Task::OBB);
    }

    Timer draw_timer;
    draw_timer.reset();
    switch (task) {
        case YoloV9Task::DETECT: draw_bboxes(img, result); break;
        case YoloV9Task::SEG:
            draw_bboxes(img, result);
            draw_masks(img, result, masks);
            break;
        case YoloV9Task::POSE:
            draw_bboxes(img, result);
            draw_keypoints(img, result, keypoints);
            break;
        case YoloV9Task::OBB:    draw_obb(img, result, angles); break;
        case YoloV9Task::CLS:    draw_cls_top5(img, top5); break;
        default: break;
    }
    const double draw_ms = draw_timer.elapsed_micro() / 1000.0;

    if (stats) {
        stats->resize_ms      = geom.resize_ms;
        stats->pad_ms         = geom.pad_ms;
        stats->convert_ms     = convert_ms;
        stats->model_io_ms    = model_io_ms;
        stats->infer_ms       = infer_ms;
        stats->postprocess_ms = postprocess_ms;
        stats->draw_ms        = draw_ms;
        stats->total_ms       = fps.elapsed_micro() / 1000.0;
        stats->obj_count = (task == YoloV9Task::CLS) ? static_cast<int>(top5.size())
                                                     : static_cast<int>(result.size());
    }

    bsnn_model.ReleaseOutputBuffer();
    return BSNN_SUCCESS;
}

static void print_usage(const char* prog)
{
    printf("Usage: %s [options]\n", prog);
    printf("  -i, --image <path>     input image (default: ../../test_data/bus.jpg)\n");
    printf("  -m, --model <path>     BSNN model dir or metadata.bin (default: ../../model/a2000l/yolov9t)\n");
    printf("  -o, --output <path>    annotated output image (default: ./output/result.jpg)\n");
    printf("      --conf <float>     confidence threshold (default: %.2f)\n",
           static_cast<double>(CONF_THRESHOLD));
    printf("      --iou <float>      NMS IoU threshold (default: %.2f)\n",
           static_cast<double>(NMS_THRESHOLD));
    printf("      --loop <n>         run n times, 0 = infinite (default: 1)\n");
    printf("      --dump-raw <path>  dump raw output0 tensor (fp16 bytes)\n");
    printf("  -h, --help             show this help\n");
}

int main(int argc, char* argv[])
{
    string in_image_path   = "../../test_data/bus.jpg";
    string bsnn_model_path = "../../model/a2000l/yolov9t";
    string out_image_path  = "./output/result.jpg";
    string dump_raw_path;
    float conf_threshold = CONF_THRESHOLD;
    float iou_threshold  = NMS_THRESHOLD;
    int loop_count = 1;

    for (int i = 1; i < argc; i++) {
        const string arg = argv[i];
        auto need_value = [&](const char* opt) -> bool {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires a value\n", opt);
                return false;
            }
            return true;
        };

        if (arg == "-i" || arg == "--image") {
            if (!need_value(arg.c_str())) return -1;
            in_image_path = argv[++i];
        } else if (arg == "-m" || arg == "--model") {
            if (!need_value(arg.c_str())) return -1;
            bsnn_model_path = argv[++i];
        } else if (arg == "-o" || arg == "--output") {
            if (!need_value(arg.c_str())) return -1;
            out_image_path = argv[++i];
        } else if (arg == "--conf") {
            if (!need_value(arg.c_str())) return -1;
            conf_threshold = std::stof(argv[++i]);
        } else if (arg == "--iou") {
            if (!need_value(arg.c_str())) return -1;
            iou_threshold = std::stof(argv[++i]);
        } else if (arg == "--loop") {
            if (!need_value(arg.c_str())) return -1;
            loop_count = std::stoi(argv[++i]);
        } else if (arg == "--dump-raw") {
            if (!need_value(arg.c_str())) return -1;
            dump_raw_path = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg[0] != '-') {
            if (in_image_path == "../../test_data/bus.jpg") {
                in_image_path = arg;
            } else if (bsnn_model_path == "../../model/a2000l/yolov9t") {
                bsnn_model_path = arg;
            }
        } else {
            fprintf(stderr, "Warning: unknown option: %s\n", arg.c_str());
        }
    }

    BSNN_MODEL bsnn_model(bsnn_model_path);
    if (!bsnn_model.model_init_succ_) {
        cerr << "Error: Model initialization failed: " << bsnn_model_path << endl;
        return -1;
    }

    const auto& in_attrs  = bsnn_model.GetInputAttrs();
    const auto& out_attrs = bsnn_model.GetOutputAttrs();
    for (size_t i = 0; i < in_attrs.size(); ++i) {
        print_tensor_attr("input ", in_attrs[i]);
    }
    for (size_t i = 0; i < out_attrs.size(); ++i) {
        print_tensor_attr("output", out_attrs[i]);
    }

    const YoloV9Task task = yolov9_detect_task(bsnn_model);
    printf("[yolov9] detected task: %s\n", yolov9_task_name(task));
    if (task == YoloV9Task::UNKNOWN) {
        cerr << "Error: cannot detect yolov9 task from output shapes" << endl;
        return -1;
    }

    Timer time, fps;
    int current_loop = 0;
    BSNN_RET ret = BSNN_SUCCESS;
    vector<RunStats> all_stats;
    RunStats last_stats;

    while (loop_count == 0 || current_loop < loop_count) {
        if (loop_count != 1 && (current_loop % 100 == 0 || current_loop == loop_count - 1)) {
            printf("--- Loop Execution: %d ---\n", current_loop + 1);
        }

        cv::Mat img = cv::imread(in_image_path);
        if (img.empty()) {
            printf("img.empty = %d (%s)\n", img.empty(), in_image_path.c_str());
            ret = BSNN_ERR_INVALID;
            break;
        }

        RunStats s;
        ret = run_inference(img, bsnn_model, task, fps, conf_threshold, iou_threshold,
                            dump_raw_path, &s);
        if (ret != BSNN_SUCCESS) {
            break;
        }
        last_stats = s;
        if (loop_count != 1) {
            all_stats.push_back(s);
        }

        if (!out_image_path.empty()) {
            std::filesystem::path out_path(out_image_path);
            if (out_path.has_parent_path()) {
                std::error_code ec;
                std::filesystem::create_directories(out_path.parent_path(), ec);
            }
            if (!cv::imwrite(out_image_path, img)) {
                fprintf(stderr, "Warning: failed to write result image: %s\n",
                        out_image_path.c_str());
            } else if (loop_count == 1) {
                cout << "-> Saved result to: " << out_image_path << endl;
            }
        }

        current_loop++;
    }

    if (!all_stats.empty()) {
        double sum_resize = 0, sum_pad = 0, sum_cvt = 0, sum_io = 0;
        double sum_infer = 0, sum_post = 0, sum_draw = 0, sum_total = 0;
        double min_infer = std::numeric_limits<double>::max();
        double max_infer = 0;
        for (const auto& s : all_stats) {
            sum_resize += s.resize_ms;
            sum_pad    += s.pad_ms;
            sum_cvt    += s.convert_ms;
            sum_io     += s.model_io_ms;
            sum_infer += s.infer_ms;
            sum_post  += s.postprocess_ms;
            sum_draw  += s.draw_ms;
            sum_total += s.total_ms;
            if (s.infer_ms < min_infer) min_infer = s.infer_ms;
            if (s.infer_ms > max_infer) max_infer = s.infer_ms;
        }
        const int n = static_cast<int>(all_stats.size());
        printf("\n========== Loop Statistics (%d runs) ==========\n", n);
        printf("  Preprocess  avg: %6.2f ms   (resize only)\n", sum_resize / n);
        if (sum_pad > 0.0) {
            printf("  Pad         avg: %6.2f ms   (114 letterbox padding)\n", sum_pad / n);
        }
        printf("  InputCvt    avg: %6.2f ms   (color/UV pack + input buffer)\n", sum_cvt / n);
        printf("  BSNN IO     avg: %6.2f ms\n", sum_io / n);
        printf("  Inference   avg: %6.2f ms   min: %6.2f ms   max: %6.2f ms\n",
               sum_infer / n, min_infer, max_infer);
        printf("  Infer FPS   avg: %7.2f   (only inference)\n", 1000.0 * n / sum_infer);
        printf("  Postprocess avg: %6.2f ms\n", sum_post / n);
        printf("  Draw        avg: %6.2f ms\n", sum_draw / n);
        printf("  Total       avg: %6.2f ms   avg FPS: %.2f\n", sum_total / n,
               1000.0 * n / sum_total);
        printf("================================================\n");
    } else if (ret == BSNN_SUCCESS) {
        printf("\n========== Single Run ==========\n");
        printf("  Preprocess  : %6.2f ms   (resize only)\n", last_stats.resize_ms);
        if (last_stats.pad_ms > 0.0) {
            printf("  Pad         : %6.2f ms   (114 letterbox padding)\n", last_stats.pad_ms);
        }
        printf("  InputCvt    : %6.2f ms   (color/UV pack + input buffer)\n",
               last_stats.convert_ms);
        printf("  BSNN IO     : %6.2f ms\n", last_stats.model_io_ms);
        printf("  Inference   : %6.2f ms\n", last_stats.infer_ms);
        printf("  Infer FPS   : %7.2f   (only inference)\n",
               last_stats.infer_ms > 0.0 ? 1000.0 / last_stats.infer_ms : 0.0);
        printf("  Postprocess : %6.2f ms\n", last_stats.postprocess_ms);
        printf("  Draw        : %6.2f ms\n", last_stats.draw_ms);
        printf("  Total       : %6.2f ms\n", last_stats.total_ms);
        printf("================================\n");
    }

    if (ret != BSNN_SUCCESS) {
        cerr << "Error: Program execution failed with code " << ret << endl;
        return -1;
    }

    printf("SUCCESS\n");
    return 0;
}
