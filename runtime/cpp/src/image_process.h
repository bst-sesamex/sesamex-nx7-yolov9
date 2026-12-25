#ifndef __IMAGE_PROCESS_H__
#define __IMAGE_PROCESS_H__

#include <cstdint>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "bsnn.h"
#include "bsnn_model_load.h"
#include "zutils.h"

#define IMG_WIDTH  640
#define IMG_HEIGHT 640

// ---------------------------------------------------------------------------
// YOLOV9 task list (ultralytics default export, raw heads for every task).
//   det  : output0 [1, 84, 8400]      4 box(cx,cy,w,h) + 80 cls, NMS on CPU
//   seg  : output0 [1, 116, 8400]     4 box + 80 cls + 32 mask coefs
//          output1 [1, 32, 160, 160]  proto masks
//   pose : output0 [1, 56, 8400]      4 box + 1 conf + 17x3 kpt(x,y,conf)
//   obb  : output0 [1, 20, 8400]      4 box + 1 angle(rad) + 15 DOTA cls scores
//   cls  : output0 [1, 1000]          ImageNet logits
// ---------------------------------------------------------------------------
#define YOLOV9_NUM_CLASSES    80
#define YOLOV9_NUM_KPTS       17
#define YOLOV9_SEG_COEFS      32
#define YOLOV9_NUM_DOTA       15
#define YOLOV9_ANCHORS        8400
#define CONF_THRESHOLD 0.25f
#define NMS_THRESHOLD  0.45f
#define MASK_THRESHOLD 0.5f

// Task kind, auto-detected from the output tensor shapes.
enum class YoloV9Task {
    DETECT,
    SEG,
    POSE,
    OBB,
    CLS,
    UNKNOWN,
};

YoloV9Task yolov9_detect_task(const BSNN_MODEL& model);
const char* yolov9_task_name(YoloV9Task task);

// Geometry + timing of the input preprocessing pipeline.
// Model-space -> original-image mapping:  orig = (model - pad) * scale
struct PreprocessInfo {
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float pad_x   = 0.0f;
    float pad_y   = 0.0f;

    double resize_ms = 0.0;
    double pad_ms    = 0.0;
    double pack_ms   = 0.0;
};

// Letterbox path: resize + 114 padding to 640x640, BGR in / BGR out.
PreprocessInfo preprocess(const cv::Mat& src, cv::Mat& dst);

// Full-resolution BGR -> YUV420(I420) — only for building camera-like test data.
cv::Mat bgr_to_yuv420(const cv::Mat& bgr);

// NV12 path: resize Y/UV planes directly (stretch) + pack NV12 buffer.
PreprocessInfo preprocess_nv12(const cv::Mat& i420, const cv::Size& src_size,
                               size_t input_size, std::vector<uint8_t>& input_buf);

// Fill the model input buffer from the letterboxed BGR image, following the
// runtime tensor attributes (FP16 NCHW / RGB888 / NV12 / FP32 ...).
bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len);

// Decode FP16/FP32 output tensor [.., C] into a float matrix (rows x C).
cv::Mat yolov9_decode_rows(const BSNN_MODEL& model, int out_idx, int attrs_per_row);

// ------------------------------- det ---------------------------------------
// output0 [1, 84, 8400] raw predictions; DFL box decode + class sigmoid are
// already applied by the graph (values are xywh-abs + per-class scores).
// Transposed layout: column c = anchor c, rows 0..3 = box, 4..83 = class scores.
void yolov9_det_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            float iou_threshold, std::vector<ObjInfo>& det_objs);

// --------------------------- seg / pose / obb -------------------------------
// End-to-end outputs [1, 300, A]; row = x1,y1,x2,y2,(+extra),score,class_id.
void yolov9_seg_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            float iou_threshold,
                            std::vector<ObjInfo>& det_objs,
                            std::vector<cv::Mat>& masks);

void yolov9_pose_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                             const cv::Size& orig_size, float conf_threshold,
                             float iou_threshold,
                             std::vector<ObjInfo>& det_objs,
                             std::vector<std::vector<cv::Point2f>>& keypoints);

void yolov9_obb_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            std::vector<ObjInfo>& det_objs,
                            std::vector<float>& angles);

// -------------------------------- cls --------------------------------------
// output0 [1, 1000] logits; returns (top1 index, softmax score).
bool yolov9_cls_postprocess(const BSNN_MODEL& model, int& class_id, float& score,
                            std::vector<std::pair<int, float>>& top5);

// Common NMS (axis-aligned boxes, input in model space).
void nms_boxes(std::vector<ObjInfo>& boxes, float iou_threshold);

void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result);
void draw_masks(cv::Mat& img, const std::vector<ObjInfo>& objs,
                const std::vector<cv::Mat>& masks);
void draw_keypoints(cv::Mat& img, const std::vector<ObjInfo>& objs,
                    const std::vector<std::vector<cv::Point2f>>& keypoints);
void draw_obb(cv::Mat& img, const std::vector<ObjInfo>& objs,
              const std::vector<float>& angles);
void draw_cls_top5(cv::Mat& img, const std::vector<std::pair<int, float>>& top5);

std::string class_name(int class_id);           // COCO 80
std::string dota_name(int class_id);            // DOTA-v1.0 15 (obb heads)

// ImageNet 1000 labels — defined in imagenet_info.h
#include "imagenet_info.h"

#endif
