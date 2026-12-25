#include "image_process.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "coco_info.h"

namespace {

constexpr int kNumDetClasses = 80;   // COCO
constexpr int kNumClsClasses = 1000; // ImageNet

inline float half_to_float(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }

    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float clipf(float v, float lo, float hi)
{
    return std::min(std::max(v, lo), hi);
}

cv::Scalar class_color(int class_id)
{
    const int idx = ((class_id % 256) + 256) % 256;
    const int hue = (idx * 37) % 180;
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 220, 255));
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    const cv::Vec3b v = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(v[0], v[1], v[2]);
}

// Skeleton for COCO 17 keypoints (19 segments, indices into the kpt list).
// Skeleton for COCO 17 keypoints: 19 bones (indices into the 17 kpt list).
const int kSkeleton[][2] = {
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12}, {5, 11}, {6, 12},
    {5, 6},   {5, 7},   {6, 8},   {7, 9},   {8, 10},  {1, 2},  {0, 1},
    {0, 2},   {1, 3},   {2, 4},   {3, 5},   {4, 6},
};

} // namespace

// ---------------------------------------------------------------------------
// task auto-detection
// ---------------------------------------------------------------------------
YoloV9Task yolov9_detect_task(const BSNN_MODEL& model)
{
    const auto& attrs = model.GetOutputAttrs();
    if (attrs.empty()) {
        return YoloV9Task::UNKNOWN;
    }

    auto numel = [](const bsnn_tensor_attr& a) {
        int64_t n = 1;
        for (int i = 0; i < a.dims_size; ++i) {
            n *= a.dims[i];
        }
        return n;
    };

    // The raw head is [1, C, 8400] in memory (channels-first), but runtimes
    // report the dims in different orders: v1.5.x gives [1,1,C,8400] while
    // v1.2.x gives [8400,C,1,1]. Accept either — find the 8400 anchor dim and
    // read the channel dim next to it.
    auto anchor_chans = [](const bsnn_tensor_attr& a, int* chans) {
        for (int i = 0; i < a.dims_size; ++i) {
            if (a.dims[i] == YOLOV9_ANCHORS) {
                if (i > 0) {
                    *chans = static_cast<int>(a.dims[i - 1]);
                } else {
                    // reversed report [8400, C, 1, 1]: channel dim follows
                    *chans = (a.dims_size > 1 && a.dims[1] != 1)
                                 ? static_cast<int>(a.dims[1]) : 0;
                }
                return true;
            }
        }
        return false;
    };

    // cls: single output [1, 1000]
    if (attrs.size() == 1) {
        const int64_t n = numel(attrs[0]);
        const int last = attrs[0].dims[attrs[0].dims_size - 1];
        if (last == 1000 || n == 1000) {
            return YoloV9Task::CLS;
        }
        // raw heads share [1, C, 8400]: C = 84 det / 56 pose / 20 obb
        int chans = 0;
        if (anchor_chans(attrs[0], &chans)) {
            if (chans == 4 + YOLOV9_NUM_CLASSES)          return YoloV9Task::DETECT;
            if (chans == 4 + 1 + YOLOV9_NUM_KPTS * 3)     return YoloV9Task::POSE;
            if (chans == 4 + 1 + YOLOV9_NUM_DOTA)         return YoloV9Task::OBB;
        }
        return YoloV9Task::UNKNOWN;
    }

    // seg: 2 outputs — [1,116,8400] + [1,32,160,160] proto
    if (attrs.size() >= 2) {
        int chans0 = 0;
        if (anchor_chans(attrs[0], &chans0) &&
            chans0 == 4 + YOLOV9_NUM_CLASSES + YOLOV9_SEG_COEFS) {
            return YoloV9Task::SEG;
        }
    }
    return YoloV9Task::UNKNOWN;
}

const char* yolov9_task_name(YoloV9Task task)
{
    switch (task) {
        case YoloV9Task::DETECT: return "detect";
        case YoloV9Task::SEG:    return "segment";
        case YoloV9Task::POSE:   return "pose";
        case YoloV9Task::OBB:    return "obb";
        case YoloV9Task::CLS:    return "classify";
        default:                 return "unknown";
    }
}

// ---------------------------------------------------------------------------
// preprocessing
// ---------------------------------------------------------------------------
PreprocessInfo preprocess(const cv::Mat& src, cv::Mat& dst)
{
    const double width  = static_cast<double>(src.cols);
    const double height = static_cast<double>(src.rows);

    const double r = std::min(IMG_WIDTH / width, IMG_HEIGHT / height);

    const int new_w = static_cast<int>(std::lround(width * r));
    const int new_h = static_cast<int>(std::lround(height * r));

    Timer resize_timer;
    resize_timer.reset();
    cv::resize(src, dst, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    const double resize_ms = resize_timer.elapsed_micro() / 1000.0;

    const double dw = (IMG_WIDTH - new_w) / 2.0;
    const double dh = (IMG_HEIGHT - new_h) / 2.0;
    const int top    = static_cast<int>(std::lround(dh - 0.1));
    const int bottom = static_cast<int>(std::lround(dh + 0.1));
    const int left   = static_cast<int>(std::lround(dw - 0.1));
    const int right  = static_cast<int>(std::lround(dw + 0.1));

    Timer pad_timer;
    pad_timer.reset();
    cv::copyMakeBorder(dst, dst, top, bottom, left, right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    const double pad_ms = pad_timer.elapsed_micro() / 1000.0;

    PreprocessInfo info;
    info.scale_x = 1.0f / static_cast<float>(r);
    info.scale_y = info.scale_x;
    info.pad_x   = static_cast<float>(left);
    info.pad_y   = static_cast<float>(top);
    info.resize_ms = resize_ms;
    info.pad_ms    = pad_ms;
    return info;
}

cv::Mat bgr_to_yuv420(const cv::Mat& bgr)
{
    cv::Mat i420;
    cv::cvtColor(bgr, i420, cv::COLOR_BGR2YUV_I420);
    return i420;
}

PreprocessInfo preprocess_nv12(const cv::Mat& i420, const cv::Size& src_size,
                               size_t input_size, std::vector<uint8_t>& input_buf)
{
    const int src_w = src_size.width;
    const int src_h = src_size.height;

    const int uv_w = src_w / 2;
    const int uv_h = src_h / 2;
    const size_t y_src_bytes  = static_cast<size_t>(src_w) * src_h;
    const size_t uv_src_bytes = static_cast<size_t>(uv_w) * uv_h;

    cv::Mat y_plane(src_h, src_w, CV_8UC1, i420.data);
    cv::Mat u_plane(uv_h, uv_w, CV_8UC1, i420.data + y_src_bytes);
    cv::Mat v_plane(uv_h, uv_w, CV_8UC1, i420.data + y_src_bytes + uv_src_bytes);

    Timer resize_timer;
    resize_timer.reset();

    cv::Mat y_dst, u_dst, v_dst;
    cv::resize(y_plane, y_dst, cv::Size(IMG_WIDTH, IMG_HEIGHT), 0.0, 0.0,
               cv::INTER_LINEAR);
    cv::resize(u_plane, u_dst, cv::Size(IMG_WIDTH / 2, IMG_HEIGHT / 2), 0.0, 0.0,
               cv::INTER_LINEAR);
    cv::resize(v_plane, v_dst, cv::Size(IMG_WIDTH / 2, IMG_HEIGHT / 2), 0.0, 0.0,
               cv::INTER_LINEAR);

    const double resize_ms = resize_timer.elapsed_micro() / 1000.0;

    Timer pack_timer;
    pack_timer.reset();

    const size_t y_bytes  = static_cast<size_t>(IMG_WIDTH) * IMG_HEIGHT;
    const size_t total    = std::max(input_size, y_bytes * 2);
    input_buf.assign(total, 0);

    std::memcpy(input_buf.data(), y_dst.data, y_bytes);

    uint8_t* uv_dst = input_buf.data() + y_bytes;
    for (int row = 0; row < IMG_HEIGHT / 2; ++row) {
        const uint8_t* u = u_dst.ptr<uint8_t>(row);
        const uint8_t* v = v_dst.ptr<uint8_t>(row);
        uint8_t* d = uv_dst + static_cast<size_t>(row) * IMG_WIDTH;
        int col = 0;
        for (; col + 8 <= IMG_WIDTH / 2; col += 8) {
            const uint8x8x2_t uv = {{vld1_u8(u + col), vld1_u8(v + col)}};
            vst2_u8(d + static_cast<size_t>(col) * 2, uv);
        }
        for (; col < IMG_WIDTH / 2; ++col) {
            d[col * 2]     = u[col];
            d[col * 2 + 1] = v[col];
        }
    }

    const double pack_ms = pack_timer.elapsed_micro() / 1000.0;

    PreprocessInfo info;
    info.scale_x = static_cast<float>(src_w) / IMG_WIDTH;
    info.scale_y = static_cast<float>(src_h) / IMG_HEIGHT;
    info.pad_x   = 0.0f;
    info.pad_y   = 0.0f;
    info.resize_ms = resize_ms;
    info.pack_ms   = pack_ms;
    return info;
}

namespace {

static void bgr_to_nchw_fp16(const cv::Mat& bgr, __fp16* dst, int h, int w)
{
    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
    const float32x4_t vscale = vdupq_n_f32(1.0f / 255.0f);

    for (int y = 0; y < h; ++y) {
        const uint8_t* row = bgr.ptr<uint8_t>(y);
        __fp16* rp = dst + static_cast<size_t>(y) * w;
        __fp16* gp = dst + plane + static_cast<size_t>(y) * w;
        __fp16* bp = dst + 2 * plane + static_cast<size_t>(y) * w;

        int x = 0;
        for (; x + 8 <= w; x += 8) {
            const uint8x8x3_t px = vld3_u8(row + static_cast<size_t>(x) * 3);

            const uint16x8_t b16 = vmovl_u8(px.val[0]);
            const uint16x8_t g16 = vmovl_u8(px.val[1]);
            const uint16x8_t r16 = vmovl_u8(px.val[2]);

            const float32x4_t r_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), vscale);
            const float32x4_t r_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), vscale);
            const float32x4_t g_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), vscale);
            const float32x4_t g_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), vscale);
            const float32x4_t b_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), vscale);
            const float32x4_t b_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), vscale);

            vst1q_f16(rp + x, vcombine_f16(vcvt_f16_f32(r_lo), vcvt_f16_f32(r_hi)));
            vst1q_f16(gp + x, vcombine_f16(vcvt_f16_f32(g_lo), vcvt_f16_f32(g_hi)));
            vst1q_f16(bp + x, vcombine_f16(vcvt_f16_f32(b_lo), vcvt_f16_f32(b_hi)));
        }

        for (; x < w; ++x) {
            const uint8_t* p = row + static_cast<size_t>(x) * 3;
            rp[x] = static_cast<__fp16>(p[2] * (1.0f / 255.0f));
            gp[x] = static_cast<__fp16>(p[1] * (1.0f / 255.0f));
            bp[x] = static_cast<__fp16>(p[0] * (1.0f / 255.0f));
        }
    }
}

} // namespace

bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len)
{
    const int h = IMG_HEIGHT;
    const int w = IMG_WIDTH;

    if (bgr.rows != h || bgr.cols != w || bgr.type() != CV_8UC3) {
        fprintf(stderr, "[yolov9] unexpected preprocessed image: %dx%d type=%d\n",
                bgr.cols, bgr.rows, bgr.type());
        return false;
    }

    bool is_nchw = (attr.dorder == BSNN_TENSOR_NCHW);
    if (attr.dims_size >= 4) {
        if (attr.dims[1] == 3) {
            is_nchw = true;
        } else if (attr.dims[3] == 3) {
            is_nchw = false;
        }
    }

    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);

    if (attr.ctype == BSNN_TENSOR_RGB888 && attr.dtype == BSNN_TENSOR_UINT8) {
        input_len = plane * 3;
        input_buf.resize(input_len);
        cv::Mat rgb(h, w, CV_8UC3, input_buf.data());
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        return true;
    }

    if (attr.dtype == BSNN_TENSOR_FP16 && is_nchw) {
        input_len = plane * 3 * sizeof(__fp16);
        input_buf.resize(input_len);
        bgr_to_nchw_fp16(bgr, reinterpret_cast<__fp16*>(input_buf.data()), h, w);
        return true;
    }

    // Generic fallback: NHWC FP16 / FP32.
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    cv::Mat f32;
    rgb.convertTo(f32, CV_32F, 1.0 / 255.0);

    std::vector<cv::Mat> ch(3);
    cv::split(f32, ch);

    if (attr.dtype == BSNN_TENSOR_FP16) {
        input_len = plane * 3 * sizeof(__fp16);
        input_buf.resize(input_len);
        __fp16* dst = reinterpret_cast<__fp16*>(input_buf.data());

        std::vector<cv::Mat> h16(3);
        for (int c = 0; c < 3; ++c) {
            cv::convertFp16(ch[c], h16[c]);
        }

        for (size_t i = 0; i < plane; ++i) {
            for (int c = 0; c < 3; ++c) {
                dst[i * 3 + c] = reinterpret_cast<const __fp16*>(h16[c].data)[i];
            }
        }
        return true;
    }

    if (attr.dtype == BSNN_TENSOR_FP32) {
        input_len = plane * 3 * sizeof(float);
        input_buf.resize(input_len);
        float* dst = reinterpret_cast<float*>(input_buf.data());

        for (size_t i = 0; i < plane; ++i) {
            for (int c = 0; c < 3; ++c) {
                dst[i * 3 + c] = reinterpret_cast<const float*>(ch[c].data)[i];
            }
        }
        return true;
    }

    fprintf(stderr, "[yolov9] unsupported input dtype: %d (expected FP16)\n",
            static_cast<int>(attr.dtype));
    return false;
}

// ---------------------------------------------------------------------------
// output decode helper
// ---------------------------------------------------------------------------
cv::Mat yolov9_decode_rows(const BSNN_MODEL& model, int out_idx, int attrs_per_row)
{
    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();

    if (out_idx >= static_cast<int>(out_attrs.size())) {
        return cv::Mat();
    }

    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[out_idx]);
    if (!mem || !mem->va) {
        return cv::Mat();
    }

    const bsnn_tensor_attr& attr = out_attrs[out_idx];

    int64_t numel = 1;
    for (int i = 0; i < attr.dims_size; ++i) {
        numel *= static_cast<int64_t>(attr.dims[i]);
    }
    if (numel <= 0) {
        numel = static_cast<int64_t>(mem->size) / 2;
    }

    const int rows = static_cast<int>(numel / attrs_per_row);
    if (rows <= 0) {
        return cv::Mat();
    }

    cv::Mat raw(rows, attrs_per_row, CV_32F);

    if (attr.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int r = 0; r < rows; ++r) {
            float* dst = raw.ptr<float>(r);
            const uint16_t* p = src + static_cast<size_t>(r) * attrs_per_row;
            for (int c = 0; c < attrs_per_row; ++c) {
                dst[c] = half_to_float(p[c]);
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        std::memcpy(raw.data, mem->va,
                    static_cast<size_t>(rows) * attrs_per_row * sizeof(float));
    } else {
        return cv::Mat();
    }

    return raw;
}

// ---------------------------------------------------------------------------
// shared NMS
// ---------------------------------------------------------------------------
static float iou_of(const ObjInfo& a, const ObjInfo& b)
{
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);

    const float w = std::max(0.0f, x2 - x1);
    const float h = std::max(0.0f, y2 - y1);
    const float inter = w * h;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

void nms_boxes(std::vector<ObjInfo>& boxes, float iou_threshold)
{
    std::sort(boxes.begin(), boxes.end(),
              [](const ObjInfo& a, const ObjInfo& b) { return a.score > b.score; });

    std::vector<ObjInfo> keep;
    std::vector<bool> removed(boxes.size(), false);

    for (size_t i = 0; i < boxes.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        keep.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (removed[j]) {
                continue;
            }
            // class-aware NMS
            if (boxes[j].classId != boxes[i].classId) {
                continue;
            }
            if (iou_of(boxes[i], boxes[j]) > iou_threshold) {
                removed[j] = true;
            }
        }
    }
    boxes.swap(keep);
}

// ---------------------------------------------------------------------------
// det: [1, 84, 8400] transposed raw predictions + CPU NMS
// ---------------------------------------------------------------------------
void yolov9_det_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            float iou_threshold, std::vector<ObjInfo>& det_objs)
{
    det_objs.clear();

    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.empty()) {
        return;
    }

    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[0]);
    if (!mem || !mem->va) {
        return;
    }
    const bsnn_tensor_attr& attr = out_attrs[0];

    // Total elements and layout detection. Graph output is [1, 84, 8400]
    // (NCHW: 84 channels x 8400 anchors).
    int64_t numel = 1;
    for (int i = 0; i < attr.dims_size; ++i) {
        numel *= static_cast<int64_t>(attr.dims[i]);
    }
    const int anchors = 8400;
    const int chans   = 4 + kNumDetClasses; // 84
    if (numel < static_cast<int64_t>(anchors) * chans) {
        fprintf(stderr, "[yolov9] det output too small: %lld\n",
                static_cast<long long>(numel));
        return;
    }

    cv::Mat raw;
    if (attr.dtype == BSNN_TENSOR_FP16) {
        raw = cv::Mat(chans, anchors, CV_32F);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int c = 0; c < chans; ++c) {
            float* row = raw.ptr<float>(c);
            const uint16_t* p = src + static_cast<size_t>(c) * anchors;
            for (int a = 0; a < anchors; ++a) {
                row[a] = half_to_float(p[a]);
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        raw = cv::Mat(chans, anchors, CV_32F, mem->va);
    } else {
        fprintf(stderr, "[yolov9] det unsupported dtype %d\n", static_cast<int>(attr.dtype));
        return;
    }

    // Memory layout is channels-first [84, 8400] on every runtime checked
    // (v1.2.x and v1.5.x alike); only the reported dims *order* differs, so
    // always decode channels-first and ignore the dim permutation.
    (void)attr;

    const float img_w = static_cast<float>(orig_size.width);
    const float img_h = static_cast<float>(orig_size.height);
    const float scale_x = (geom.scale_x > 0.0f) ? geom.scale_x : 1.0f;
    const float scale_y = (geom.scale_y > 0.0f) ? geom.scale_y : 1.0f;
    const float pad_x = geom.pad_x;
    const float pad_y = geom.pad_y;

    // Score-first gate: read class scores (rows 4..83) and threshold before box.
    const float* cls_base = reinterpret_cast<const float*>(raw.ptr<float>(4));

    std::vector<ObjInfo> cands;
    cands.reserve(256);

    for (int a = 0; a < anchors; ++a) {
        const float* scores = cls_base + static_cast<size_t>(a);
        int best_cls = 0;
        float best_score = scores[0];
        for (int c = 1; c < kNumDetClasses; ++c) {
            const float s = scores[static_cast<size_t>(c) * anchors];
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        if (!(best_score >= conf_threshold)) {
            continue;
        }

        const float* box = raw.ptr<float>(0) + a;
        const float cx = box[0];
        const float cy = box[static_cast<size_t>(1) * anchors];
        const float w  = box[static_cast<size_t>(2) * anchors];
        const float h  = box[static_cast<size_t>(3) * anchors];

        float x1 = (cx - w * 0.5f - pad_x) * scale_x;
        float y1 = (cy - h * 0.5f - pad_y) * scale_y;
        float x2 = (cx + w * 0.5f - pad_x) * scale_x;
        float y2 = (cy + h * 0.5f - pad_y) * scale_y;

        x1 = clipf(x1, 0.0f, img_w - 1.0f);
        y1 = clipf(y1, 0.0f, img_h - 1.0f);
        x2 = clipf(x2, 0.0f, img_w - 1.0f);
        y2 = clipf(y2, 0.0f, img_h - 1.0f);

        if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) {
            continue;
        }

        ObjInfo obj;
        obj.classId = best_cls;
        obj.score   = best_score;
        obj.x1 = x1;
        obj.y1 = y1;
        obj.x2 = x2;
        obj.y2 = y2;
        obj.area = (x2 - x1) * (y2 - y1);
        cands.push_back(obj);
    }

    nms_boxes(cands, iou_threshold);
    det_objs = std::move(cands);
}

// ---------------------------------------------------------------------------
// seg: output0 [1, 116, 8400] (4 box + 80 cls + 32 coefs) + proto [1,32,160,160]
// ---------------------------------------------------------------------------
void yolov9_seg_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            float iou_threshold,
                            std::vector<ObjInfo>& det_objs,
                            std::vector<cv::Mat>& masks)
{
    det_objs.clear();
    masks.clear();

    const int chans = 4 + YOLOV9_NUM_CLASSES + YOLOV9_SEG_COEFS;  // 116
    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.empty()) {
        return;
    }

    // decode output0 as [chans, YOLOV9_ANCHORS] and keep per-anchor coefs
    const bsnn_memory* mem0 = reinterpret_cast<const bsnn_memory*>(outputs[0]);
    if (!mem0 || !mem0->va) {
        return;
    }
    const bsnn_tensor_attr& attr0 = out_attrs[0];
    cv::Mat raw(chans, YOLOV9_ANCHORS, CV_32F);
    if (attr0.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem0->va);
        for (int c = 0; c < chans; ++c) {
            float* row = raw.ptr<float>(c);
            const uint16_t* p = src + static_cast<size_t>(c) * YOLOV9_ANCHORS;
            for (int a = 0; a < YOLOV9_ANCHORS; ++a) {
                row[a] = half_to_float(p[a]);
            }
        }
    } else if (attr0.dtype == BSNN_TENSOR_FP32) {
        std::memcpy(raw.data, mem0->va,
                    static_cast<size_t>(chans) * YOLOV9_ANCHORS * sizeof(float));
    } else {
        return;
    }

    const float img_w = static_cast<float>(orig_size.width);
    const float img_h = static_cast<float>(orig_size.height);
    const float scale_x = (geom.scale_x > 0.0f) ? geom.scale_x : 1.0f;
    const float scale_y = (geom.scale_y > 0.0f) ? geom.scale_y : 1.0f;
    const float pad_x = geom.pad_x;
    const float pad_y = geom.pad_y;

    // per-anchor threshold (class cols 4..83), keep (obj, coef vector) pairs
    struct SegCand { ObjInfo obj; float coefs[YOLOV9_SEG_COEFS]; };
    std::vector<SegCand> cands;

    for (int a = 0; a < YOLOV9_ANCHORS; ++a) {
        int best_cls = 0;
        float best_score = raw.ptr<float>(4)[a];
        for (int c = 5; c < 4 + YOLOV9_NUM_CLASSES; ++c) {
            const float s = raw.ptr<float>(c)[a];
            if (s > best_score) {
                best_score = s;
                best_cls = c - 4;
            }
        }
        if (!(best_score >= conf_threshold)) {
            continue;
        }

        const float cx = raw.ptr<float>(0)[a];
        const float cy = raw.ptr<float>(1)[a];
        const float w  = raw.ptr<float>(2)[a];
        const float h  = raw.ptr<float>(3)[a];

        float x1 = (cx - w * 0.5f - pad_x) * scale_x;
        float y1 = (cy - h * 0.5f - pad_y) * scale_y;
        float x2 = (cx + w * 0.5f - pad_x) * scale_x;
        float y2 = (cy + h * 0.5f - pad_y) * scale_y;
        x1 = clipf(x1, 0.0f, img_w - 1.0f);
        y1 = clipf(y1, 0.0f, img_h - 1.0f);
        x2 = clipf(x2, 0.0f, img_w - 1.0f);
        y2 = clipf(y2, 0.0f, img_h - 1.0f);
        if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) {
            continue;
        }

        SegCand sc;
        sc.obj.classId = best_cls;
        sc.obj.score   = best_score;
        sc.obj.x1 = x1;
        sc.obj.y1 = y1;
        sc.obj.x2 = x2;
        sc.obj.y2 = y2;
        sc.obj.area = (x2 - x1) * (y2 - y1);
        for (int c = 0; c < YOLOV9_SEG_COEFS; ++c) {
            sc.coefs[c] = raw.ptr<float>(4 + YOLOV9_NUM_CLASSES + c)[a];
        }
        cands.push_back(sc);
    }

    // NMS on the object boxes only; coefs ride along (SegCand is the twin)
    std::vector<ObjInfo> boxes_only;
    boxes_only.reserve(cands.size());
    for (const auto& sc : cands) {
        boxes_only.push_back(sc.obj);
    }
    nms_boxes(boxes_only, iou_threshold);
    // rebuild the survivor list in the NMS order (score desc, unique boxes)
    std::vector<SegCand> kept;
    kept.reserve(boxes_only.size());
    std::vector<bool> used(cands.size(), false);
    for (const auto& bo : boxes_only) {
        for (size_t i = 0; i < cands.size(); ++i) {
            if (used[i]) {
                continue;
            }
            const ObjInfo& o = cands[i].obj;
            if (o.score == bo.score && o.classId == bo.classId &&
                std::fabs(o.x1 - bo.x1) < 1e-3f &&
                std::fabs(o.y1 - bo.y1) < 1e-3f) {
                used[i] = true;
                kept.push_back(cands[i]);
                break;
            }
        }
    }

    // proto: FP16 [1, 32, 160, 160]
    if (out_attrs.size() < 2) {
        return;
    }
    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[1]);
    const bsnn_tensor_attr& pattr = out_attrs[1];
    if (!mem || !mem->va) {
        return;
    }

    const int proto_c = YOLOV9_SEG_COEFS;
    int proto_h = 160, proto_w = 160;
    if (pattr.dims_size >= 4) {
        // NCHW reports [1,32,160,160]; the v1.2.x runtime reports the reversed
        // [160,160,32,1] — H,W sit on the opposite side of the 32-channel dim.
        if (pattr.dims[1] == YOLOV9_SEG_COEFS) {
            proto_h = pattr.dims[2];
            proto_w = pattr.dims[3];
        } else {
            proto_h = pattr.dims[0];
            proto_w = pattr.dims[1];
        }
    }
    const size_t proto_plane = static_cast<size_t>(proto_h) * proto_w;

    cv::Mat proto(proto_c, proto_h * proto_w, CV_32F);
    if (pattr.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int c = 0; c < proto_c; ++c) {
            float* row = proto.ptr<float>(c);
            const uint16_t* p = src + static_cast<size_t>(c) * proto_plane;
            for (size_t i = 0; i < proto_plane; ++i) {
                row[i] = half_to_float(p[i]);
            }
        }
    } else {
        std::memcpy(proto.data, mem->va,
                    proto_c * proto_plane * sizeof(float));
    }

    // model-space mask resolution
    const float scale_m = (geom.scale_x > 0.0f) ? 1.0f / geom.scale_x : 1.0f;

    for (const SegCand& sc : kept) {
        const ObjInfo& obj = sc.obj;

        cv::Mat m(1, proto_c, CV_32F);
        for (int c = 0; c < proto_c; ++c) {
            m.at<float>(0, c) = sc.coefs[c];
        }

        cv::Mat mask = m * proto; // [1, proto_plane]
        cv::Mat mh(proto_h, proto_w, CV_32F, mask.ptr<float>(0));
        cv::Mat sigmoid_mh;
        cv::exp(-mh, sigmoid_mh);
        sigmoid_mh = 1.0f / (1.0f + sigmoid_mh);

        // crop to the box, in model space
        const float mx1 = (obj.x1 * scale_m) + geom.pad_x;
        const float my1 = (obj.y1 * scale_m) + geom.pad_y;
        const float mx2 = (obj.x2 * scale_m) + geom.pad_x;
        const float my2 = (obj.y2 * scale_m) + geom.pad_y;

        int cx1 = std::max(0, static_cast<int>(std::floor(mx1 * proto_w / IMG_WIDTH)));
        int cy1 = std::max(0, static_cast<int>(std::floor(my1 * proto_h / IMG_HEIGHT)));
        int cx2 = std::min(proto_w, static_cast<int>(std::ceil(mx2 * proto_w / IMG_WIDTH)));
        int cy2 = std::min(proto_h, static_cast<int>(std::ceil(my2 * proto_h / IMG_HEIGHT)));
        if (cx2 - cx1 < 1 || cy2 - cy1 < 1) {
            continue;
        }

        cv::Mat crop = sigmoid_mh(cv::Rect(cx1, cy1, cx2 - cx1, cy2 - cy1)).clone();
        cv::resize(crop, crop,
                   cv::Size(static_cast<int>(std::lround(obj.x2 - obj.x1)),
                            static_cast<int>(std::lround(obj.y2 - obj.y1))),
                   0.0, 0.0, cv::INTER_LINEAR);

        masks.push_back(crop);
        det_objs.push_back(obj);
    }
}

// ---------------------------------------------------------------------------
// pose: output0 [1, 56, 8400] = 4 box + 1 conf + 17x3 kpt
// ---------------------------------------------------------------------------
void yolov9_pose_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                             const cv::Size& orig_size, float conf_threshold,
                             float iou_threshold,
                             std::vector<ObjInfo>& det_objs,
                             std::vector<std::vector<cv::Point2f>>& keypoints)
{
    det_objs.clear();
    keypoints.clear();

    const int chans = 4 + 1 + YOLOV9_NUM_KPTS * 3;  // 56
    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.empty()) {
        return;
    }
    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[0]);
    if (!mem || !mem->va) {
        return;
    }
    const bsnn_tensor_attr& attr = out_attrs[0];
    cv::Mat raw(chans, YOLOV9_ANCHORS, CV_32F);
    if (attr.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int c = 0; c < chans; ++c) {
            float* row = raw.ptr<float>(c);
            const uint16_t* p = src + static_cast<size_t>(c) * YOLOV9_ANCHORS;
            for (int a = 0; a < YOLOV9_ANCHORS; ++a) {
                row[a] = half_to_float(p[a]);
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        std::memcpy(raw.data, mem->va,
                    static_cast<size_t>(chans) * YOLOV9_ANCHORS * sizeof(float));
    } else {
        return;
    }

    const float img_w = static_cast<float>(orig_size.width);
    const float img_h = static_cast<float>(orig_size.height);
    const float scale_x = (geom.scale_x > 0.0f) ? geom.scale_x : 1.0f;
    const float scale_y = (geom.scale_y > 0.0f) ? geom.scale_y : 1.0f;
    const float pad_x = geom.pad_x;
    const float pad_y = geom.pad_y;

    // single conf in col 4; keep (obj, kpts) pairs per anchor
    struct PoseCand { ObjInfo obj; cv::Point2f kpts[YOLOV9_NUM_KPTS]; };
    std::vector<PoseCand> cands;

    for (int a = 0; a < YOLOV9_ANCHORS; ++a) {
        const float score = raw.ptr<float>(4)[a];
        if (!(score >= conf_threshold)) {
            continue;
        }
        const float cx = raw.ptr<float>(0)[a];
        const float cy = raw.ptr<float>(1)[a];
        const float w  = raw.ptr<float>(2)[a];
        const float h  = raw.ptr<float>(3)[a];

        float x1 = (cx - w * 0.5f - pad_x) * scale_x;
        float y1 = (cy - h * 0.5f - pad_y) * scale_y;
        float x2 = (cx + w * 0.5f - pad_x) * scale_x;
        float y2 = (cy + h * 0.5f - pad_y) * scale_y;
        x1 = clipf(x1, 0.0f, img_w - 1.0f);
        y1 = clipf(y1, 0.0f, img_h - 1.0f);
        x2 = clipf(x2, 0.0f, img_w - 1.0f);
        y2 = clipf(y2, 0.0f, img_h - 1.0f);
        if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) {
            continue;
        }

        PoseCand pc;
        pc.obj.classId = 0;
        pc.obj.score   = score;
        pc.obj.x1 = x1;
        pc.obj.y1 = y1;
        pc.obj.x2 = x2;
        pc.obj.y2 = y2;
        pc.obj.area = (x2 - x1) * (y2 - y1);
        for (int k = 0; k < YOLOV9_NUM_KPTS; ++k) {
            const float kx = (raw.ptr<float>(5 + k * 3 + 0)[a] - pad_x) * scale_x;
            const float ky = (raw.ptr<float>(5 + k * 3 + 1)[a] - pad_y) * scale_y;
            pc.kpts[k] = cv::Point2f(clipf(kx, 0.0f, img_w - 1.0f),
                                     clipf(ky, 0.0f, img_h - 1.0f));
        }
        cands.push_back(pc);
    }

    std::vector<ObjInfo> boxes_only;
    boxes_only.reserve(cands.size());
    for (const auto& pc : cands) {
        boxes_only.push_back(pc.obj);
    }
    nms_boxes(boxes_only, iou_threshold);
    std::vector<PoseCand> kept;
    std::vector<bool> used(cands.size(), false);
    for (const auto& bo : boxes_only) {
        for (size_t i = 0; i < cands.size(); ++i) {
            if (used[i]) {
                continue;
            }
            const ObjInfo& o = cands[i].obj;
            if (o.score == bo.score && std::fabs(o.x1 - bo.x1) < 1e-3f &&
                std::fabs(o.y1 - bo.y1) < 1e-3f) {
                used[i] = true;
                kept.push_back(cands[i]);
                break;
            }
        }
    }

    for (const PoseCand& pc : kept) {
        std::vector<cv::Point2f> kpts(pc.kpts, pc.kpts + YOLOV9_NUM_KPTS);
        det_objs.push_back(pc.obj);
        keypoints.push_back(std::move(kpts));
    }
}

// ---------------------------------------------------------------------------
// obb: output0 [1, 20, 8400] = 4 box(cx,cy,w,h) + 1 angle(rad) + 15 DOTA cls
// ---------------------------------------------------------------------------
void yolov9_obb_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            std::vector<ObjInfo>& det_objs,
                            std::vector<float>& angles)
{
    det_objs.clear();
    angles.clear();

    const int chans = 4 + 1 + YOLOV9_NUM_DOTA;  // 20
    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.empty()) {
        return;
    }
    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[0]);
    if (!mem || !mem->va) {
        return;
    }
    const bsnn_tensor_attr& attr = out_attrs[0];
    cv::Mat raw(chans, YOLOV9_ANCHORS, CV_32F);
    if (attr.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int c = 0; c < chans; ++c) {
            float* row = raw.ptr<float>(c);
            const uint16_t* p = src + static_cast<size_t>(c) * YOLOV9_ANCHORS;
            for (int a = 0; a < YOLOV9_ANCHORS; ++a) {
                row[a] = half_to_float(p[a]);
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        std::memcpy(raw.data, mem->va,
                    static_cast<size_t>(chans) * YOLOV9_ANCHORS * sizeof(float));
    } else {
        return;
    }

    const float img_w = static_cast<float>(orig_size.width);
    const float img_h = static_cast<float>(orig_size.height);
    const float scale_x = (geom.scale_x > 0.0f) ? geom.scale_x : 1.0f;
    const float scale_y = (geom.scale_y > 0.0f) ? geom.scale_y : 1.0f;
    const float pad_x = geom.pad_x;
    const float pad_y = geom.pad_y;

    // raw row = 4 box (cx,cy,w,h) + 15 DOTA cls (cols 4..18) + 1 angle rad
    // (col 19) — cls block comes before the angle, unlike seg's coef tail.
    struct ObbCand { ObjInfo obj; float angle; };
    std::vector<ObbCand> cands;

    for (int a = 0; a < YOLOV9_ANCHORS; ++a) {
        int best_cls = 0;
        float best_score = raw.ptr<float>(4)[a];
        for (int c = 5; c < 4 + YOLOV9_NUM_DOTA; ++c) {
            const float s = raw.ptr<float>(c)[a];
            if (s > best_score) {
                best_score = s;
                best_cls = c - 4;
            }
        }
        if (!(best_score >= conf_threshold)) {
            continue;
        }

        const float cx = (raw.ptr<float>(0)[a] - pad_x) * scale_x;
        const float cy = (raw.ptr<float>(1)[a] - pad_y) * scale_y;
        const float w  = raw.ptr<float>(2)[a] * scale_x;
        const float h  = raw.ptr<float>(3)[a] * scale_y;
        const float ang = raw.ptr<float>(4 + YOLOV9_NUM_DOTA)[a];

        ObjInfo obj;
        obj.classId = best_cls;
        obj.score   = best_score;
        obj.x1 = clipf(cx - w * 0.5f, 0.0f, img_w - 1.0f);
        obj.y1 = clipf(cy - h * 0.5f, 0.0f, img_h - 1.0f);
        obj.x2 = clipf(cx + w * 0.5f, 0.0f, img_w - 1.0f);
        obj.y2 = clipf(cy + h * 0.5f, 0.0f, img_h - 1.0f);
        obj.area = w * h;
        cands.push_back({obj, ang});
    }

    // axis-aligned NMS on the enclosing boxes (class-aware), like det
    std::vector<ObjInfo> boxes_only;
    boxes_only.reserve(cands.size());
    for (const auto& c : cands) {
        boxes_only.push_back(c.obj);
    }
    nms_boxes(boxes_only, NMS_THRESHOLD);

    std::vector<bool> used(cands.size(), false);
    for (const auto& bo : boxes_only) {
        for (size_t i = 0; i < cands.size(); ++i) {
            if (used[i]) {
                continue;
            }
            const ObjInfo& o = cands[i].obj;
            if (o.score == bo.score && o.classId == bo.classId &&
                std::fabs(o.x1 - bo.x1) < 1e-3f &&
                std::fabs(o.y1 - bo.y1) < 1e-3f) {
                used[i] = true;
                det_objs.push_back(o);
                angles.push_back(cands[i].angle);
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cls: output0 [1,1000] logits -> softmax + top5
// ---------------------------------------------------------------------------
bool yolov9_cls_postprocess(const BSNN_MODEL& model, int& class_id, float& score,
                            std::vector<std::pair<int, float>>& top5)
{
    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.empty() || outputs.empty()) {
        return false;
    }

    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[0]);
    if (!mem || !mem->va) {
        return false;
    }
    const bsnn_tensor_attr& attr = out_attrs[0];

    static std::vector<float> logits(kNumClsClasses);
    if (attr.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int i = 0; i < kNumClsClasses; ++i) {
            logits[i] = half_to_float(src[i]);
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        const float* src = reinterpret_cast<const float*>(mem->va);
        for (int i = 0; i < kNumClsClasses; ++i) {
            logits[i] = src[i];
        }
    } else {
        return false;
    }

    // The exported cls ONNX already ends with a Softmax (ultralytics default),
    // so the tensor normally is a probability vector; only raw logits need the
    // softmax here. Detect by range + sum instead of assuming one convention.
    static std::vector<float> probs(kNumClsClasses);
    float vmin = logits[0];
    float vmax = logits[0];
    double vsum = 0.0;
    for (int i = 0; i < kNumClsClasses; ++i) {
        vmin = std::min(vmin, logits[i]);
        vmax = std::max(vmax, logits[i]);
        vsum += logits[i];
    }
    const bool already_prob = (vmin >= -1e-4f) && (vmax <= 1.0f + 1e-4f) &&
                              (std::fabs(vsum - 1.0) <= 0.05);
    if (already_prob) {
        for (int i = 0; i < kNumClsClasses; ++i) {
            probs[i] = std::max(logits[i], 0.0f);
        }
    } else {
        double sum = 0.0;
        for (int i = 0; i < kNumClsClasses; ++i) {
            probs[i] = static_cast<float>(std::exp(static_cast<double>(logits[i] - vmax)));
            sum += probs[i];
        }
        for (int i = 0; i < kNumClsClasses; ++i) {
            probs[i] = static_cast<float>(probs[i] / sum);
        }
    }

    // top5
    std::vector<std::pair<float, int>> pairs(kNumClsClasses);
    for (int i = 0; i < kNumClsClasses; ++i) {
        pairs[i] = {probs[i], i};
    }
    std::partial_sort(pairs.begin(), pairs.begin() + 5, pairs.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first;
                      });

    top5.clear();
    for (int i = 0; i < 5; ++i) {
        top5.emplace_back(pairs[i].second, pairs[i].first);
    }
    class_id = pairs[0].second;
    score    = pairs[0].first;
    return true;
}

// ---------------------------------------------------------------------------
// drawing
// ---------------------------------------------------------------------------
std::string class_name(int class_id)
{
    if (class_id >= 0 && class_id < kNumDetClasses) {
        return coco_classes[class_id + 1]; // skip "__background__"
    }
    return std::to_string(class_id);
}

std::string dota_name(int class_id)
{
    static const char* kDotaNames[YOLOV9_NUM_DOTA] = {
        "plane",          "ship",            "storage tank",
        "baseball diamond", "tennis court",  "basketball court",
        "ground track field", "harbor",      "bridge",
        "large vehicle",  "small vehicle",   "helicopter",
        "roundabout",     "soccer ball field", "swimming pool",
    };
    if (class_id >= 0 && class_id < YOLOV9_NUM_DOTA) {
        return kDotaNames[class_id];
    }
    return std::to_string(class_id);
}

void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result)
{
    const int thickness =
        std::max(1, static_cast<int>(std::lround(std::min(img.rows, img.cols) / 400.0)));
    const double font_scale = 0.55;

    for (const auto& obj : result) {
        const cv::Scalar color = class_color(obj.classId);

        int x1 = static_cast<int>(std::lround(obj.x1));
        int y1 = static_cast<int>(std::lround(obj.y1));
        int x2 = static_cast<int>(std::lround(obj.x2));
        int y2 = static_cast<int>(std::lround(obj.y2));

        x1 = std::min(std::max(x1, 0), img.cols - 1);
        x2 = std::min(std::max(x2, 0), img.cols - 1);
        y1 = std::min(std::max(y1, 0), img.rows - 1);
        y2 = std::min(std::max(y2, 0), img.rows - 1);

        cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, thickness,
                      cv::LINE_AA);

        char label[128];
        std::snprintf(label, sizeof(label), "%s %.2f", class_name(obj.classId).c_str(),
                      static_cast<double>(obj.score));

        int base = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                            font_scale, 1, &base);
        const int ty = (y1 - ts.height - 4 > 0) ? (y1 - ts.height - 4)
                                                : (y1 + ts.height + 4);

        cv::rectangle(img, cv::Point(x1, ty - ts.height - 4),
                      cv::Point(x1 + ts.width + 6, ty + base), color, cv::FILLED);
        cv::putText(img, label, cv::Point(x1 + 3, ty - 2), cv::FONT_HERSHEY_SIMPLEX,
                    font_scale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}

// cls: print the top-5 in the top-right corner of the output image.
void draw_cls_top5(cv::Mat& img, const std::vector<std::pair<int, float>>& top5)
{
    const double font_scale = 0.45;
    const int thickness = 1;
    const int pad = 4;
    const int line_gap = 2;

    // find the widest line so the panel fits
    int max_w = 0, base = 0, line_h = 0;
    char texts[5][96];
    int n = 0;
    for (const auto& pr : top5) {
        if (n >= 5) break;
        std::snprintf(texts[n], sizeof(texts[n]), "%s %.4f",
                      imagenet_name(pr.first).c_str(),
                      static_cast<double>(pr.second));
        const cv::Size ts = cv::getTextSize(texts[n], cv::FONT_HERSHEY_SIMPLEX,
                                            font_scale, thickness, &base);
        max_w = std::max(max_w, ts.width);
        line_h = std::max(line_h, ts.height + base);
        ++n;
    }
    if (n == 0) return;

    // panel anchored at the top-right corner
    const int panel_w = max_w + 2 * pad;
    const int panel_h = n * line_h + (n - 1) * line_gap + 2 * pad;
    const int x1 = std::max(0, img.cols - panel_w - pad);
    const int y1 = pad;

    cv::rectangle(img, cv::Point(x1, y1),
                  cv::Point(x1 + panel_w, y1 + panel_h),
                  cv::Scalar(0, 0, 0), cv::FILLED);

    int y = y1 + pad;
    for (int i = 0; i < n; ++i) {
        cv::putText(img, texts[i], cv::Point(x1 + pad, y + line_h - base - 2),
                    cv::FONT_HERSHEY_SIMPLEX, font_scale,
                    cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
        y += line_h + line_gap;
    }
}

void draw_masks(cv::Mat& img, const std::vector<ObjInfo>& objs,
                const std::vector<cv::Mat>& masks)
{
    const size_t n = std::min(objs.size(), masks.size());
    for (size_t i = 0; i < n; ++i) {
        const int x = static_cast<int>(std::lround(objs[i].x1));
        const int y = static_cast<int>(std::lround(objs[i].y1));
        const cv::Scalar color = class_color(objs[i].classId);

        // binary mask cropped to its box, pasted at 50% alpha over the image
        cv::Mat bin;
        cv::threshold(masks[i], bin, MASK_THRESHOLD, 255.0, cv::THRESH_BINARY);
        bin.convertTo(bin, CV_8U);

        // mask window = box intersected with the image (box may stick out)
        const int rx = std::min(std::max(x, 0), img.cols - 1);
        const int ry = std::min(std::max(y, 0), img.rows - 1);
        const int rw = std::min(bin.cols, img.cols - rx);
        const int rh = std::min(bin.rows, img.rows - ry);
        if (rw <= 0 || rh <= 0) {
            continue;
        }

        cv::Mat roi = img(cv::Rect(rx, ry, rw, rh));
        cv::Mat mroi = bin(cv::Rect(0, 0, rw, rh));
        cv::Mat croi(rh, rw, CV_8UC3, color);

        // blend = 0.5*roi + 0.5*color, written only where the mask is set
        cv::Mat half_roi, half_color;
        roi.convertTo(half_roi, CV_16SC3, 0.5);
        croi.convertTo(half_color, CV_16SC3, 0.5);
        cv::Mat blend;
        cv::add(half_roi, half_color, blend, cv::noArray(), CV_8UC3);
        blend.copyTo(roi, mroi);
    }
}

void draw_keypoints(cv::Mat& img, const std::vector<ObjInfo>& objs,
                    const std::vector<std::vector<cv::Point2f>>& keypoints)
{
    const size_t n = std::min(objs.size(), keypoints.size());
    for (size_t i = 0; i < n; ++i) {
        const cv::Scalar color = class_color(objs[i].classId);

        for (const auto& k : keypoints[i]) {
            cv::circle(img, k, 3, color, -1, cv::LINE_AA);
        }
        for (const auto& seg : kSkeleton) {
            cv::line(img, keypoints[i][seg[0]], keypoints[i][seg[1]], color, 1,
                     cv::LINE_AA);
        }
    }
}

void draw_obb(cv::Mat& img, const std::vector<ObjInfo>& objs,
              const std::vector<float>& angles)
{
    const size_t n = std::min(objs.size(), angles.size());
    for (size_t i = 0; i < n; ++i) {
        const cv::Scalar color = class_color(objs[i].classId);

        const float cx = (objs[i].x1 + objs[i].x2) * 0.5f;
        const float cy = (objs[i].y1 + objs[i].y2) * 0.5f;
        const float w  = objs[i].x2 - objs[i].x1;
        const float h  = objs[i].y2 - objs[i].y1;

        cv::Point2f center(cx, cy);
        cv::Size2f size(w, h);
        cv::RotatedRect rrect(center, size, angles[i] * 180.0f / static_cast<float>(CV_PI));
        cv::Point2f pts[4];
        rrect.points(pts);
        for (int e = 0; e < 4; ++e) {
            cv::line(img, pts[e], pts[(e + 1) % 4], color, 2, cv::LINE_AA);
        }

        char label[128];
        std::snprintf(label, sizeof(label), "%s %.2f", dota_name(objs[i].classId).c_str(),
                      static_cast<double>(objs[i].score));
        cv::putText(img, label, cv::Point(static_cast<int>(cx) - 20,
                                          static_cast<int>(cy)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
    }
}
