#ifndef __BSNN_MODEL_LOAD__
#define __BSNN_MODEL_LOAD__

#include <chrono>
#include <iostream>
#include <thread>
#include <vector>
#include <cstring>
#include <filesystem>
#include <limits>
#include "bsnn.h"

// Thin C++ wrapper around the BSNN runtime.
//
// A2000 runtime >= 0.13 returns a *shared* bsnn_memory descriptor from
// bsnn_acquire_cpu_memory(): acquiring another tensor overwrites the descriptor
// fields (va/size). Therefore handles must be copied by value right after the
// acquire call and must not be cached across acquires.
class BSNN_MODEL
{
public:
    BSNN_MODEL(const std::string& model_dir, uint32_t batch_size = 1)
        : model_dir_(model_dir), batch_size_(batch_size)
    {
        InitModel(model_dir_, batch_size_);
    }

    ~BSNN_MODEL()
    {
        ReleaseModel();
    }

    BSNN_MODEL(const BSNN_MODEL&) = delete;
    BSNN_MODEL& operator=(const BSNN_MODEL&) = delete;
    BSNN_MODEL(BSNN_MODEL&&) = delete;
    BSNN_MODEL& operator=(BSNN_MODEL&&) = delete;

    void InitModel(const std::string& model_dir, uint32_t batch_size)
    {
        ReleaseModel();

        std::string meta_file;

        if (std::filesystem::is_regular_file(model_dir)) {
            meta_file = model_dir;
        } else {
            try {
                for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
                    if (entry.path().extension() == ".meta" || entry.path().filename() == "metadata.bin") {
                        meta_file = entry.path().string();
                        break;
                    }
                }
            } catch (const std::exception& e) {
                printf("Warning: failed to iterate model dir: %s (%s)\n", model_dir.c_str(), e.what());
                model_init_succ_ = false;
                return;
            }
        }

        if (meta_file.empty()) {
            printf("Warning: No .meta or metadata.bin file found in: %s\n", model_dir.c_str());
            model_init_succ_ = false;
            return;
        }

        if (bsnn_init(&ctx_, meta_file.c_str(), BSNN_FLAG_DEFAULT, 0, 0) != BSNN_SUCCESS) {
            printf("bsnn: init failed!\n");
            model_init_succ_ = false;
            return;
        }

        bsnn_sdk_version version{};
        bsnn_query(ctx_, BSNN_QUERY_SDK_VERSION, &version, sizeof(bsnn_sdk_version));
        printf("bsnn: u-space version: %s\n", version.so_version);
        printf("bsnn: k-space version: %s\n", version.ko_version);

        int inp_nums = 0;
        int out_nums = 0;

        if (bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS,  &inp_nums, sizeof(int)) != BSNN_SUCCESS ||
            bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &out_nums, sizeof(int)) != BSNN_SUCCESS) {
            printf("bsnn: query input/output num failed!\n");
            ReleaseModel();
            return;
        }

        if (inp_nums <= 0 || out_nums <= 0) {
            printf("bsnn: invalid tensor nums: inp=%d out=%d\n", inp_nums, out_nums);
            ReleaseModel();
            return;
        }

        // Query DAG count for one-model-multi-DAG support (v0.9.23+).
        dag_count_ = 1;
        bsnn_query(ctx_, BSNN_QUERY_TASK_COUNT, &dag_count_, sizeof(int));

        batch_size_ = batch_size > 0 ? batch_size : 1;

        input_attrs_.resize(inp_nums);
        output_attrs_.resize(out_nums);
        if (bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR,  input_attrs_.data(),
                       sizeof(bsnn_tensor_attr) * inp_nums) != BSNN_SUCCESS ||
            bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, output_attrs_.data(),
                       sizeof(bsnn_tensor_attr) * out_nums) != BSNN_SUCCESS) {
            printf("bsnn: query tensor attrs failed!\n");
            ReleaseModel();
            return;
        }

        // In v0.9.23 the dataunit must be obtained before acquiring CPU memory,
        // because bsnn_acquire_cpu_memory binds memory directly to the dataunit.
        current_dataunit_ = bsnn_get_dataunit(ctx_);
        if (!current_dataunit_) {
            printf("bsnn: failed to get dataunit!\n");
            ReleaseModel();
            return;
        }

        // Allocate CPU-side tensors tied to the dataunit.
        // Memory lifecycle is managed by the context — do NOT call bsnn_mem_destroy on these.
        inputs_.resize(inp_nums, nullptr);
        input_mem_copies_.resize(inp_nums);
        for (int i = 0; i < inp_nums; ++i) {
            BSNN_MEM mem = bsnn_acquire_cpu_memory(ctx_, current_dataunit_, &input_attrs_[i], true);
            if (!mem) {
                printf("bsnn: acquire cpu memory failed for input[%d]\n", i);
                ReleaseModel();
                return;
            }
            input_mem_copies_[i] = *mem;
            inputs_[i] = &input_mem_copies_[i];
        }

        outputs_.resize(out_nums, nullptr);
        output_mem_copies_.resize(out_nums);
        for (int i = 0; i < out_nums; ++i) {
            BSNN_MEM mem = bsnn_acquire_cpu_memory(ctx_, current_dataunit_, &output_attrs_[i], true);
            if (!mem) {
                printf("bsnn: acquire cpu memory failed for output[%d]\n", i);
                ReleaseModel();
                return;
            }
            output_mem_copies_[i] = *mem;
            outputs_[i] = &output_mem_copies_[i];
        }

        infer_.non_block  = 0;
        infer_.timeout_ms = 10000;
        infer_.dataunit   = current_dataunit_;

        model_init_succ_ = true;
        printf("bsnn: init done! inp=%d out=%d dag_count=%d\n", inp_nums, out_nums, dag_count_);
    }

    void ReleaseModel()
    {
        if (ctx_ != nullptr) {
            if (current_dataunit_) {
                bsnn_put_dataunit(ctx_, current_dataunit_);
                current_dataunit_ = nullptr;
            }
            // inputs_/outputs_ obtained via bsnn_acquire_cpu_memory are owned by the
            // context — releasing them via bsnn_deinit is sufficient.
            bsnn_deinit(ctx_);
            ctx_ = nullptr;
        }

        inputs_.clear();
        outputs_.clear();
        input_mem_copies_.clear();
        output_mem_copies_.clear();
        input_attrs_.clear();
        output_attrs_.clear();
        dag_count_ = 1;
        model_init_succ_ = false;
    }

    bool Run(const std::vector<uint8_t*>& input_data, const std::vector<size_t>& input_sizes)
    {
        if (!model_init_succ_) {
            return false;
        }

        if (input_data.size() != input_sizes.size()) {
            printf("bsnn: input pointer count(%zu) != size count(%zu)!\n",
                   input_data.size(), input_sizes.size());
            return false;
        }

        if (input_data.size() != inputs_.size()) {
            printf("bsnn: expected %zu input tensors but got %zu!\n",
                   inputs_.size(), input_data.size());
            return false;
        }

        // Re-acquire and fill each input tensor. The acquire call returns a shared
        // descriptor, so the copy must happen immediately (before acquiring the next
        // tensor).
        for (size_t i = 0; i < inputs_.size(); ++i) {
            if (!input_data[i]) {
                printf("bsnn: null input at index %zu!\n", i);
                return false;
            }
            BSNN_MEM mem = bsnn_acquire_cpu_memory(ctx_, current_dataunit_,
                                                   &input_attrs_[i], true);
            if (!mem || !mem->va) {
                printf("bsnn: acquire input memory failed at index %zu!\n", i);
                return false;
            }
            if (input_sizes[i] > static_cast<size_t>(mem->size)) {
                printf("bsnn: input size overflow at index %zu (size=%zu, cap=%zu)!\n",
                       i, input_sizes[i], static_cast<size_t>(mem->size));
                return false;
            }
            std::memcpy(mem->va, input_data[i], input_sizes[i]);
            input_mem_copies_[i] = *mem;
            inputs_[i] = &input_mem_copies_[i];
        }

        // Preprocess: register each input tensor then trigger all transfers.
        for (int i = 0; i < (int)input_attrs_.size(); ++i) {
            if (bsnn_preprocess_enqueue(ctx_, &input_attrs_[i]) != BSNN_SUCCESS) {
                printf("bsnn: preprocess_enqueue failed for input[%d]!\n", i);
                return false;
            }
        }
        if (bsnn_preprocess_execute(ctx_, current_dataunit_) != BSNN_SUCCESS) {
            printf("bsnn: preprocess_execute failed!\n");
            return false;
        }

        // Inference: iterate over all DAG tasks.
        auto start_time = std::chrono::high_resolution_clock::now();
        for (int task = 0; task < dag_count_; ++task) {
            infer_.task_id = task;
            if (bsnn_run(ctx_, &infer_) != BSNN_SUCCESS) {
                printf("bsnn: run failed (task=%d)!\n", task);
                return false;
            }
            if (bsnn_wait(ctx_, &infer_) != BSNN_SUCCESS) {
                printf("bsnn: wait failed (task=%d)!\n", task);
                return false;
            }
        }
        auto end_time = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
        last_infer_ms_ = elapsed_ms;
        printf("-> lite engine inference FPS: %.2f\n", 1000.0 / elapsed_ms);
        std::cout << "-> bsnn model inference time : " << elapsed_ms << " ms" << std::endl;

        // Postprocess: register each output tensor then trigger all merges.
        for (int i = 0; i < (int)output_attrs_.size(); ++i) {
            if (bsnn_postprocess_enqueue(ctx_, &output_attrs_[i]) != BSNN_SUCCESS) {
                printf("bsnn: postprocess_enqueue failed for output[%d]!\n", i);
                return false;
            }
        }
        if (bsnn_postprocess_execute(ctx_, current_dataunit_) != BSNN_SUCCESS) {
            printf("bsnn: postprocess_execute failed!\n");
            return false;
        }

        // Outputs must be re-acquired after postprocess. Copy each descriptor
        // immediately, since the runtime reuses the same handle.
        for (int i = 0; i < (int)output_attrs_.size(); ++i) {
            BSNN_MEM fresh = bsnn_acquire_cpu_memory(ctx_, current_dataunit_,
                                                     &output_attrs_[i], true);
            if (!fresh || !fresh->va) {
                printf("bsnn: re-acquire output[%d] after merge failed!\n", i);
                return false;
            }
            output_mem_copies_[i] = *fresh;
            outputs_[i] = &output_mem_copies_[i];
        }

        return true;
    }

    bool Run(uint8_t* input_data, size_t len)
    {
        return Run(std::vector<uint8_t*>{input_data}, std::vector<size_t>{len});
    }

    const std::vector<BSNN_MEM>& GetInputs() const { return inputs_; }
    const std::vector<BSNN_MEM>& GetOutputs() const { return outputs_; }
    const std::vector<bsnn_tensor_attr>& GetInputAttrs() const { return input_attrs_; }
    const std::vector<bsnn_tensor_attr>& GetOutputAttrs() const { return output_attrs_; }

    uint32_t GetOutputTensorCount() const
    {
        return static_cast<uint32_t>(output_attrs_.size());
    }

    uint32_t GetBatchSize() const
    {
        return batch_size_;
    }

    bool ReleaseOutputBuffer()
    {
        return true;
    }

    double GetLastInferMs() const { return last_infer_ms_; }

public:
    std::string model_dir_;
    bool model_init_succ_ = false;
    uint32_t batch_size_  = 1;
    int      dag_count_   = 1;
    double   last_infer_ms_ = 0.0;
    BSNN_CTX ctx_         = nullptr;
    bsnn_infer infer_{};
    BSNN_DATAUNIT current_dataunit_ = nullptr;

    std::vector<BSNN_MEM> inputs_;
    std::vector<BSNN_MEM> outputs_;
    std::vector<bsnn_memory> input_mem_copies_;
    std::vector<bsnn_memory> output_mem_copies_;
    std::vector<bsnn_tensor_attr> input_attrs_;
    std::vector<bsnn_tensor_attr> output_attrs_;
};

#endif
