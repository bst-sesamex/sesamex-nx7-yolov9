#!/usr/bin/env python3
"""BSNN A2000 runtime (libbsnnrt 0.13) — ctypes wrapper.

Single-file binding of the BSNN C API used by the YOLOV9 demos:
  bsnn_init / bsnn_deinit / bsnn_query / bsnn_get_dataunit / bsnn_put_dataunit
  bsnn_acquire_cpu_memory / bsnn_preprocess_* / bsnn_postprocess_*
  bsnn_run / bsnn_wait

The A2000 boards ship libbsnnrt.so in /usr/lib; no pybsnn wheel is required.

API notes (mirrors Deploy/C++/code/src/bsnn_model_load.h):
  * bsnn_acquire_cpu_memory() returns a SHARED bsnn_memory descriptor. The C++
    wrapper copies it by value immediately; here we deep-copy the fields into
    Python before the next call overwrites it.
  * inference needs a dataunit from bsnn_get_dataunit(), returned with
    bsnn_put_dataunit() when done.
"""
import ctypes
import os

# ---------------------------------------------------------------------------
# enums / constants (bsnn.h)
# ---------------------------------------------------------------------------
BSNN_TENSOR_INT8, BSNN_TENSOR_INT16, BSNN_TENSOR_FP16, BSNN_TENSOR_UINT8 = 0, 1, 2, 3
BSNN_TENSOR_UINT16, BSNN_TENSOR_INT32, BSNN_TENSOR_UINT32, BSNN_TENSOR_FP32 = 4, 5, 6, 7

BSNN_TENSOR_DEFAULT = 0
BSNN_TENSOR_RGB888 = 1
BSNN_TENSOR_RGB888P = 2
BSNN_TENSOR_RGBD = 3
BSNN_TENSOR_RGBA = 4
BSNN_TENSOR_YUYV = 5
BSNN_TENSOR_UYVY = 6
BSNN_TENSOR_NV12 = 7
BSNN_TENSOR_NV21 = 8
BSNN_TENSOR_YUV420P = 9

BSNN_TENSOR_NCHW, BSNN_TENSOR_NHWC = 0, 1

BSNN_FLAG_DEFAULT = 0x0800

BSNN_QUERY_MODEL_INPUTS_NUMS = 0x02
BSNN_QUERY_MODEL_OUTPUTS_NUMS = 0x03
BSNN_QUERY_MODEL_INPUTS_ATTR = 0x04
BSNN_QUERY_MODEL_OUTPUTS_ATTR = 0x05
BSNN_QUERY_TASK_COUNT = 0x0E

BSNN_SUCCESS = 0

BSNN_TENSOR_MAX_DIMENSIONS = 5  # bsnn.h: dims/pitches arrays are [5]

DTYPE_NAMES = {
    BSNN_TENSOR_INT8: "INT8", BSNN_TENSOR_INT16: "INT16",
    BSNN_TENSOR_FP16: "FP16", BSNN_TENSOR_UINT8: "UINT8",
    BSNN_TENSOR_UINT16: "UINT16", BSNN_TENSOR_INT32: "INT32",
    BSNN_TENSOR_UINT32: "UINT32", BSNN_TENSOR_FP32: "FP32",
}
CTYPE_NAMES = {
    BSNN_TENSOR_DEFAULT: "DEFAULT", BSNN_TENSOR_RGB888: "RGB888",
    BSNN_TENSOR_RGB888P: "RGB888P", BSNN_TENSOR_RGBA: "RGBA",
    BSNN_TENSOR_YUYV: "YUYV", BSNN_TENSOR_UYVY: "UYVY",
    BSNN_TENSOR_NV12: "NV12", BSNN_TENSOR_NV21: "NV21",
    BSNN_TENSOR_YUV420P: "YUV420P",
}


def _find_libbsnnrt():
    for p in ("/usr/lib/libbsnnrt.so",
              os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "../C++/code/usr/lib/libbsnnrt.so")):
        if os.path.exists(p):
            return p
    return "libbsnnrt.so"  # let the loader search


# ---------------------------------------------------------------------------
# ctypes structs
# ---------------------------------------------------------------------------
class BsnnMemory(ctypes.Structure):
    """bsnn_memory: the descriptor returned by bsnn_acquire_cpu_memory."""
    _fields_ = [
        ("va", ctypes.c_void_p),
        ("attr", ctypes.c_int),
        ("flag", ctypes.c_int),
        ("size", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
    ]


class BsnnTensorAttr(ctypes.Structure):
    """bsnn_tensor_attr (query fills this; see bsnn.h)."""
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("tensor_name", ctypes.c_char_p),
        ("size", ctypes.c_size_t),
        ("batch_alignment", ctypes.c_size_t),
        ("batch_size", ctypes.c_int),
        ("task", ctypes.c_int),
        ("id", ctypes.c_int),
        ("index", ctypes.c_int),
        ("ctype", ctypes.c_int),
        ("dtype", ctypes.c_int),
        ("dorder", ctypes.c_int),
        ("dims_size", ctypes.c_int),
        ("activation_offset", ctypes.c_int64),
        ("dims", ctypes.c_uint32 * BSNN_TENSOR_MAX_DIMENSIONS),
        ("pitches", ctypes.c_uint32 * BSNN_TENSOR_MAX_DIMENSIONS),
        ("quant", ctypes.c_void_p),
        ("tile", ctypes.c_void_p),
        ("transform", ctypes.c_void_p),
        ("is_input", ctypes.c_bool),
        ("reserved", ctypes.c_int * 4),
    ]


class BsnnInfer(ctypes.Structure):
    """bsnn_infer (see bsnn.h)."""
    _fields_ = [
        ("frame_id", ctypes.c_uint64),
        ("non_block", ctypes.c_int),
        ("timeout_ms", ctypes.c_int),
        ("fence_fd", ctypes.c_int),
        ("task_id", ctypes.c_int),
        ("timestamp_start", ctypes.c_uint64),
        ("timestamp_finish", ctypes.c_uint64),
        ("dataunit", ctypes.c_void_p),
        ("effective_core", ctypes.c_int),
        ("task_staging", ctypes.c_int),
    ]


class AttrView(object):
    """Python-side snapshot of a bsnn_tensor_attr (query results are stable,
    but we copy anyway so tensors stay valid after deinit)."""

    def __init__(self, a):
        self.name = a.name.decode() if a.name else "?"
        self.size = int(a.size)
        self.ctype = int(a.ctype)
        self.dtype = int(a.dtype)
        self.dorder = int(a.dorder)
        self.dims = [int(a.dims[i]) for i in range(int(a.dims_size))]

    def __repr__(self):
        return (f"AttrView(name={self.name} dims={self.dims} "
                f"dtype={DTYPE_NAMES.get(self.dtype, self.dtype)} "
                f"ctype={CTYPE_NAMES.get(self.ctype, self.ctype)})")


# ---------------------------------------------------------------------------
# BSNN context
# ---------------------------------------------------------------------------
class BSNNModel(object):
    """One compiled BSNN model (metadata.bin directory)."""

    def __init__(self, model_path):
        if os.path.isdir(model_path):
            meta = os.path.join(model_path, "metadata.bin")
        else:
            meta = model_path
        if not os.path.exists(meta):
            raise FileNotFoundError(f"metadata not found: {meta}")

        self.lib = ctypes.CDLL(_find_libbsnnrt())
        self._bind()

        self.ctx = ctypes.c_void_p()
        ret = self.lib.bsnn_init(ctypes.byref(self.ctx), meta.encode(),
                                 BSNN_FLAG_DEFAULT, 0, 0)
        if ret != BSNN_SUCCESS or not self.ctx:
            raise RuntimeError(f"bsnn_init({meta}) failed: {ret}")

        self.in_attrs = []
        self.out_attrs = []
        self._query_attrs()

        self.dataunit = self.lib.bsnn_get_dataunit(self.ctx)
        if not self.dataunit:
            raise RuntimeError("bsnn_get_dataunit failed")
        self.in_mems = []
        self.out_mems = []
        self._acquire_in()
        self._acquire_out()

    # -- API binding --------------------------------------------------------
    def _bind(self):
        lib = self.lib
        lib.bsnn_init.restype = ctypes.c_int
        lib.bsnn_init.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                  ctypes.c_char_p, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int]
        lib.bsnn_deinit.restype = ctypes.c_int
        lib.bsnn_deinit.argtypes = [ctypes.c_void_p]
        lib.bsnn_query.restype = ctypes.c_int
        lib.bsnn_query.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_size_t]
        lib.bsnn_get_dataunit.restype = ctypes.c_void_p
        lib.bsnn_get_dataunit.argtypes = [ctypes.c_void_p]
        lib.bsnn_put_dataunit.restype = ctypes.c_int
        lib.bsnn_put_dataunit.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        # bsnn_memory is returned by value (32 bytes): libffi passes big
        # struct returns through a hidden pointer, which ctypes handles only
        # via POINTER(restype). Grab rvalue[0] on the caller side.
        lib.bsnn_acquire_cpu_memory.restype = ctypes.POINTER(BsnnMemory)
        lib.bsnn_acquire_cpu_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.POINTER(BsnnTensorAttr),
                                                ctypes.c_bool]
        lib.bsnn_preprocess_enqueue.restype = ctypes.c_int
        lib.bsnn_preprocess_enqueue.argtypes = [ctypes.c_void_p,
                                                ctypes.POINTER(BsnnTensorAttr)]
        lib.bsnn_preprocess_execute.restype = ctypes.c_int
        lib.bsnn_preprocess_execute.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.bsnn_postprocess_enqueue.restype = ctypes.c_int
        lib.bsnn_postprocess_enqueue.argtypes = [ctypes.c_void_p,
                                                 ctypes.POINTER(BsnnTensorAttr)]
        lib.bsnn_postprocess_execute.restype = ctypes.c_int
        lib.bsnn_postprocess_execute.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.bsnn_run.restype = ctypes.c_int
        lib.bsnn_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(BsnnInfer)]
        lib.bsnn_wait.restype = ctypes.c_int
        lib.bsnn_wait.argtypes = [ctypes.c_void_p, ctypes.POINTER(BsnnInfer)]

    # -- lifecycle ----------------------------------------------------------
    def _query_attrs(self):
        nin = ctypes.c_int(0)
        nout = ctypes.c_int(0)
        ok = (self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_INPUTS_NUMS,
                                  ctypes.byref(nin), 4) == BSNN_SUCCESS and
              self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_OUTPUTS_NUMS,
                                  ctypes.byref(nout), 4) == BSNN_SUCCESS)
        if not ok:
            raise RuntimeError("bsnn_query io counts failed")

        # The true C sizeof(bsnn_tensor_attr) is 156 (verified on board); the
        # ctypes mirror pads to 160, so query into RAW byte buffers with a
        # 156-byte stride and cast each entry. acquire/enqueue need the
        # query-filled structs (tile/quant pointers) — pass those casts.
        self._attr_stride = 156
        ain = (ctypes.c_ubyte * (self._attr_stride * nin.value))()
        aout = (ctypes.c_ubyte * (self._attr_stride * nout.value))()
        if (self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_INPUTS_ATTR, ain,
                                ctypes.sizeof(ain)) != BSNN_SUCCESS or
                self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_OUTPUTS_ATTR, aout,
                                    ctypes.sizeof(aout)) != BSNN_SUCCESS):
            raise RuntimeError("bsnn_query tensor attrs failed")

        self._c_in_attrs = ain
        self._c_out_attrs = aout
        self.n_inputs = nin.value
        self.n_outputs = nout.value
        self.in_attrs = [AttrView(self._attr_ref(ain, i)) for i in range(nin.value)]
        self.out_attrs = [AttrView(self._attr_ref(aout, i)) for i in range(nout.value)]

    def _attr_ref(self, attrs, idx):
        return ctypes.cast(ctypes.byref(attrs, idx * self._attr_stride),
                           ctypes.POINTER(BsnnTensorAttr))[0]

    def _attr_ptr(self, attrs, idx):
        return ctypes.cast(ctypes.byref(attrs, idx * self._attr_stride),
                           ctypes.POINTER(BsnnTensorAttr))

    def _acquire_in(self):
        """(Re-)acquire input buffers on the current dataunit. The returned
        descriptor is SHARED — copy va/size immediately (same as the C++
        loader)."""
        self.in_mems = []
        for i in range(self.n_inputs):
            rv = self.lib.bsnn_acquire_cpu_memory(
                self.ctx, self.dataunit, self._attr_ptr(self._c_in_attrs, i), True)
            if not rv or not rv[0].va:
                raise RuntimeError(f"acquire input memory failed at [{i}]")
            self.in_mems.append((int(rv[0].va), int(rv[0].size)))

    def _acquire_out(self):
        """(Re-)acquire output buffers — REQUIRED after postprocess_execute
        (the merge step can hand back different memory, esp. multi-output
        models like seg)."""
        self.out_mems = []
        for i in range(self.n_outputs):
            rv = self.lib.bsnn_acquire_cpu_memory(
                self.ctx, self.dataunit, self._attr_ptr(self._c_out_attrs, i), True)
            if not rv or not rv[0].va:
                raise RuntimeError(f"acquire output memory failed at [{i}]")
            self.out_mems.append((int(rv[0].va), int(rv[0].size)))

    # -- per-frame ----------------------------------------------------------
    def input_buffer(self, idx=0):
        """ctypes buffer view of input tensor idx."""
        va, size = self.in_mems[idx]
        return (ctypes.c_char * size).from_address(va)

    def output_bytes(self, idx=0):
        """Output tensor idx as bytes (copy — the runtime reuses the buffer)."""
        va, size = self.out_mems[idx]
        return ctypes.string_at(va, size)

    def inference(self, input_bytes_list):
        """One full frame: write inputs -> preprocess/run/postprocess.
        Returns list of output byte strings."""
        # NOTE: the C++ loader keeps ONE dataunit for the whole model
        # lifetime (put only in ReleaseModel) and just re-acquires the
        # per-frame CPU bindings. put/get per frame corrupts the binding.
        self._acquire_in()

        for i, data in enumerate(input_bytes_list):
            va, size = self.in_mems[i]
            if len(data) != size:
                raise ValueError(f"input {i}: got {len(data)} bytes, "
                                 f"model wants {size}")
            ctypes.memmove(va, data, size)

        for i in range(self.n_inputs):
            ret = self.lib.bsnn_preprocess_enqueue(
                self.ctx, self._attr_ptr(self._c_in_attrs, i))
            if ret != BSNN_SUCCESS:
                raise RuntimeError(f"preprocess_enqueue: {ret}")
        ret = self.lib.bsnn_preprocess_execute(self.ctx, self.dataunit)
        if ret != BSNN_SUCCESS:
            raise RuntimeError(f"preprocess_execute: {ret}")

        infer = BsnnInfer()
        infer.non_block = 0
        infer.timeout_ms = 10000
        infer.dataunit = self.dataunit
        ret = self.lib.bsnn_run(self.ctx, ctypes.byref(infer))
        if ret != BSNN_SUCCESS:
            raise RuntimeError(f"bsnn_run: {ret}")
        ret = self.lib.bsnn_wait(self.ctx, ctypes.byref(infer))
        if ret != BSNN_SUCCESS:
            raise RuntimeError(f"bsnn_wait: {ret}")

        for i in range(self.n_outputs):
            ret = self.lib.bsnn_postprocess_enqueue(
                self.ctx, self._attr_ptr(self._c_out_attrs, i))
            if ret != BSNN_SUCCESS:
                raise RuntimeError(f"postprocess_enqueue: {ret}")
        ret = self.lib.bsnn_postprocess_execute(self.ctx, self.dataunit)
        if ret != BSNN_SUCCESS:
            raise RuntimeError(f"postprocess_execute: {ret}")

        # outputs must be re-acquired after the merge, then read
        self._acquire_out()
        return [self.output_bytes(i) for i in range(len(self.out_mems))]

    def close(self):
        if getattr(self, "ctx", None):
            if getattr(self, "dataunit", None):
                self.lib.bsnn_put_dataunit(self.ctx, self.dataunit)
                self.dataunit = None
            self.lib.bsnn_deinit(self.ctx)
            self.ctx = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
