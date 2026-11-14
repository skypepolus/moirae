# Makefile for Moirae Qwen 2.5 backends

SDKROOT = $(shell xcrun --sdk macosx --show-sdk-path)
CC = xcrun --sdk macosx clang
CFLAGS = -Wall -O3 -I./include -isysroot $(SDKROOT) -fobjc-arc
LDFLAGS = -framework Foundation -framework Metal

BUILD_DIR = build/qwen2.5
MODEL_BUILD_DIR = $(BUILD_DIR)/32b
FP16_DIR = $(MODEL_BUILD_DIR)/fp16
Q8_0_DIR = $(MODEL_BUILD_DIR)/q8_0
Q4_K_M_DIR = $(MODEL_BUILD_DIR)/q4_k_m
Q4_CPU_PIPELINE_DIR = $(MODEL_BUILD_DIR)/q4_k_m_cpu_pipeline
Q4_K64_DIR = $(MODEL_BUILD_DIR)/q4_k_m_k64
SRC_QWEN = engines/qwen2.5
SRC_SHARED = shared
QWEN_KERNEL_DIR = $(SRC_QWEN)/kernels
Q4_CPU_PIPELINE_SOURCE_DIR = $(SRC_QWEN)/experiments/q4_cpu_weight_pipeline
Q4_K64_SOURCE_DIR = $(SRC_QWEN)/experiments/q4_k_m_k64
QWEN_BACKEND_SOURCES = \
	$(SRC_QWEN)/backend/qwen_engine.c \
	$(SRC_QWEN)/backend/qwen_weights.c \
	$(SRC_QWEN)/backend/metal_bridge_qwen.m \
	$(SRC_SHARED)/shm_utils.c \
	$(SRC_SHARED)/uds_server.c \
	$(SRC_SHARED)/uds_client.c \
	$(SRC_SHARED)/qwen_session.c
QWEN_COMMON_KERNEL_SOURCES = \
	$(QWEN_KERNEL_DIR)/common/qwen_attention.metal \
	$(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal \
	$(QWEN_KERNEL_DIR)/common/qwen_gemm_types.metal
QWEN_METAL_INCLUDE = -I$(QWEN_KERNEL_DIR)
QWEN_METAL_FLAGS = -O3 $(QWEN_METAL_INCLUDE)
QWEN_METAL4_FLAGS = -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 $(QWEN_METAL_INCLUDE)
FP16_GEMM_SOURCE = $(QWEN_KERNEL_DIR)/fp16/qwen_gemm.metal
Q8_0_GEMM_SOURCE = $(QWEN_KERNEL_DIR)/q8_0/qwen_gemm.metal
Q4_K_M_GEMM_SOURCE = $(QWEN_KERNEL_DIR)/q4_k_m/qwen_gemm.metal

.PHONY: all qwen_all prep qwen_backend qwen_backend_fp16 qwen_backend_q8_0 qwen_backend_q4_k_m \
	qwen_backend_q4_cpu_weight_pipeline qwen_backend_q4_k_m_k64 \
	qwen_backend_q4_k_m_validate qwen_backend_q4_k_m_k64_validate \
	test_qwen_cpu_q4_dequant test_qwen_session test_qwen_output test_qwen_kv_cache \
	qwen_session_create qwen_session_status qwen_shutdown \
	qwen_input_frontend qwen_output_frontend qwen_kernels \
	qwen_kernels_fp16 qwen_kernels_q8_0 clean

all: qwen_all

qwen_all: prep qwen_backend_fp16 qwen_backend_q8_0 qwen_backend_q4_k_m \
	qwen_input_frontend qwen_output_frontend qwen_session_create qwen_session_status qwen_shutdown

prep:
	mkdir -p $(BUILD_DIR)

$(FP16_DIR) $(Q8_0_DIR) $(Q4_K_M_DIR):
	mkdir -p $@

$(Q4_CPU_PIPELINE_DIR):
	mkdir -p $@

$(Q4_K64_DIR):
	mkdir -p $@

$(Q4_K_M_DIR)/qwen_kernels.metallib: $(QWEN_COMMON_KERNEL_SOURCES) $(Q4_K_M_GEMM_SOURCE) | $(Q4_K_M_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(Q4_K_M_DIR)/qwen_attention.air
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(Q4_K_M_DIR)/qwen_gemm_common.air
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(Q4_K_M_GEMM_SOURCE) -o $(Q4_K_M_DIR)/qwen_gemm_q4_k_m.air
	xcrun -sdk macosx metallib $(Q4_K_M_DIR)/qwen_attention.air $(Q4_K_M_DIR)/qwen_gemm_common.air $(Q4_K_M_DIR)/qwen_gemm_q4_k_m.air -o $@

$(FP16_DIR)/qwen_kernels.metallib: $(QWEN_COMMON_KERNEL_SOURCES) $(FP16_GEMM_SOURCE) | $(FP16_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(FP16_DIR)/qwen_attention.air
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(FP16_DIR)/qwen_gemm_common.air
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(FP16_GEMM_SOURCE) -o $(FP16_DIR)/qwen_gemm_fp16.air
	xcrun -sdk macosx metallib $(FP16_DIR)/qwen_attention.air $(FP16_DIR)/qwen_gemm_common.air $(FP16_DIR)/qwen_gemm_fp16.air -o $@

$(Q8_0_DIR)/qwen_kernels.metallib: $(QWEN_COMMON_KERNEL_SOURCES) $(Q8_0_GEMM_SOURCE) | $(Q8_0_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(Q8_0_DIR)/qwen_attention.air
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(Q8_0_DIR)/qwen_gemm_common.air
	xcrun -sdk macosx metal $(QWEN_METAL_FLAGS) -c $(Q8_0_GEMM_SOURCE) -o $(Q8_0_DIR)/qwen_gemm_q8_0.air
	xcrun -sdk macosx metallib $(Q8_0_DIR)/qwen_attention.air $(Q8_0_DIR)/qwen_gemm_common.air $(Q8_0_DIR)/qwen_gemm_q8_0.air -o $@

$(FP16_DIR)/qwen_kernels_metal4.metallib: $(QWEN_COMMON_KERNEL_SOURCES) $(FP16_GEMM_SOURCE) | $(FP16_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(FP16_DIR)/qwen_attention_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(FP16_DIR)/qwen_gemm_common_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(FP16_GEMM_SOURCE) -o $(FP16_DIR)/qwen_gemm_fp16_metal4.air
	xcrun -sdk macosx metallib $(FP16_DIR)/qwen_attention_metal4.air $(FP16_DIR)/qwen_gemm_common_metal4.air $(FP16_DIR)/qwen_gemm_fp16_metal4.air -o $@

$(Q8_0_DIR)/qwen_kernels_metal4.metallib: $(QWEN_COMMON_KERNEL_SOURCES) $(Q8_0_GEMM_SOURCE) | $(Q8_0_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(Q8_0_DIR)/qwen_attention_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(Q8_0_DIR)/qwen_gemm_common_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(Q8_0_GEMM_SOURCE) -o $(Q8_0_DIR)/qwen_gemm_q8_0_metal4.air
	xcrun -sdk macosx metallib $(Q8_0_DIR)/qwen_attention_metal4.air $(Q8_0_DIR)/qwen_gemm_common_metal4.air $(Q8_0_DIR)/qwen_gemm_q8_0_metal4.air -o $@

$(Q4_K_M_DIR)/qwen_kernels_metal4.metallib: $(QWEN_COMMON_KERNEL_SOURCES) $(Q4_K_M_GEMM_SOURCE) | $(Q4_K_M_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(Q4_K_M_DIR)/qwen_attention_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(Q4_K_M_DIR)/qwen_gemm_common_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(Q4_K_M_GEMM_SOURCE) -o $(Q4_K_M_DIR)/qwen_gemm_q4_k_m_metal4.air
	xcrun -sdk macosx metallib $(Q4_K_M_DIR)/qwen_attention_metal4.air $(Q4_K_M_DIR)/qwen_gemm_common_metal4.air $(Q4_K_M_DIR)/qwen_gemm_q4_k_m_metal4.air -o $@

$(Q4_CPU_PIPELINE_DIR)/qwen_kernels.metallib: $(Q4_K_M_DIR)/qwen_kernels.metallib | $(Q4_CPU_PIPELINE_DIR)
	cp $< $@

$(Q4_CPU_PIPELINE_DIR)/qwen_kernels_metal4.metallib: $(QWEN_COMMON_KERNEL_SOURCES) \
		$(Q4_K_M_GEMM_SOURCE) $(Q4_CPU_PIPELINE_SOURCE_DIR)/qwen_gemm_predecoded.metal | $(Q4_CPU_PIPELINE_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(Q4_CPU_PIPELINE_DIR)/qwen_attention_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(Q4_CPU_PIPELINE_DIR)/qwen_gemm_common_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(Q4_K_M_GEMM_SOURCE) -o $(Q4_CPU_PIPELINE_DIR)/qwen_gemm_q4_k_m_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(Q4_CPU_PIPELINE_SOURCE_DIR)/qwen_gemm_predecoded.metal -o $(Q4_CPU_PIPELINE_DIR)/qwen_gemm_predecoded_metal4.air
	xcrun -sdk macosx metallib $(Q4_CPU_PIPELINE_DIR)/qwen_attention_metal4.air $(Q4_CPU_PIPELINE_DIR)/qwen_gemm_common_metal4.air $(Q4_CPU_PIPELINE_DIR)/qwen_gemm_q4_k_m_metal4.air $(Q4_CPU_PIPELINE_DIR)/qwen_gemm_predecoded_metal4.air -o $@

$(Q4_K64_DIR)/qwen_kernels.metallib: $(Q4_K_M_DIR)/qwen_kernels.metallib | $(Q4_K64_DIR)
	cp $< $@

$(Q4_K64_DIR)/qwen_kernels_metal4.metallib: $(QWEN_COMMON_KERNEL_SOURCES) \
		$(Q4_K_M_GEMM_SOURCE) $(Q4_K64_SOURCE_DIR)/qwen_gemm_k64.metal | $(Q4_K64_DIR)
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_attention.metal -o $(Q4_K64_DIR)/qwen_attention_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal -o $(Q4_K64_DIR)/qwen_gemm_common_metal4.air
	xcrun -sdk macosx metal $(QWEN_METAL4_FLAGS) -c $(Q4_K64_SOURCE_DIR)/qwen_gemm_k64.metal -o $(Q4_K64_DIR)/qwen_gemm_k64_metal4.air
	xcrun -sdk macosx metallib $(Q4_K64_DIR)/qwen_attention_metal4.air $(Q4_K64_DIR)/qwen_gemm_common_metal4.air $(Q4_K64_DIR)/qwen_gemm_k64_metal4.air -o $@

$(FP16_DIR)/qwen_backend: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_fp16.c include/qwen_precision.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h \
		$(FP16_DIR)/qwen_kernels.metallib $(FP16_DIR)/qwen_kernels_metal4.metallib | $(FP16_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_fp16.c \
		-o $@

$(Q8_0_DIR)/qwen_backend: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q8_0.c include/qwen_precision.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h \
		$(Q8_0_DIR)/qwen_kernels.metallib $(Q8_0_DIR)/qwen_kernels_metal4.metallib | $(Q8_0_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q8_0.c \
		-o $@

qwen_backend_fp16: $(FP16_DIR)/qwen_backend

qwen_backend_q8_0: $(Q8_0_DIR)/qwen_backend

$(Q4_K_M_DIR)/qwen_backend: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m.c include/qwen_precision.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h \
		$(Q4_K_M_DIR)/qwen_kernels.metallib $(Q4_K_M_DIR)/qwen_kernels_metal4.metallib | $(Q4_K_M_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m.c \
		-o $@

qwen_backend_q4_k_m: $(Q4_K_M_DIR)/qwen_backend

$(Q4_K_M_DIR)/qwen_backend_validate: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m.c include/qwen_precision.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h \
		$(Q4_K_M_DIR)/qwen_kernels.metallib $(Q4_K_M_DIR)/qwen_kernels_metal4.metallib | $(Q4_K_M_DIR)
	$(CC) $(CFLAGS) -DQWEN_Q4_K64_VALIDATION $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) $(SRC_QWEN)/backend/qwen_precision_q4_k_m.c \
		-o $@

qwen_backend_q4_k_m_validate: $(Q4_K_M_DIR)/qwen_backend_validate

$(Q4_CPU_PIPELINE_DIR)/qwen_backend: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m_cpu_pipeline.c \
		$(Q4_CPU_PIPELINE_SOURCE_DIR)/qwen_cpu_q4_dequant.c \
		$(Q4_CPU_PIPELINE_SOURCE_DIR)/qwen_cpu_q4_dequant.h \
		include/qwen_precision.h include/metal_bridge.h include/qwen_weights.h \
		include/shm_ipc_protocol.h include/qwen_session.h \
		$(Q4_CPU_PIPELINE_DIR)/qwen_kernels.metallib \
		$(Q4_CPU_PIPELINE_DIR)/qwen_kernels_metal4.metallib | $(Q4_CPU_PIPELINE_DIR)
	$(CC) $(CFLAGS) -DQWEN_Q4_CPU_WEIGHT_PIPELINE \
		-I$(Q4_CPU_PIPELINE_SOURCE_DIR) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m_cpu_pipeline.c \
		$(Q4_CPU_PIPELINE_SOURCE_DIR)/qwen_cpu_q4_dequant.c \
		-o $@

qwen_backend_q4_cpu_weight_pipeline: $(Q4_CPU_PIPELINE_DIR)/qwen_backend

$(Q4_K64_DIR)/qwen_backend: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m_k64.c \
		include/qwen_precision.h include/metal_bridge.h include/qwen_weights.h \
		include/shm_ipc_protocol.h include/qwen_session.h \
		$(Q4_K64_DIR)/qwen_kernels.metallib \
		$(Q4_K64_DIR)/qwen_kernels_metal4.metallib | $(Q4_K64_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m_k64.c \
		-o $@

qwen_backend_q4_k_m_k64: $(Q4_K64_DIR)/qwen_backend

$(Q4_K64_DIR)/qwen_backend_validate: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m_k64.c \
		include/qwen_precision.h include/metal_bridge.h include/qwen_weights.h \
		include/shm_ipc_protocol.h include/qwen_session.h \
		$(Q4_K64_DIR)/qwen_kernels.metallib \
		$(Q4_K64_DIR)/qwen_kernels_metal4.metallib | $(Q4_K64_DIR)
	$(CC) $(CFLAGS) -DQWEN_Q4_K64_VALIDATION $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) $(SRC_QWEN)/backend/qwen_precision_q4_k_m_k64.c \
		-o $@

qwen_backend_q4_k_m_k64_validate: $(Q4_K64_DIR)/qwen_backend_validate

test_qwen_cpu_q4_dequant: | $(Q4_CPU_PIPELINE_DIR)
	$(CC) $(CFLAGS) -I$(Q4_CPU_PIPELINE_SOURCE_DIR) \
		tests/test_qwen_cpu_q4_dequant.c \
		$(Q4_CPU_PIPELINE_SOURCE_DIR)/qwen_cpu_q4_dequant.c \
		-o $(Q4_CPU_PIPELINE_DIR)/test_qwen_cpu_q4_dequant
	$(Q4_CPU_PIPELINE_DIR)/test_qwen_cpu_q4_dequant

test_qwen_session: tests/test_qwen_session.c shared/qwen_session.c \
		include/qwen_session.h | prep
	$(CC) $(CFLAGS) tests/test_qwen_session.c shared/qwen_session.c \
		-o $(BUILD_DIR)/test_qwen_session
	$(BUILD_DIR)/test_qwen_session

test_qwen_output: qwen_session_create qwen_session_status qwen_input_frontend qwen_output_frontend
	python3 tests/test_qwen_output.py

test_qwen_kv_cache: | prep
	$(CC) $(CFLAGS) tests/test_qwen_kv_cache.c shared/shm_utils.c \
		-o $(BUILD_DIR)/test_qwen_kv_cache
	$(BUILD_DIR)/test_qwen_kv_cache

qwen_session_create: tools/qwen_session_create.c shared/qwen_session.c \
		include/qwen_session.h | prep
	$(CC) $(CFLAGS) tools/qwen_session_create.c shared/qwen_session.c \
		-o $(BUILD_DIR)/qwen_session_create

qwen_session_status: tools/qwen_session_status.c shared/qwen_session.c \
		include/qwen_session.h | prep
	$(CC) $(CFLAGS) tools/qwen_session_status.c shared/qwen_session.c \
		-o $(BUILD_DIR)/qwen_session_status

qwen_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c \
		include/shm_ipc_protocol.h include/qwen_session.h | prep
	$(CC) $(CFLAGS) tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c \
		-o $(BUILD_DIR)/qwen_shutdown

# Preserve the original target and executable path as an FP16 compatibility alias.
qwen_backend: $(FP16_DIR)/qwen_backend | prep
	cp $< $(BUILD_DIR)/qwen_backend

qwen_input_frontend:
	$(CC) $(CFLAGS) \
		$(SRC_QWEN)/frontend/input_qwen.c \
		$(SRC_SHARED)/shm_utils.c \
		$(SRC_SHARED)/uds_client.c \
		$(SRC_SHARED)/qwen_session.c \
		-o $(BUILD_DIR)/qwen_input_frontend

qwen_output_frontend:
	$(CC) $(CFLAGS) \
		$(SRC_QWEN)/frontend/output_qwen.c \
		$(SRC_SHARED)/shm_utils.c \
		$(SRC_SHARED)/uds_client.c \
		$(SRC_SHARED)/uds_server.c \
		$(SRC_SHARED)/qwen_session.c \
		-o $(BUILD_DIR)/qwen_output_frontend

qwen_kernels_fp16: $(FP16_DIR)/qwen_kernels.metallib

qwen_kernels_q8_0: $(Q8_0_DIR)/qwen_kernels.metallib

qwen_kernels: qwen_kernels_fp16

clean:
	rm -f $(BUILD_DIR)/*.air $(BUILD_DIR)/*.metallib
	rm -f $(BUILD_DIR)/qwen_backend $(BUILD_DIR)/qwen_input_frontend $(BUILD_DIR)/qwen_output_frontend
	rm -f $(BUILD_DIR)/test_qwen_session $(BUILD_DIR)/qwen_session_create \
		$(BUILD_DIR)/qwen_shutdown $(BUILD_DIR)/test_qwen_kv_cache $(BUILD_DIR)/qwen_session_status
	rm -f $(FP16_DIR)/*.air $(FP16_DIR)/*.metallib $(FP16_DIR)/qwen_backend
	rm -f $(Q8_0_DIR)/*.air $(Q8_0_DIR)/*.metallib $(Q8_0_DIR)/qwen_backend
	rm -f $(Q4_K_M_DIR)/*.air $(Q4_K_M_DIR)/*.metallib $(Q4_K_M_DIR)/qwen_backend \
		$(Q4_K_M_DIR)/qwen_backend_validate
	rm -f $(Q4_CPU_PIPELINE_DIR)/*.air $(Q4_CPU_PIPELINE_DIR)/*.metallib \
		$(Q4_CPU_PIPELINE_DIR)/qwen_backend $(Q4_CPU_PIPELINE_DIR)/test_qwen_cpu_q4_dequant
	rm -f $(Q4_K64_DIR)/*.air $(Q4_K64_DIR)/*.metallib $(Q4_K64_DIR)/qwen_backend \
		$(Q4_K64_DIR)/qwen_backend_validate
