# Makefile for Moirae Qwen 2.5 backends

SDKROOT = $(shell xcrun --sdk macosx --show-sdk-path)
CC = xcrun --sdk macosx clang
ANANKE ?= ../ananke
PREFIX ?= $(if $(MOIRAE_PATH),$(MOIRAE_PATH),$(if $(MYTH_OF_ER_HOME),$(MYTH_OF_ER_HOME),$(HOME))/.moirae)
PYTHON ?= python3
CFLAGS = -Wall -O3 -I./include -I$(ANANKE)/include -isysroot $(SDKROOT) -fobjc-arc
LDFLAGS = -framework Foundation -framework Metal

# Sampling is fixed at compile time. Empty uses each model's defaults (see the
# top of its engine source); override any of them, or build greedy backends:
#   make kanana_all SAMPLING="-DMOIRAE_TEMPERATURE=0.8 -DMOIRAE_SEED=7"
#   make kanana_all SAMPLING=-DMOIRAE_TEMPERATURE=0
SAMPLING ?=
CFLAGS += $(SAMPLING)
SAMPLING_STAMP = build/sampling.flags

BUILD_DIR = build/qwen2.5
MODEL_BUILD_DIR = $(BUILD_DIR)/32b
FP16_DIR = $(MODEL_BUILD_DIR)/fp16
Q8_0_DIR = $(MODEL_BUILD_DIR)/q8_0
Q4_K_M_DIR = $(MODEL_BUILD_DIR)/q4_k_m
Q4_CPU_PIPELINE_DIR = $(MODEL_BUILD_DIR)/q4_k_m_cpu_pipeline
Q4_K64_DIR = $(MODEL_BUILD_DIR)/q4_k_m_k64
DEEPSEEK_BUILD_DIR = build/deepseek-r1-distill-qwen-32b
DEEPSEEK_FP16_DIR = $(DEEPSEEK_BUILD_DIR)/fp16
DEEPSEEK_Q8_0_DIR = $(DEEPSEEK_BUILD_DIR)/q8_0
DEEPSEEK_Q4_K_M_DIR = $(DEEPSEEK_BUILD_DIR)/q4_k_m
DEEPSEEK_V2_BUILD_DIR = build/deepseek-v2-lite-chat
DEEPSEEK_V2_FP16_DIR = $(DEEPSEEK_V2_BUILD_DIR)/fp16
KANANA_BUILD_DIR = build/kanana-2-30b-a3b
KANANA_FP16_DIR = $(KANANA_BUILD_DIR)/fp16
SRC_QWEN = engines/qwen2.5
SRC_DEEPSEEK = engines/deepseek-r1-distill-qwen-32b
SRC_SHARED = shared
ANANKE_BPE = $(ANANKE)/src/ananke_bpe.c
GENERATION_LIMIT_HEADER = include/moirae_generation_limit.h
QWEN_KERNEL_DIR = $(SRC_QWEN)/kernels
DEEPSEEK_KERNEL_DIR = $(SRC_DEEPSEEK)/kernels
Q4_CPU_PIPELINE_SOURCE_DIR = $(SRC_QWEN)/experiments/q4_cpu_weight_pipeline
Q4_K64_SOURCE_DIR = $(SRC_QWEN)/experiments/q4_k_m_k64
QWEN_BACKEND_SOURCES = \
	$(SRC_QWEN)/backend/qwen_engine.c \
	$(SRC_QWEN)/backend/qwen_weights.c \
	$(SRC_QWEN)/backend/metal_bridge_qwen.m \
	$(SRC_SHARED)/shm_utils.c \
	$(SRC_SHARED)/uds_server.c \
	$(SRC_SHARED)/uds_client.c \
	$(SRC_SHARED)/moirae_sampler.c \
	$(SRC_SHARED)/qwen_session.c
DEEPSEEK_BACKEND_SOURCES = \
	$(SRC_DEEPSEEK)/backend/deepseek_engine.c \
	$(SRC_DEEPSEEK)/backend/deepseek_weights.c \
	$(SRC_DEEPSEEK)/backend/metal_bridge_deepseek.m \
	$(SRC_SHARED)/shm_utils.c \
	$(SRC_SHARED)/uds_server.c \
	$(SRC_SHARED)/uds_client.c \
	$(SRC_SHARED)/moirae_sampler.c \
	$(SRC_SHARED)/qwen_session.c
QWEN_COMMON_KERNEL_SOURCES = \
	$(QWEN_KERNEL_DIR)/common/qwen_attention.metal \
	$(QWEN_KERNEL_DIR)/common/qwen_gemm_common.metal \
	$(QWEN_KERNEL_DIR)/common/qwen_gemm_types.metal
DEEPSEEK_COMMON_KERNEL_SOURCES = \
	$(DEEPSEEK_KERNEL_DIR)/common/deepseek_attention.metal \
	$(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_common.metal \
	$(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_types.metal
QWEN_METAL_INCLUDE = -I$(QWEN_KERNEL_DIR)
QWEN_METAL_FLAGS = -O3 $(QWEN_METAL_INCLUDE)
QWEN_METAL4_FLAGS = -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 $(QWEN_METAL_INCLUDE)
FP16_GEMM_SOURCE = $(QWEN_KERNEL_DIR)/fp16/qwen_gemm.metal
DEEPSEEK_FP16_GEMM_SOURCE = $(DEEPSEEK_KERNEL_DIR)/fp16/deepseek_gemm.metal
DEEPSEEK_Q8_0_GEMM_SOURCE = $(DEEPSEEK_KERNEL_DIR)/q8_0/deepseek_gemm.metal
DEEPSEEK_Q4_K_M_GEMM_SOURCE = $(DEEPSEEK_KERNEL_DIR)/q4_k_m/deepseek_gemm.metal
Q8_0_GEMM_SOURCE = $(QWEN_KERNEL_DIR)/q8_0/qwen_gemm.metal
Q4_K_M_GEMM_SOURCE = $(QWEN_KERNEL_DIR)/q4_k_m/qwen_gemm.metal

.PHONY: all qwen_all prep qwen_backend qwen_backend_fp16 qwen_backend_q8_0 qwen_backend_q4_k_m \
	deepseek_all deepseek_backend_fp16 deepseek_backend_q8_0 deepseek_backend_q4_k_m deepseek_backend_validate deepseek_session_create deepseek_session_status \
	deepseek_shutdown deepseek_input_frontend deepseek_output_frontend \
	deepseek_v2_all deepseek_v2_contract deepseek_v2_kernels deepseek_v2_input_frontend deepseek_v2_output_frontend deepseek_v2_session_create deepseek_v2_session_status deepseek_v2_shutdown \
	deepseek_v2_backend \
	test_deepseek_v2_contract test_deepseek_v2_oracle test_bpe_tokenizer test_qwen_oracle test_deepseek_oracle test_sampler \
	kanana_all kanana_contract kanana_kernels kanana_backend kanana_input_frontend kanana_output_frontend \
	kanana_session_create kanana_session_status kanana_shutdown test_kanana_contract test_kanana_oracle \
	test_deepseek_session \
	granite_all \
	qwen_backend_q4_cpu_weight_pipeline qwen_backend_q4_k_m_k64 \
	qwen_backend_q4_k_m_validate qwen_backend_q4_k_m_k64_validate \
	test_qwen_cpu_q4_dequant test_qwen_session test_qwen_output test_qwen_kv_cache test_generation_limit \
	qwen_session_create qwen_session_status qwen_shutdown \
	qwen_input_frontend qwen_output_frontend qwen_kernels \
	qwen_kernels_fp16 qwen_kernels_q8_0 install uninstall clean

all: qwen_all

.PHONY: minilm test_minilm tinyroberta test_tinyroberta auxiliary_weights \
	auxiliary_native
.PHONY: rwkv7_send_stop rwkv7_kernels test_rwkv7_state test_rwkv7_time_mix test_rwkv7_decode \
	test_rwkv7_session test_rwkv7_session_e2e rwkv7_session_tools \
	rwkv7_backend rwkv7_frontends \
	rwkv7_shutdown rwkv7_all rwkv7_fp16 rwkv7_q8_0 rwkv7_q4_k_m \
	test_rwkv7_oracle
minilm: build/minilm/minilm build/minilm/minilm.metallib
tinyroberta: build/tinyroberta/tinyroberta build/tinyroberta/tinyroberta.metallib

RWKV7_BUILD_DIR = build/rwkv7
RWKV7_METAL_SOURCES = engines/rwkv7/backend/metal_bridge_rwkv7.m engines/rwkv7/backend/rwkv7_forward.m

rwkv7_kernels: $(RWKV7_BUILD_DIR)/rwkv7_state.metallib

$(RWKV7_BUILD_DIR):
	mkdir -p $@

$(RWKV7_BUILD_DIR)/rwkv7_state.metallib: \
		engines/rwkv7/kernels/rwkv7_state.metal | $(RWKV7_BUILD_DIR)
	xcrun -sdk macosx metal -O3 -c $< -o $(RWKV7_BUILD_DIR)/rwkv7_state.air
	xcrun -sdk macosx metallib $(RWKV7_BUILD_DIR)/rwkv7_state.air -o $@

$(RWKV7_BUILD_DIR)/test_rwkv7_state: tests/test_rwkv7_state.c \
		$(RWKV7_METAL_SOURCES) include/rwkv7_metal.h \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib
	$(CC) $(CFLAGS) tests/test_rwkv7_state.c \
		$(RWKV7_METAL_SOURCES) $(LDFLAGS) -o $@

test_rwkv7_state: $(RWKV7_BUILD_DIR)/test_rwkv7_state
	$(RWKV7_BUILD_DIR)/test_rwkv7_state \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib

test_rwkv7_time_mix: $(RWKV7_BUILD_DIR)/test_rwkv7_state
	@test -n "$(RWKV7_FIXTURE)" || \
		(echo "RWKV7_FIXTURE must name an exported time-mix fixture" >&2; exit 1)
	$(RWKV7_BUILD_DIR)/test_rwkv7_state \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib $(RWKV7_FIXTURE)

$(RWKV7_BUILD_DIR)/test_rwkv7_decode: tests/test_rwkv7_decode.c \
		engines/rwkv7/backend/rwkv7_model.m \
		$(RWKV7_METAL_SOURCES) include/rwkv7_metal.h \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib
	$(CC) $(CFLAGS) tests/test_rwkv7_decode.c \
		engines/rwkv7/backend/rwkv7_model.m \
		$(RWKV7_METAL_SOURCES) $(LDFLAGS) -o $@

test_rwkv7_decode: $(RWKV7_BUILD_DIR)/test_rwkv7_decode
	@test -n "$(RWKV7_AOT)" || \
		(echo "RWKV7_AOT must name an RWKVAOT7 file" >&2; exit 1)
	$(RWKV7_BUILD_DIR)/test_rwkv7_decode \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib $(RWKV7_AOT) $(RWKV7_TOKEN)
	$(RWKV7_BUILD_DIR)/test_rwkv7_decode \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib $(RWKV7_AOT) 33155 40213
	$(RWKV7_BUILD_DIR)/test_rwkv7_decode \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib $(RWKV7_AOT) 33155 40213 45

$(RWKV7_BUILD_DIR)/test_rwkv7_session: tests/test_rwkv7_session.c \
		engines/rwkv7/backend/rwkv7_model.m \
		$(RWKV7_METAL_SOURCES) \
		engines/rwkv7/backend/rwkv7_session.c \
		shared/qwen_session.c include/rwkv7_metal.h \
		include/rwkv7_session.h $(RWKV7_BUILD_DIR)/rwkv7_state.metallib
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u tests/test_rwkv7_session.c \
		engines/rwkv7/backend/rwkv7_model.m \
		$(RWKV7_METAL_SOURCES) \
		engines/rwkv7/backend/rwkv7_session.c shared/qwen_session.c \
		$(LDFLAGS) -o $@

test_rwkv7_session: $(RWKV7_BUILD_DIR)/test_rwkv7_session
	@test -n "$(RWKV7_AOT)" || \
		(echo "RWKV7_AOT must name an RWKVAOT7 file" >&2; exit 1)
	$(RWKV7_BUILD_DIR)/test_rwkv7_session \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib $(RWKV7_AOT) $(RWKV7_OTHER_AOT)

test_rwkv7_session_e2e: rwkv7_session_tools rwkv7_backend rwkv7_frontends \
		rwkv7_shutdown rwkv7_send_stop
	@test -n "$(RWKV7_AOT)" || \
		(echo "RWKV7_AOT must name an RWKVAOT7 file" >&2; exit 1)
	@test -n "$(RWKV7_TOKENIZER)" || \
		(echo "RWKV7_TOKENIZER must name an RWKT file" >&2; exit 1)
	sh tests/test_rwkv7_session_e2e.sh $(RWKV7_AOT) $(RWKV7_TOKENIZER)

rwkv7_session_tools: tools/qwen_session_create.c \
		tools/qwen_session_status.c shared/qwen_session.c | $(RWKV7_BUILD_DIR)
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u tools/qwen_session_create.c \
		shared/qwen_session.c -o $(RWKV7_BUILD_DIR)/rwkv7_session_create
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u tools/qwen_session_status.c \
		shared/qwen_session.c -o $(RWKV7_BUILD_DIR)/rwkv7_session_status

rwkv7_backend: engines/rwkv7/backend/rwkv7_engine.c include/prefill_progress.h \
		engines/rwkv7/backend/rwkv7_model.m \
		engines/rwkv7/backend/rwkv7_session.c \
		$(RWKV7_METAL_SOURCES) \
		shared/qwen_session.c shared/uds_server.c shared/uds_client.c \
		$(RWKV7_BUILD_DIR)/rwkv7_state.metallib | $(RWKV7_BUILD_DIR)
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u \
		engines/rwkv7/backend/rwkv7_engine.c \
		engines/rwkv7/backend/rwkv7_model.m \
		engines/rwkv7/backend/rwkv7_session.c \
		$(RWKV7_METAL_SOURCES) \
		shared/qwen_session.c shared/uds_server.c shared/uds_client.c \
		$(LDFLAGS) -o $(RWKV7_BUILD_DIR)/rwkv7_backend

rwkv7_frontends: engines/rwkv7/frontend/rwkv7_input.c $(ANANKE)/include/moirae_wire.h \
		engines/rwkv7/frontend/rwkv7_output.c \
		$(ANANKE)/src/ananke_rwkv.c shared/qwen_session.c \
		shared/shm_utils.c shared/uds_server.c shared/uds_client.c
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u \
		engines/rwkv7/frontend/rwkv7_input.c \
		$(ANANKE)/src/ananke_rwkv.c shared/qwen_session.c \
		shared/shm_utils.c shared/uds_client.c -o \
		$(RWKV7_BUILD_DIR)/rwkv7_input
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u \
		engines/rwkv7/frontend/rwkv7_output.c \
		$(ANANKE)/src/ananke_rwkv.c shared/qwen_session.c \
		shared/shm_utils.c shared/uds_server.c shared/uds_client.c -o \
		$(RWKV7_BUILD_DIR)/rwkv7_output

rwkv7_send_stop: tests/rwkv7_send_stop.c shared/qwen_session.c \
		shared/uds_client.c include/rwkv7_protocol.h | $(RWKV7_BUILD_DIR)
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u tests/rwkv7_send_stop.c \
		shared/qwen_session.c shared/uds_client.c -o \
		$(RWKV7_BUILD_DIR)/rwkv7_send_stop

rwkv7_shutdown: tools/qwen_shutdown.c shared/qwen_session.c shared/uds_client.c
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"rwkv7-1.5b-20260805\" \
		-DMOIRAE_CONTEXT_LIMIT=16384u tools/qwen_shutdown.c \
		shared/qwen_session.c shared/uds_client.c -o \
		$(RWKV7_BUILD_DIR)/rwkv7_shutdown

rwkv7_all: rwkv7_fp16 rwkv7_backend rwkv7_frontends rwkv7_session_tools \
	rwkv7_shutdown

rwkv7_fp16 rwkv7_q8_0: rwkv7_backend rwkv7_frontends rwkv7_session_tools \
	rwkv7_shutdown rwkv7_kernels

rwkv7_q4_k_m:
	@echo "RWKV-7 Q4_K_M is blocked pending a pinned converter and oracle." >&2
	@exit 1

test_rwkv7_oracle: test_rwkv7_state test_rwkv7_session
	@test -n "$(RWKV7_AOT)" || \
		(echo "RWKV7_AOT must name an RWKVAOT7 file" >&2; exit 1)
	$(MAKE) test_rwkv7_decode RWKV7_AOT=$(RWKV7_AOT) RWKV7_TOKEN=33155

auxiliary_weights:
	$(PYTHON) $(ANANKE)/tools/aot_install.py all --prefix $(PREFIX) $(AOT_ACCEPT_FLAGS)

auxiliary_native: minilm tinyroberta auxiliary_weights

test_minilm: minilm
	python3 tests/test_minilm.py

test_tinyroberta: tinyroberta
	python3 tests/test_tinyroberta.py

build/minilm:
	mkdir -p $@

build/minilm/minilm: engines/minilm/minilm.m | build/minilm
	$(CC) $(CFLAGS) $< $(LDFLAGS) -o $@

build/minilm/minilm.air: engines/minilm/minilm.metal | build/minilm
	xcrun -sdk macosx metal -O3 -c $< -o $@

build/minilm/minilm.metallib: build/minilm/minilm.air
	xcrun -sdk macosx metallib $< -o $@

build/tinyroberta:
	mkdir -p $@

build/tinyroberta/tinyroberta: engines/tinyroberta/tinyroberta.m | build/tinyroberta
	$(CC) $(CFLAGS) $< $(LDFLAGS) -o $@

build/tinyroberta/tinyroberta.air: engines/tinyroberta/tinyroberta.metal | build/tinyroberta
	xcrun -sdk macosx metal -O3 -c $< -o $@

build/tinyroberta/tinyroberta.metallib: build/tinyroberta/tinyroberta.air
	xcrun -sdk macosx metallib $< -o $@

qwen_all: prep qwen_backend_fp16 qwen_backend_q8_0 qwen_backend_q4_k_m \
	qwen_input_frontend qwen_output_frontend qwen_session_create qwen_session_status qwen_shutdown

deepseek_all: deepseek_backend_fp16 deepseek_input_frontend deepseek_output_frontend \
	deepseek_session_create deepseek_session_status deepseek_shutdown

prep:
	mkdir -p $(BUILD_DIR)

$(FP16_DIR) $(Q8_0_DIR) $(Q4_K_M_DIR):
	mkdir -p $@

$(DEEPSEEK_BUILD_DIR):
	mkdir -p $@

$(DEEPSEEK_FP16_DIR): | $(DEEPSEEK_BUILD_DIR)
	mkdir -p $@

$(DEEPSEEK_Q8_0_DIR): | $(DEEPSEEK_BUILD_DIR)
	mkdir -p $@

$(DEEPSEEK_Q4_K_M_DIR): | $(DEEPSEEK_BUILD_DIR)
	mkdir -p $@

$(DEEPSEEK_V2_FP16_DIR):
	mkdir -p $@

DEEPSEEK_V2_CFLAGS = -DMOIRAE_MODEL_ID=\"deepseek-v2-lite-chat\" \
	-DMOIRAE_MODEL_AOT_ROOT=\"deepseek-v2-lite-chat/fp16\" \
	-DMOIRAE_CONTEXT_LIMIT=131072u -DMOIRAE_RMS_NORM_EPS=1e-6f \
	-DMOIRAE_EOS_TOKEN=100001u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_DEEPSEEK_V2_CHAT_TEMPLATE=1 \
	-DMOIRAE_WEIGHTS_ENV=\"MOIRAE_DEEPSEEK_V2_WEIGHTS\" \
	-DMOIRAE_SESSION_LINK_FAMILY=\"deepseek-v2-lite-chat\"

$(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_kernels.metallib: engines/deepseek-v2-lite-chat/kernels/deepseek_v2.metal shared/kernels/moirae_kquant.metal | $(DEEPSEEK_V2_FP16_DIR)
	xcrun -sdk macosx metal -O3 -I./shared/kernels -c $< -o $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2.air
	xcrun -sdk macosx metallib $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2.air -o $@

$(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_kernels_metal4.metallib: engines/deepseek-v2-lite-chat/kernels/deepseek_v2.metal shared/kernels/moirae_kquant.metal | $(DEEPSEEK_V2_FP16_DIR)
	xcrun -sdk macosx metal -std=metal4.0 -DDEEPSEEK_V2_METAL4 -O3 -I./shared/kernels -c $< -o $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_metal4.air
	xcrun -sdk macosx metallib $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_metal4.air -o $@

deepseek_v2_kernels: $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_kernels.metallib \
	$(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_kernels_metal4.metallib

$(DEEPSEEK_V2_BUILD_DIR)/deepseek_v2_contract: engines/deepseek-v2-lite-chat/backend/deepseek_v2_contract.c \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_weights.c include/deepseek_v2_config.h include/deepseek_v2_weights.h | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) engines/deepseek-v2-lite-chat/backend/deepseek_v2_contract.c \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_weights.c -o $@

deepseek_v2_contract: $(DEEPSEEK_V2_BUILD_DIR)/deepseek_v2_contract

deepseek_v2_session_create: tools/qwen_session_create.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) $< shared/qwen_session.c -o $(DEEPSEEK_V2_BUILD_DIR)/deepseek_v2_session_create

deepseek_v2_session_status: tools/qwen_session_status.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) $< shared/qwen_session.c -o $(DEEPSEEK_V2_BUILD_DIR)/deepseek_v2_session_status

deepseek_v2_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) tools/qwen_shutdown.c $(SRC_SHARED)/uds_client.c \
		shared/qwen_session.c -o $(DEEPSEEK_V2_BUILD_DIR)/deepseek_v2_shutdown

deepseek_v2_input_frontend: $(SRC_QWEN)/frontend/input_qwen.c engines/deepseek-v2-lite-chat/frontend/deepseek_v2_tokens.c | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) -I$(SRC_QWEN)/frontend $^ $(ANANKE_BPE) $(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c -o $(DEEPSEEK_V2_BUILD_DIR)/deepseek_v2_input_frontend

deepseek_v2_output_frontend: $(SRC_QWEN)/frontend/output_qwen.c engines/deepseek-v2-lite-chat/frontend/deepseek_v2_tokens.c | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) -I$(SRC_QWEN)/frontend $^ \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/uds_server.c \
		$(SRC_SHARED)/qwen_session.c -o $(DEEPSEEK_V2_BUILD_DIR)/deepseek_v2_output_frontend

$(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_backend: engines/deepseek-v2-lite-chat/backend/deepseek_v2_engine.c \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/deepseek-v2-lite-chat/backend/metal_bridge_deepseek_v2.m \
		include/deepseek_v2_config.h include/deepseek_v2_weights.h include/deepseek_v2_metal.h \
		$(GENERATION_LIMIT_HEADER) \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_kernels.metallib \
		$(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_kernels_metal4.metallib | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_engine.c \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/deepseek-v2-lite-chat/backend/metal_bridge_deepseek_v2.m \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(LDFLAGS) -o $@

# The Q8_0 and Q4_K_M backends are the same program with another default weight
# directory; they load the kernels built for FP16, which include the quantized ones.
$(DEEPSEEK_V2_BUILD_DIR)/q8_0/deepseek_v2_backend: $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_backend
	mkdir -p $(DEEPSEEK_V2_BUILD_DIR)/q8_0
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) -DDEEPSEEK_V2_PRECISION=\"q8_0\" \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_engine.c \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/deepseek-v2-lite-chat/backend/metal_bridge_deepseek_v2.m \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(LDFLAGS) -o $@

$(DEEPSEEK_V2_BUILD_DIR)/q4_k_m/deepseek_v2_backend: $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_backend
	mkdir -p $(DEEPSEEK_V2_BUILD_DIR)/q4_k_m
	$(CC) $(CFLAGS) $(DEEPSEEK_V2_CFLAGS) -DDEEPSEEK_V2_PRECISION=\"q4_k_m\" \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_engine.c \
		engines/deepseek-v2-lite-chat/backend/deepseek_v2_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/deepseek-v2-lite-chat/backend/metal_bridge_deepseek_v2.m \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(LDFLAGS) -o $@

deepseek_v2_backend: $(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_backend $(DEEPSEEK_V2_BUILD_DIR)/q8_0/deepseek_v2_backend $(DEEPSEEK_V2_BUILD_DIR)/q4_k_m/deepseek_v2_backend

deepseek_v2_all: deepseek_v2_kernels deepseek_v2_contract deepseek_v2_backend deepseek_v2_session_create deepseek_v2_session_status deepseek_v2_shutdown deepseek_v2_input_frontend deepseek_v2_output_frontend

test_deepseek_v2_contract: tests/test_deepseek_v2_contract.c include/deepseek_v2_config.h | $(DEEPSEEK_V2_FP16_DIR)
	$(CC) $(CFLAGS) $< -o $(DEEPSEEK_V2_BUILD_DIR)/test_deepseek_v2_contract
	$(DEEPSEEK_V2_BUILD_DIR)/test_deepseek_v2_contract
	cd $(ANANKE) && python3 tests/test_convert_deepseek_v2_safetensors_aot.py

# Requires the local AOT weights, vocabulary and oracles captured by
# tools/deepseek_v2_export/capture_hf_oracle.py.
test_deepseek_v2_oracle: deepseek_v2_all
	python3 tests/test_greedy_oracle.py

# ---- Gemma 4 31B (text-only, Step 2a FP16 CPU oracle) ----
GEMMA4_BUILD_DIR = build/gemma-4-31b
GEMMA4_SRC = engines/gemma-4-31b

$(GEMMA4_BUILD_DIR):
	mkdir -p $@

.PHONY: gemma4_forward_test gemma4_weights_test gemma4_prefill_cli test_gemma4

gemma4_forward_test: tests/test_gemma4_forward.c include/gemma4_forward.h include/gemma4_config.h $(GEMMA4_SRC)/backend/gemma4_layer.h | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) -I$(GEMMA4_SRC)/backend $< -o $(GEMMA4_BUILD_DIR)/test_gemma4_forward
	$(GEMMA4_BUILD_DIR)/test_gemma4_forward

gemma4_weights_test: tests/test_gemma4_weights.c include/gemma4_weights.h include/gemma4_config.h $(GEMMA4_SRC)/backend/gemma4_weights.c | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) $< $(GEMMA4_SRC)/backend/gemma4_weights.c -o $(GEMMA4_BUILD_DIR)/test_gemma4_weights
	$(GEMMA4_BUILD_DIR)/test_gemma4_weights

gemma4_prefill_cli: $(GEMMA4_BUILD_DIR)/gemma4_prefill_cli

$(GEMMA4_BUILD_DIR)/gemma4_prefill_cli: $(GEMMA4_SRC)/backend/gemma4_prefill_cli.c $(GEMMA4_SRC)/backend/gemma4_forward_cpu.c $(GEMMA4_SRC)/backend/gemma4_weights.c include/gemma4_prefill.h include/gemma4_forward.h include/gemma4_weights.h include/gemma4_config.h $(GEMMA4_SRC)/backend/gemma4_layer.h | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) -I$(GEMMA4_SRC)/backend -o $@ $(GEMMA4_SRC)/backend/gemma4_prefill_cli.c $(GEMMA4_SRC)/backend/gemma4_forward_cpu.c $(GEMMA4_SRC)/backend/gemma4_weights.c -lm

# Config freeze, unit tests, real-AOT smoke test and (when an HF oracle
# dump is present) parity. The parity test skips cleanly without one.
test_gemma4: gemma4_forward_test gemma4_weights_test gemma4_prefill_cli
	$(PYTHON) tests/test_gemma4_config.py
	$(PYTHON) tests/test_gemma4_hf_parity.py -v

# ---- Gemma 4 31B Q8_0 Metal engine (Step 2b) ----
GEMMA4_Q8_0_DIR = build/gemma-4-31b/q8_0
GEMMA4_KERNEL_DIR = engines/gemma-4-31b/kernels
GEMMA4_METAL_FLAGS = -O3 -I$(GEMMA4_KERNEL_DIR) -I./include

$(GEMMA4_Q8_0_DIR):
	mkdir -p $@

$(GEMMA4_Q8_0_DIR)/gemma4_kernels.metallib: $(GEMMA4_KERNEL_DIR)/common/gemma4_attention.metal $(GEMMA4_KERNEL_DIR)/common/gemma4_gemm_common.metal $(GEMMA4_KERNEL_DIR)/common/gemma4_gemm_types.metal $(GEMMA4_KERNEL_DIR)/q8_0/gemma4_gemm.metal | $(GEMMA4_Q8_0_DIR)
	xcrun -sdk macosx metal $(GEMMA4_METAL_FLAGS) -c $(GEMMA4_KERNEL_DIR)/common/gemma4_attention.metal -o $(GEMMA4_Q8_0_DIR)/gemma4_attention.air
	xcrun -sdk macosx metal $(GEMMA4_METAL_FLAGS) -c $(GEMMA4_KERNEL_DIR)/common/gemma4_gemm_common.metal -o $(GEMMA4_Q8_0_DIR)/gemma4_gemm_common.air
	xcrun -sdk macosx metal $(GEMMA4_METAL_FLAGS) -c $(GEMMA4_KERNEL_DIR)/q8_0/gemma4_gemm.metal -o $(GEMMA4_Q8_0_DIR)/gemma4_gemm_q8_0.air
	xcrun -sdk macosx metallib $(GEMMA4_Q8_0_DIR)/gemma4_attention.air $(GEMMA4_Q8_0_DIR)/gemma4_gemm_common.air $(GEMMA4_Q8_0_DIR)/gemma4_gemm_q8_0.air -o $@

gemma4_metal_cli: $(GEMMA4_Q8_0_DIR)/gemma4_metal_cli

$(GEMMA4_Q8_0_DIR)/gemma4_metal_cli: $(GEMMA4_SRC)/backend/gemma4_metal_cli.c $(GEMMA4_SRC)/backend/gemma4_engine.c $(GEMMA4_SRC)/backend/gemma4_weights.c $(GEMMA4_SRC)/backend/gemma4_precision_q8_0.c $(GEMMA4_SRC)/backend/metal_bridge_gemma4.m include/gemma4_metal_engine.h include/gemma4_precision.h include/gemma4_forward.h include/gemma4_weights.h include/gemma4_config.h $(GEMMA4_SRC)/backend/gemma4_layer.h $(GEMMA4_Q8_0_DIR)/gemma4_kernels.metallib | $(GEMMA4_Q8_0_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -I$(GEMMA4_SRC)/backend -o $@ $(GEMMA4_SRC)/backend/gemma4_metal_cli.c $(GEMMA4_SRC)/backend/gemma4_engine.c $(GEMMA4_SRC)/backend/gemma4_weights.c $(GEMMA4_SRC)/backend/gemma4_precision_q8_0.c $(GEMMA4_SRC)/backend/metal_bridge_gemma4.m -lm

# Metal Q8_0 prefill/decode parity against the Step 2a FP16 CPU oracle.
# Skips cleanly without the Q8_0 AOT or the built metallib.
.PHONY: gemma4_metal_cli test_gemma4_q8_0
test_gemma4_q8_0: gemma4_prefill_cli gemma4_metal_cli
	$(PYTHON) tests/test_gemma4_q8_0_parity.py -v

# ---- Gemma 4 31B Q4_K_M Metal engine (Step 2c) ----
GEMMA4_Q4_K_M_DIR = build/gemma-4-31b/q4_k_m

$(GEMMA4_Q4_K_M_DIR):
	mkdir -p $@

$(GEMMA4_Q4_K_M_DIR)/gemma4_kernels.metallib: $(GEMMA4_KERNEL_DIR)/common/gemma4_attention.metal $(GEMMA4_KERNEL_DIR)/common/gemma4_gemm_common.metal $(GEMMA4_KERNEL_DIR)/common/gemma4_gemm_types.metal $(GEMMA4_KERNEL_DIR)/q4_k_m/gemma4_gemm.metal | $(GEMMA4_Q4_K_M_DIR)
	xcrun -sdk macosx metal $(GEMMA4_METAL_FLAGS) -c $(GEMMA4_KERNEL_DIR)/common/gemma4_attention.metal -o $(GEMMA4_Q4_K_M_DIR)/gemma4_attention.air
	xcrun -sdk macosx metal $(GEMMA4_METAL_FLAGS) -c $(GEMMA4_KERNEL_DIR)/common/gemma4_gemm_common.metal -o $(GEMMA4_Q4_K_M_DIR)/gemma4_gemm_common.air
	xcrun -sdk macosx metal $(GEMMA4_METAL_FLAGS) -c $(GEMMA4_KERNEL_DIR)/q4_k_m/gemma4_gemm.metal -o $(GEMMA4_Q4_K_M_DIR)/gemma4_gemm_q4_k_m.air
	xcrun -sdk macosx metallib $(GEMMA4_Q4_K_M_DIR)/gemma4_attention.air $(GEMMA4_Q4_K_M_DIR)/gemma4_gemm_common.air $(GEMMA4_Q4_K_M_DIR)/gemma4_gemm_q4_k_m.air -o $@

gemma4_metal_cli_q4_k_m: $(GEMMA4_Q4_K_M_DIR)/gemma4_metal_cli

$(GEMMA4_Q4_K_M_DIR)/gemma4_metal_cli: $(GEMMA4_SRC)/backend/gemma4_metal_cli.c $(GEMMA4_SRC)/backend/gemma4_engine.c $(GEMMA4_SRC)/backend/gemma4_weights.c $(GEMMA4_SRC)/backend/gemma4_precision_q4_k_m.c $(GEMMA4_SRC)/backend/metal_bridge_gemma4.m include/gemma4_metal_engine.h include/gemma4_precision.h include/gemma4_forward.h include/gemma4_weights.h include/gemma4_config.h $(GEMMA4_SRC)/backend/gemma4_layer.h $(GEMMA4_Q4_K_M_DIR)/gemma4_kernels.metallib | $(GEMMA4_Q4_K_M_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -I$(GEMMA4_SRC)/backend -o $@ $(GEMMA4_SRC)/backend/gemma4_metal_cli.c $(GEMMA4_SRC)/backend/gemma4_engine.c $(GEMMA4_SRC)/backend/gemma4_weights.c $(GEMMA4_SRC)/backend/gemma4_precision_q4_k_m.c $(GEMMA4_SRC)/backend/metal_bridge_gemma4.m -lm

# Metal Q4_K_M prefill/decode parity against the Q8_0 Metal engine.
# Skips cleanly without the Q4_K_M AOT or the built metallib.
.PHONY: gemma4_metal_cli_q4_k_m test_gemma4_q4_k_m
test_gemma4_q4_k_m: gemma4_metal_cli gemma4_metal_cli_q4_k_m
	$(PYTHON) tests/test_gemma4_q4_k_m_parity.py -v

# ---- Gemma 4 31B session backends (Step 3a) ----
# UDS session servers on top of the Gemma Metal engine. Defaults to
# sampling (MOIRAE_TEMPERATURE=1.0); build greedy with
#   make gemma4_backend_q4_k_m SAMPLING=-DMOIRAE_TEMPERATURE=0
GEMMA4_BACKEND_SOURCES = $(GEMMA4_SRC)/backend/gemma4_backend.c \
	$(GEMMA4_SRC)/backend/gemma4_engine.c \
	$(GEMMA4_SRC)/backend/gemma4_weights.c \
	$(GEMMA4_SRC)/backend/metal_bridge_gemma4.m \
	$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c \
	$(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
	$(SRC_SHARED)/moirae_sampler.c

$(GEMMA4_Q8_0_DIR)/gemma4_backend: $(GEMMA4_BACKEND_SOURCES) \
		$(GEMMA4_SRC)/backend/gemma4_precision_q8_0.c include/gemma4_metal_engine.h \
		include/gemma4_precision.h include/gemma4_model_config.h \
		include/gemma4_weights.h include/gemma4_config.h \
		$(GEMMA4_SRC)/backend/gemma4_layer.h include/shm_ipc_protocol.h \
		include/qwen_session.h include/moirae_sampler.h \
		$(GENERATION_LIMIT_HEADER) $(GEMMA4_Q8_0_DIR)/gemma4_kernels.metallib | $(GEMMA4_Q8_0_DIR)
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"gemma-4-31b\" -DMOIRAE_CONTEXT_LIMIT=8192u \
		$(LDFLAGS) -I$(GEMMA4_SRC)/backend \
		-DMOIRAE_METALLIB_PATH=\"$(GEMMA4_Q8_0_DIR)/gemma4_kernels.metallib\" \
		$(GEMMA4_BACKEND_SOURCES) \
		$(GEMMA4_SRC)/backend/gemma4_precision_q8_0.c -o $@

$(GEMMA4_Q4_K_M_DIR)/gemma4_backend: $(GEMMA4_BACKEND_SOURCES) \
		$(GEMMA4_SRC)/backend/gemma4_precision_q4_k_m.c include/gemma4_metal_engine.h \
		include/gemma4_precision.h include/gemma4_model_config.h \
		include/gemma4_weights.h include/gemma4_config.h \
		$(GEMMA4_SRC)/backend/gemma4_layer.h include/shm_ipc_protocol.h \
		include/qwen_session.h include/moirae_sampler.h \
		$(GENERATION_LIMIT_HEADER) $(GEMMA4_Q4_K_M_DIR)/gemma4_kernels.metallib | $(GEMMA4_Q4_K_M_DIR)
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"gemma-4-31b\" -DMOIRAE_CONTEXT_LIMIT=8192u \
		$(LDFLAGS) -I$(GEMMA4_SRC)/backend \
		-DMOIRAE_METALLIB_PATH=\"$(GEMMA4_Q4_K_M_DIR)/gemma4_kernels.metallib\" \
		$(GEMMA4_BACKEND_SOURCES) \
		$(GEMMA4_SRC)/backend/gemma4_precision_q4_k_m.c -o $@

.PHONY: gemma4_backend_q8_0 gemma4_backend_q4_k_m
gemma4_backend_q8_0: $(GEMMA4_Q8_0_DIR)/gemma4_backend
gemma4_backend_q4_k_m: $(GEMMA4_Q4_K_M_DIR)/gemma4_backend

# Greedy Q4_K_M backend for the deterministic session test.
$(GEMMA4_Q4_K_M_DIR)/gemma4_backend_greedy: $(GEMMA4_BACKEND_SOURCES) \
		$(GEMMA4_SRC)/backend/gemma4_precision_q4_k_m.c include/gemma4_metal_engine.h \
		include/gemma4_precision.h include/gemma4_model_config.h \
		include/gemma4_weights.h include/gemma4_config.h \
		$(GEMMA4_SRC)/backend/gemma4_layer.h include/shm_ipc_protocol.h \
		include/qwen_session.h include/moirae_sampler.h \
		$(GENERATION_LIMIT_HEADER) $(GEMMA4_Q4_K_M_DIR)/gemma4_kernels.metallib | $(GEMMA4_Q4_K_M_DIR)
	$(CC) $(CFLAGS) -DMOIRAE_TEMPERATURE=0 -DMOIRAE_MODEL_ID=\"gemma-4-31b\" \
		-DMOIRAE_CONTEXT_LIMIT=8192u $(LDFLAGS) -I$(GEMMA4_SRC)/backend \
		-DMOIRAE_METALLIB_PATH=\"$(GEMMA4_Q4_K_M_DIR)/gemma4_kernels.metallib\" \
		$(GEMMA4_BACKEND_SOURCES) \
		$(GEMMA4_SRC)/backend/gemma4_precision_q4_k_m.c -o $@

# End-to-end session test: drives the greedy Q4_K_M backend through the
# real QwenSession/UDS protocol and checks the generated tokens.
# Skips cleanly without the Q4_K_M AOT.
.PHONY: test_gemma4_backend
test_gemma4_backend: $(GEMMA4_Q4_K_M_DIR)/gemma4_backend_greedy
	@if [ ! -f /tmp/gemma4-31B-it-q4_k_m.aot ]; then echo "test_gemma4_backend: Q4_K_M AOT not present, skipping"; exit 0; fi
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"gemma-4-31b\" -DMOIRAE_CONTEXT_LIMIT=8192u \
		-I$(GEMMA4_SRC)/backend tests/test_gemma4_backend_session.c \
		$(SRC_SHARED)/qwen_session.c $(SRC_SHARED)/uds_server.c \
		$(SRC_SHARED)/uds_client.c -o $(GEMMA4_Q4_K_M_DIR)/test_gemma4_backend_session
	$(GEMMA4_Q4_K_M_DIR)/test_gemma4_backend_session \
		$(GEMMA4_Q4_K_M_DIR)/gemma4_backend_greedy /tmp/gemma4-31B-it-q4_k_m.aot

# ---- Gemma 4 31B frontends and session tools (Step 3b) ----
# Shared BPE frontends, built with Gemma flags and the generated
# gemma_tokens.c control-token table.
GEMMA4_CFLAGS = -DMOIRAE_MODEL_ID=\"gemma-4-31b\" \
	-DMOIRAE_MODEL_AOT_ROOT=\"gemma-4-31b\" \
	-DMOIRAE_CONTEXT_LIMIT=8192u -DMOIRAE_RMS_NORM_EPS=1e-6f \
	-DMOIRAE_EOS_TOKEN=1u -DMOIRAE_ALT_EOS_TOKEN=1u \
	-DMOIRAE_GEMMA_CHAT_TEMPLATE=1 \
	-DMOIRAE_WEIGHTS_ENV=\"MOIRAE_GEMMA4_WEIGHTS\" \
	-DMOIRAE_VOCAB_AOT_FILE=\"gemma_vocab_aot.bin\" \
	-DMOIRAE_SESSION_LINK_FAMILY=\"gemma-4-31b\"

gemma4_input_frontend: $(SRC_QWEN)/frontend/input_qwen.c \
		$(GEMMA4_SRC)/frontend/gemma_tokens.c \
		include/qwen_model_config.h include/input_protocol.h | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) $(GEMMA4_CFLAGS) -I$(SRC_QWEN)/frontend \
		$(SRC_QWEN)/frontend/input_qwen.c \
		$(GEMMA4_SRC)/frontend/gemma_tokens.c \
		$(ANANKE_BPE) \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c \
		$(SRC_SHARED)/qwen_session.c \
		-o $(GEMMA4_BUILD_DIR)/gemma4_input_frontend

gemma4_output_frontend: $(SRC_QWEN)/frontend/output_qwen.c \
		$(GEMMA4_SRC)/frontend/gemma_tokens.c \
		include/qwen_model_config.h | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) $(GEMMA4_CFLAGS) -I$(SRC_QWEN)/frontend \
		$(SRC_QWEN)/frontend/output_qwen.c \
		$(GEMMA4_SRC)/frontend/gemma_tokens.c \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c \
		$(SRC_SHARED)/uds_server.c $(SRC_SHARED)/qwen_session.c \
		-o $(GEMMA4_BUILD_DIR)/gemma4_output_frontend

gemma4_session_create: tools/qwen_session_create.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) $(GEMMA4_CFLAGS) tools/qwen_session_create.c \
		shared/qwen_session.c -o $(GEMMA4_BUILD_DIR)/gemma4_session_create

gemma4_session_status: tools/qwen_session_status.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) $(GEMMA4_CFLAGS) tools/qwen_session_status.c \
		shared/qwen_session.c -o $(GEMMA4_BUILD_DIR)/gemma4_session_status

gemma4_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c \
		include/shm_ipc_protocol.h include/qwen_session.h \
		include/qwen_model_config.h | $(GEMMA4_BUILD_DIR)
	$(CC) $(CFLAGS) $(GEMMA4_CFLAGS) tools/qwen_shutdown.c \
		$(SRC_SHARED)/uds_client.c shared/qwen_session.c \
		-o $(GEMMA4_BUILD_DIR)/gemma4_shutdown

.PHONY: gemma4_input_frontend gemma4_output_frontend gemma4_session_create \
	gemma4_session_status gemma4_shutdown
	@if [ ! -f /tmp/gemma4-31B-it-q4_k_m.aot ]; then echo "test_gemma4_backend: Q4_K_M AOT not present, skipping"; exit 0; fi
	$(CC) $(CFLAGS) -DMOIRAE_MODEL_ID=\"gemma-4-31b\" -DMOIRAE_CONTEXT_LIMIT=8192u \
		-I$(GEMMA4_SRC)/backend tests/test_gemma4_backend_session.c \
		$(SRC_SHARED)/qwen_session.c $(SRC_SHARED)/uds_server.c \
		$(SRC_SHARED)/uds_client.c -o $(GEMMA4_Q4_K_M_DIR)/test_gemma4_backend_session
	$(GEMMA4_Q4_K_M_DIR)/test_gemma4_backend_session \
		$(GEMMA4_Q4_K_M_DIR)/gemma4_backend_greedy /tmp/gemma4-31B-it-q4_k_m.aot

# ---- Kanana-2 30B (DeepSeek-V3-style MLA + MoE, FP16) ----
$(KANANA_FP16_DIR):
	mkdir -p $@

KANANA_CFLAGS = -DMOIRAE_MODEL_ID=\"kanana-2-30b-a3b\" \
	-DMOIRAE_MODEL_AOT_ROOT=\"kanana-2-30b-a3b/fp16\" \
	-DMOIRAE_CONTEXT_LIMIT=32768u -DMOIRAE_RMS_NORM_EPS=1e-6f \
	-DMOIRAE_EOS_TOKEN=128010u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_KANANA_CHAT_TEMPLATE=1 \
	-DMOIRAE_WEIGHTS_ENV=\"MOIRAE_KANANA_WEIGHTS\" \
	-DMOIRAE_SESSION_LINK_FAMILY=\"kanana-2-30b-a3b\"

$(KANANA_FP16_DIR)/kanana_kernels.metallib: engines/kanana-2-30b-a3b/kernels/kanana.metal shared/kernels/moirae_kquant.metal | $(KANANA_FP16_DIR)
	xcrun -sdk macosx metal -O3 -I./shared/kernels -c $< -o $(KANANA_FP16_DIR)/kanana.air
	xcrun -sdk macosx metallib $(KANANA_FP16_DIR)/kanana.air -o $@

$(KANANA_FP16_DIR)/kanana_kernels_metal4.metallib: engines/kanana-2-30b-a3b/kernels/kanana.metal shared/kernels/moirae_kquant.metal | $(KANANA_FP16_DIR)
	xcrun -sdk macosx metal -std=metal4.0 -DKANANA_METAL4 -O3 -I./shared/kernels -c $< -o $(KANANA_FP16_DIR)/kanana_metal4.air
	xcrun -sdk macosx metallib $(KANANA_FP16_DIR)/kanana_metal4.air -o $@

kanana_kernels: $(KANANA_FP16_DIR)/kanana_kernels.metallib \
	$(KANANA_FP16_DIR)/kanana_kernels_metal4.metallib

$(KANANA_BUILD_DIR)/kanana_contract: engines/kanana-2-30b-a3b/backend/kanana_contract.c \
		engines/kanana-2-30b-a3b/backend/kanana_weights.c include/kanana_config.h include/kanana_weights.h | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) engines/kanana-2-30b-a3b/backend/kanana_contract.c \
		engines/kanana-2-30b-a3b/backend/kanana_weights.c -o $@

kanana_contract: $(KANANA_BUILD_DIR)/kanana_contract

kanana_session_create: tools/qwen_session_create.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) $< shared/qwen_session.c -o $(KANANA_BUILD_DIR)/kanana_session_create

kanana_session_status: tools/qwen_session_status.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) $< shared/qwen_session.c -o $(KANANA_BUILD_DIR)/kanana_session_status

kanana_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) tools/qwen_shutdown.c $(SRC_SHARED)/uds_client.c \
		shared/qwen_session.c -o $(KANANA_BUILD_DIR)/kanana_shutdown

kanana_input_frontend: $(SRC_QWEN)/frontend/input_qwen.c engines/kanana-2-30b-a3b/frontend/kanana_tokens.c | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) -I$(SRC_QWEN)/frontend $^ $(ANANKE_BPE) $(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c -o $(KANANA_BUILD_DIR)/kanana_input_frontend

kanana_output_frontend: $(SRC_QWEN)/frontend/output_qwen.c engines/kanana-2-30b-a3b/frontend/kanana_tokens.c | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) -I$(SRC_QWEN)/frontend $^ \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/uds_server.c \
		$(SRC_SHARED)/qwen_session.c -o $(KANANA_BUILD_DIR)/kanana_output_frontend

$(KANANA_FP16_DIR)/kanana_backend: engines/kanana-2-30b-a3b/backend/kanana_engine.c \
		engines/kanana-2-30b-a3b/backend/kanana_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/kanana-2-30b-a3b/backend/metal_bridge_kanana.m \
		include/kanana_config.h include/kanana_weights.h include/kanana_metal.h $(GENERATION_LIMIT_HEADER) \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(KANANA_FP16_DIR)/kanana_kernels.metallib \
		$(KANANA_FP16_DIR)/kanana_kernels_metal4.metallib | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) \
		engines/kanana-2-30b-a3b/backend/kanana_engine.c \
		engines/kanana-2-30b-a3b/backend/kanana_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/kanana-2-30b-a3b/backend/metal_bridge_kanana.m \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(LDFLAGS) -o $@

# The Q8_0 and Q4_K_M backends are the same program with another default weight
# directory; they load the kernels built for FP16, which include the quantized ones.
$(KANANA_BUILD_DIR)/q8_0/kanana_backend: $(KANANA_FP16_DIR)/kanana_backend
	mkdir -p $(KANANA_BUILD_DIR)/q8_0
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) -DKANANA_PRECISION=\"q8_0\" \
		engines/kanana-2-30b-a3b/backend/kanana_engine.c \
		engines/kanana-2-30b-a3b/backend/kanana_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/kanana-2-30b-a3b/backend/metal_bridge_kanana.m \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(LDFLAGS) -o $@

$(KANANA_BUILD_DIR)/q4_k_m/kanana_backend: $(KANANA_FP16_DIR)/kanana_backend
	mkdir -p $(KANANA_BUILD_DIR)/q4_k_m
	$(CC) $(CFLAGS) $(KANANA_CFLAGS) -DKANANA_PRECISION=\"q4_k_m\" \
		engines/kanana-2-30b-a3b/backend/kanana_engine.c \
		engines/kanana-2-30b-a3b/backend/kanana_weights.c $(SRC_SHARED)/moirae_sampler.c \
		engines/kanana-2-30b-a3b/backend/metal_bridge_kanana.m \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		$(LDFLAGS) -o $@

kanana_backend: $(KANANA_FP16_DIR)/kanana_backend $(KANANA_BUILD_DIR)/q8_0/kanana_backend $(KANANA_BUILD_DIR)/q4_k_m/kanana_backend

kanana_all: kanana_kernels kanana_contract kanana_backend kanana_session_create kanana_session_status kanana_shutdown kanana_input_frontend kanana_output_frontend

test_kanana_contract: tests/test_kanana_contract.c include/kanana_config.h | $(KANANA_FP16_DIR)
	$(CC) $(CFLAGS) $< -o $(KANANA_BUILD_DIR)/test_kanana_contract
	$(KANANA_BUILD_DIR)/test_kanana_contract
	cd $(ANANKE) && python3 tests/test_convert_kanana_safetensors_aot.py

# Requires the local AOT weights, vocabulary and oracles captured by
# tools/kanana_export/capture_hf_oracle.py.
test_kanana_oracle: kanana_all
	python3 tests/test_greedy_oracle.py --engine kanana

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

$(DEEPSEEK_FP16_DIR)/deepseek_kernels.metallib: $(DEEPSEEK_COMMON_KERNEL_SOURCES) $(DEEPSEEK_FP16_GEMM_SOURCE) | $(DEEPSEEK_FP16_DIR)
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_attention.metal -o $(DEEPSEEK_FP16_DIR)/deepseek_attention.air
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_common.metal -o $(DEEPSEEK_FP16_DIR)/deepseek_gemm_common.air
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_FP16_GEMM_SOURCE) -o $(DEEPSEEK_FP16_DIR)/deepseek_gemm_fp16.air
	xcrun -sdk macosx metallib $(DEEPSEEK_FP16_DIR)/deepseek_attention.air $(DEEPSEEK_FP16_DIR)/deepseek_gemm_common.air $(DEEPSEEK_FP16_DIR)/deepseek_gemm_fp16.air -o $@

$(DEEPSEEK_FP16_DIR)/deepseek_kernels_metal4.metallib: $(DEEPSEEK_COMMON_KERNEL_SOURCES) $(DEEPSEEK_FP16_GEMM_SOURCE) | $(DEEPSEEK_FP16_DIR)
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_attention.metal -o $(DEEPSEEK_FP16_DIR)/deepseek_attention_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_common.metal -o $(DEEPSEEK_FP16_DIR)/deepseek_gemm_common_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_FP16_GEMM_SOURCE) -o $(DEEPSEEK_FP16_DIR)/deepseek_gemm_fp16_metal4.air
	xcrun -sdk macosx metallib $(DEEPSEEK_FP16_DIR)/deepseek_attention_metal4.air $(DEEPSEEK_FP16_DIR)/deepseek_gemm_common_metal4.air $(DEEPSEEK_FP16_DIR)/deepseek_gemm_fp16_metal4.air -o $@

$(DEEPSEEK_Q8_0_DIR)/deepseek_kernels.metallib: $(DEEPSEEK_COMMON_KERNEL_SOURCES) $(DEEPSEEK_Q8_0_GEMM_SOURCE) | $(DEEPSEEK_Q8_0_DIR)
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_attention.metal -o $(DEEPSEEK_Q8_0_DIR)/deepseek_attention.air
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_common.metal -o $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_common.air
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_Q8_0_GEMM_SOURCE) -o $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_q8_0.air
	xcrun -sdk macosx metallib $(DEEPSEEK_Q8_0_DIR)/deepseek_attention.air $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_common.air $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_q8_0.air -o $@

$(DEEPSEEK_Q8_0_DIR)/deepseek_kernels_metal4.metallib: $(DEEPSEEK_COMMON_KERNEL_SOURCES) $(DEEPSEEK_Q8_0_GEMM_SOURCE) | $(DEEPSEEK_Q8_0_DIR)
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_attention.metal -o $(DEEPSEEK_Q8_0_DIR)/deepseek_attention_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_common.metal -o $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_common_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_Q8_0_GEMM_SOURCE) -o $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_q8_0_metal4.air
	xcrun -sdk macosx metallib $(DEEPSEEK_Q8_0_DIR)/deepseek_attention_metal4.air $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_common_metal4.air $(DEEPSEEK_Q8_0_DIR)/deepseek_gemm_q8_0_metal4.air -o $@

$(DEEPSEEK_Q4_K_M_DIR)/deepseek_kernels.metallib: $(DEEPSEEK_COMMON_KERNEL_SOURCES) $(DEEPSEEK_Q4_K_M_GEMM_SOURCE) | $(DEEPSEEK_Q4_K_M_DIR)
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_attention.metal -o $(DEEPSEEK_Q4_K_M_DIR)/deepseek_attention.air
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_common.metal -o $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_common.air
	xcrun -sdk macosx metal -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_Q4_K_M_GEMM_SOURCE) -o $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_q4_k_m.air
	xcrun -sdk macosx metallib $(DEEPSEEK_Q4_K_M_DIR)/deepseek_attention.air $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_common.air $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_q4_k_m.air -o $@

$(DEEPSEEK_Q4_K_M_DIR)/deepseek_kernels_metal4.metallib: $(DEEPSEEK_COMMON_KERNEL_SOURCES) $(DEEPSEEK_Q4_K_M_GEMM_SOURCE) | $(DEEPSEEK_Q4_K_M_DIR)
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_attention.metal -o $(DEEPSEEK_Q4_K_M_DIR)/deepseek_attention_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_KERNEL_DIR)/common/deepseek_gemm_common.metal -o $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_common_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR -O3 -I$(DEEPSEEK_KERNEL_DIR) -c $(DEEPSEEK_Q4_K_M_GEMM_SOURCE) -o $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_q4_k_m_metal4.air
	xcrun -sdk macosx metallib $(DEEPSEEK_Q4_K_M_DIR)/deepseek_attention_metal4.air $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_common_metal4.air $(DEEPSEEK_Q4_K_M_DIR)/deepseek_gemm_q4_k_m_metal4.air -o $@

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
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) \
		$(FP16_DIR)/qwen_kernels.metallib $(FP16_DIR)/qwen_kernels_metal4.metallib | $(FP16_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_fp16.c \
		-o $@

$(Q8_0_DIR)/qwen_backend: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q8_0.c include/qwen_precision.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) \
		$(Q8_0_DIR)/qwen_kernels.metallib $(Q8_0_DIR)/qwen_kernels_metal4.metallib | $(Q8_0_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q8_0.c \
		-o $@

qwen_backend_fp16: $(FP16_DIR)/qwen_backend

DEEPSEEK_CFLAGS = -DMOIRAE_MODEL_ID=\"deepseek-r1-distill-qwen-32b\" \
	-DMOIRAE_MODEL_AOT_ROOT=\"deepseek-r1-distill-qwen-32b\" \
	-DMOIRAE_CONTEXT_LIMIT=131072u -DMOIRAE_RMS_NORM_EPS=1e-5f \
	-DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX -DMOIRAE_DEEPSEEK_CHAT_TEMPLATE=1 \
	-DMOIRAE_METALLIB_PATH=\"$(DEEPSEEK_FP16_DIR)/deepseek_kernels.metallib\" \
	-DMOIRAE_METALLIB_METAL4_PATH=\"$(DEEPSEEK_FP16_DIR)/deepseek_kernels_metal4.metallib\" \
	-DMOIRAE_WEIGHTS_ENV=\"MOIRAE_DEEPSEEK_WEIGHTS\" \
	-DMOIRAE_SESSION_LINK_FAMILY=\"deepseek-r1-distill-qwen-32b\"

$(DEEPSEEK_FP16_DIR)/deepseek_backend: $(DEEPSEEK_BACKEND_SOURCES) \
		$(SRC_DEEPSEEK)/backend/deepseek_precision_fp16.c include/qwen_model_config.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) $(DEEPSEEK_FP16_DIR)/deepseek_kernels.metallib \
		$(DEEPSEEK_FP16_DIR)/deepseek_kernels_metal4.metallib | $(DEEPSEEK_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) $(LDFLAGS) \
		$(DEEPSEEK_BACKEND_SOURCES) $(SRC_DEEPSEEK)/backend/deepseek_precision_fp16.c -o $@

deepseek_backend_fp16: $(DEEPSEEK_FP16_DIR)/deepseek_backend

$(DEEPSEEK_Q8_0_DIR)/deepseek_backend: $(DEEPSEEK_BACKEND_SOURCES) \
		$(SRC_DEEPSEEK)/backend/deepseek_precision_q8_0.c include/qwen_model_config.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) $(DEEPSEEK_Q8_0_DIR)/deepseek_kernels.metallib \
		$(DEEPSEEK_Q8_0_DIR)/deepseek_kernels_metal4.metallib | $(DEEPSEEK_Q8_0_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) $(LDFLAGS) \
		$(DEEPSEEK_BACKEND_SOURCES) $(SRC_DEEPSEEK)/backend/deepseek_precision_q8_0.c -o $@

deepseek_backend_q8_0: $(DEEPSEEK_Q8_0_DIR)/deepseek_backend

$(DEEPSEEK_Q4_K_M_DIR)/deepseek_backend: $(DEEPSEEK_BACKEND_SOURCES) \
		$(SRC_DEEPSEEK)/backend/deepseek_precision_q4_k_m.c include/qwen_model_config.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) $(DEEPSEEK_Q4_K_M_DIR)/deepseek_kernels.metallib \
		$(DEEPSEEK_Q4_K_M_DIR)/deepseek_kernels_metal4.metallib | $(DEEPSEEK_Q4_K_M_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) $(LDFLAGS) \
		$(DEEPSEEK_BACKEND_SOURCES) $(SRC_DEEPSEEK)/backend/deepseek_precision_q4_k_m.c -o $@

deepseek_backend_q4_k_m: $(DEEPSEEK_Q4_K_M_DIR)/deepseek_backend

$(DEEPSEEK_FP16_DIR)/deepseek_backend_validate: $(DEEPSEEK_BACKEND_SOURCES) \
		$(SRC_DEEPSEEK)/backend/deepseek_precision_fp16.c include/qwen_model_config.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) $(DEEPSEEK_FP16_DIR)/deepseek_kernels.metallib \
		$(DEEPSEEK_FP16_DIR)/deepseek_kernels_metal4.metallib | $(DEEPSEEK_FP16_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) -DQWEN_Q4_K64_VALIDATION $(LDFLAGS) \
		$(DEEPSEEK_BACKEND_SOURCES) $(SRC_DEEPSEEK)/backend/deepseek_precision_fp16.c -o $@

deepseek_backend_validate: $(DEEPSEEK_FP16_DIR)/deepseek_backend_validate

qwen_backend_q8_0: $(Q8_0_DIR)/qwen_backend

$(Q4_K_M_DIR)/qwen_backend: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m.c include/qwen_precision.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) \
		$(Q4_K_M_DIR)/qwen_kernels.metallib $(Q4_K_M_DIR)/qwen_kernels_metal4.metallib | $(Q4_K_M_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) \
		$(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m.c \
		-o $@

qwen_backend_q4_k_m: $(Q4_K_M_DIR)/qwen_backend

$(Q4_K_M_DIR)/qwen_backend_validate: $(QWEN_BACKEND_SOURCES) \
		$(SRC_QWEN)/backend/qwen_precision_q4_k_m.c include/qwen_precision.h \
		include/metal_bridge.h include/qwen_weights.h include/shm_ipc_protocol.h \
		include/qwen_session.h $(GENERATION_LIMIT_HEADER) \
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
		include/shm_ipc_protocol.h include/qwen_session.h $(GENERATION_LIMIT_HEADER) \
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
		include/shm_ipc_protocol.h include/qwen_session.h $(GENERATION_LIMIT_HEADER) \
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
		include/shm_ipc_protocol.h include/qwen_session.h $(GENERATION_LIMIT_HEADER) \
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

test_deepseek_session: tests/test_qwen_session.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(DEEPSEEK_BUILD_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) tests/test_qwen_session.c shared/qwen_session.c \
		-o $(DEEPSEEK_BUILD_DIR)/test_deepseek_session
	$(DEEPSEEK_BUILD_DIR)/test_deepseek_session

# Compares the C BPE tokenizer with the reference `tokenizers` library for every
# ~/.moirae/models/*/tokenizer.json (pass others with --tokenizer).
build/bpe_tokenize_cli: tests/bpe_tokenize_cli.c $(ANANKE_BPE) $(ANANKE)/include/ananke_tokenizer.h \
		$(SRC_SHARED)/shm_utils.c include/moirae_bpe.h include/shm_ipc_protocol.h include/qwen_model_config.h | prep
	mkdir -p build
	$(CC) $(CFLAGS) -DMOIRAE_CONTEXT_LIMIT=131072u tests/bpe_tokenize_cli.c $(ANANKE_BPE) $(SRC_SHARED)/shm_utils.c \
		-o build/bpe_tokenize_cli

test_bpe_tokenizer: build/bpe_tokenize_cli
	python3 tests/test_bpe_tokenizer.py

muse_tokenizer_cli: tests/muse_tokenizer_cli.c $(ANANKE_BPE) \
		engines/muse-glimmer/frontend/muse_tokens.c engines/muse-glimmer/frontend/muse_tokens.h \
		$(ANANKE)/include/ananke_tokenizer.h | prep
	$(CC) $(CFLAGS) -Iengines/muse-glimmer/frontend \
		tests/muse_tokenizer_cli.c engines/muse-glimmer/frontend/muse_tokens.c \
		$(ANANKE_BPE) $(SRC_SHARED)/shm_utils.c -o build/muse_tokenizer_cli

# Muse Glimmer 1.5's multimodal backend, frontends and session tools. They
# consume the streamed AOT weights/vocabulary and use the ordinary qwen session
# history ABI.
MUSE_MODEL = muse-glimmer-1.5-30b
MUSE_KIVI_MODEL = muse-glimmer-1.5-30b-kivi8-g128
MUSE_W4A8_MODEL = muse-glimmer-1.5-30b-w4a8
ifeq ($(MUSE_KIVI8_G128),1)
MUSE_MODEL = $(MUSE_KIVI_MODEL)
MUSE_CACHE_FLAGS = -DMUSE_KIVI -DMOIRAE_SESSION_LINK_SIZE=\"30b-kivi8-g128\"
MUSE_CACHE_DEPS = include/kivi_g128.h $(MUSE_SRC)/kernels/muse_kivi.metal
endif
# W4A8: INT8 activations on the INT4 weights, with the ordinary FP16 K/V cache. Its kernels need the
# Metal 4 tensor products, so only that library has them.
ifeq ($(MUSE_W4A8),1)
ifeq ($(MUSE_KIVI8_G128),1)
$(error MUSE_W4A8 keeps the FP16 K/V cache; build it without MUSE_KIVI8_G128)
endif
MUSE_MODEL = $(MUSE_W4A8_MODEL)
MUSE_CACHE_FLAGS = -DMUSE_W4A8 -DMOIRAE_SESSION_LINK_SIZE=\"30b-w4a8\"
MUSE_CACHE_DEPS = include/muse_w4a8.h $(MUSE_SRC)/kernels/muse_w4a8.metal
MUSE_W4A8_AIR = $(MUSE_DIR)/muse_w4a8_metal4.air
endif
# Prompt attention on the Metal 4 tensor products, in the Metal 4 libraries only.
MUSE_FLASH_TENSOR = $(MUSE_SRC)/kernels/muse_flash_tensor.metal
MUSE_DIR = build/$(MUSE_MODEL)/q4_k
MUSE_SRC = engines/muse-glimmer
MUSE_GRANITE_SRC = engines/granite-4.2
MUSE_GRANITE_KERNEL_DIR = $(MUSE_GRANITE_SRC)/kernels
MUSE_FLAGS = -DMOIRAE_MODEL_ID=\"$(MUSE_MODEL)\" $(MUSE_CACHE_FLAGS) \
	-DMOIRAE_MODEL_AOT_ROOT=\"muse-glimmer-1.5-30b\" \
	-DMOIRAE_ROLLBACK_CHECKPOINT \
	-DMOIRAE_CONTEXT_LIMIT=1048576u \
	-DMOIRAE_EOS_TOKEN=200008u -DMOIRAE_ALT_EOS_TOKEN=200001u \
	-DMOIRAE_SESSION_LINK_FAMILY=\"muse-glimmer-1.5\" \
	-I$(MUSE_SRC)/frontend
MUSE_TOOLS = muse_session_create muse_session_status muse_shutdown \
	muse_input_frontend muse_output_frontend
MUSE_BACKEND_SOURCES = $(MUSE_SRC)/backend/muse_engine.c \
	$(MUSE_SRC)/backend/muse_weights.c $(MUSE_SRC)/backend/muse_forward.c \
	$(MUSE_SRC)/backend/muse_vision.c $(MUSE_SRC)/backend/muse_images.c \
	$(MUSE_SRC)/backend/muse_precision_q4_k.c \
	$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m $(SRC_SHARED)/shm_utils.c \
	$(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c \
	$(SRC_SHARED)/moirae_sampler.c $(SRC_SHARED)/qwen_session.c \
	$(SRC_SHARED)/kv_cache_limit.c
MUSE_HEADERS = include/muse_config.h include/muse_weights.h include/muse_forward.h $(MUSE_CACHE_DEPS) \
	include/muse_image.h include/muse_image_prep.h include/muse_vision.h \
	include/muse_video_prep.h include/muse_images.h \
	include/metal_bridge.h include/qwen_session.h include/qwen_model_config.h \
	include/moirae_sampler.h include/moirae_generation_limit.h include/moirae_memory.h include/prefill_progress.h \
	include/shm_ipc_protocol.h include/mamba_checkpoint.h include/kv_cache_limit.h
MUSE_METAL_FLAGS = -O3 -I$(MUSE_GRANITE_KERNEL_DIR) -I./include -DGRANITE_8B -DMUSE_30B $(MUSE_CACHE_FLAGS)
MUSE_CFLAGS = $(MUSE_FLAGS) -DMUSE_30B -DGRANITE_8B \
	-DMOIRAE_WEIGHTS_ENV=\"MOIRAE_MUSE_WEIGHTS\"
MUSE_TINY_DIR = build/muse_tiny/fp16
MUSE_TINY_METAL_FLAGS = -O3 -I$(MUSE_GRANITE_KERNEL_DIR) -I./include \
	-DGRANITE_8B -DMUSE_TINY

$(MUSE_DIR):
	mkdir -p $@

$(MUSE_DIR)/muse_session_create: tools/qwen_session_create.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(MUSE_DIR)
	$(CC) $(CFLAGS) $(MUSE_FLAGS) tools/qwen_session_create.c shared/qwen_session.c -o $@

$(MUSE_DIR)/muse_session_status: tools/qwen_session_status.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(MUSE_DIR)
	$(CC) $(CFLAGS) $(MUSE_FLAGS) tools/qwen_session_status.c shared/qwen_session.c -o $@

$(MUSE_DIR)/muse_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(MUSE_DIR)
	$(CC) $(CFLAGS) $(MUSE_FLAGS) tools/qwen_shutdown.c shared/uds_client.c \
		shared/qwen_session.c -o $@

$(MUSE_DIR)/muse_input_frontend: $(MUSE_SRC)/frontend/input_muse.c \
		$(MUSE_SRC)/frontend/muse_image_prep.c \
		$(MUSE_SRC)/frontend/muse_video_prep.c \
		engines/qwen3.5/frontend/qwen3_5_image_decode.c \
		engines/qwen3.5/frontend/qwen3_5_video_decode.m \
		$(MUSE_SRC)/frontend/muse_tokens.c $(MUSE_SRC)/frontend/muse_tokens.h \
		include/input_protocol.h include/qwen_model_config.h \
		include/muse_image.h include/muse_image_prep.h \
		include/muse_video_prep.h include/qwen3_5_video_decode.h \
		$(ANANKE)/include/moirae_chat_templates.h \
		$(ANANKE)/include/ananke_tokenizer.h | $(MUSE_DIR)
	$(CC) $(CFLAGS) $(MUSE_FLAGS) $(MUSE_SRC)/frontend/input_muse.c \
		$(MUSE_SRC)/frontend/muse_image_prep.c \
		$(MUSE_SRC)/frontend/muse_video_prep.c \
		engines/qwen3.5/frontend/qwen3_5_image_decode.c \
		engines/qwen3.5/frontend/qwen3_5_video_decode.m \
		$(MUSE_SRC)/frontend/muse_tokens.c $(ANANKE_BPE) shared/shm_utils.c \
		shared/uds_client.c shared/qwen_session.c \
		-framework ImageIO -framework CoreGraphics -framework CoreFoundation \
		-framework AVFoundation -framework CoreMedia -framework CoreVideo \
		-framework Foundation -o $@

$(MUSE_DIR)/muse_output_frontend: $(MUSE_SRC)/frontend/output_muse.c \
		$(MUSE_SRC)/frontend/muse_tokens.c $(MUSE_SRC)/frontend/muse_tokens.h \
		include/qwen_model_config.h include/shm_ipc_protocol.h \
		$(ANANKE)/include/moirae_wire.h | $(MUSE_DIR)
	$(CC) $(CFLAGS) $(MUSE_FLAGS) $(MUSE_SRC)/frontend/output_muse.c \
		$(MUSE_SRC)/frontend/muse_tokens.c shared/shm_utils.c shared/uds_client.c \
		shared/uds_server.c shared/qwen_session.c -o $@

muse_frontends: $(foreach tool,$(MUSE_TOOLS),$(MUSE_DIR)/$(tool))
.PHONY: muse_frontends

$(MUSE_DIR)/muse_glimmer_kernels.metallib: \
		include/muse_config.h $(MUSE_CACHE_DEPS) \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/q4_k_m/granite_gemm.metal \
		engines/qwen3.5/kernels/qwen3_5_vision.metal \
		$(MUSE_SRC)/kernels/muse_glimmer.metal | $(MUSE_DIR)
	xcrun -sdk macosx metal $(MUSE_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $(MUSE_DIR)/granite_attention.air
	xcrun -sdk macosx metal $(MUSE_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $(MUSE_DIR)/granite_gemm_common.air
	xcrun -sdk macosx metal $(MUSE_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/q4_k_m/granite_gemm.metal -o $(MUSE_DIR)/granite_gemm.air
	xcrun -sdk macosx metal $(MUSE_METAL_FLAGS) -c engines/qwen3.5/kernels/qwen3_5_vision.metal -o $(MUSE_DIR)/muse_vision.air
	xcrun -sdk macosx metal $(MUSE_METAL_FLAGS) -c $(MUSE_SRC)/kernels/muse_glimmer.metal -o $(MUSE_DIR)/muse_glimmer.air
	xcrun -sdk macosx metallib $(MUSE_DIR)/granite_attention.air $(MUSE_DIR)/granite_gemm_common.air \
		$(MUSE_DIR)/granite_gemm.air $(MUSE_DIR)/muse_vision.air \
		$(MUSE_DIR)/muse_glimmer.air -o $@

$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib: \
		include/muse_config.h $(MUSE_CACHE_DEPS) \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/q4_k_m/granite_gemm.metal \
		engines/qwen3.5/kernels/qwen3_5_vision.metal \
		$(MUSE_SRC)/kernels/muse_glimmer.metal $(MUSE_FLASH_TENSOR) | $(MUSE_DIR)
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $(MUSE_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $(MUSE_DIR)/granite_attention_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $(MUSE_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $(MUSE_DIR)/granite_gemm_common_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $(MUSE_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/q4_k_m/granite_gemm.metal -o $(MUSE_DIR)/granite_gemm_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 $(MUSE_METAL_FLAGS) -c engines/qwen3.5/kernels/qwen3_5_vision.metal -o $(MUSE_DIR)/muse_vision_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 $(MUSE_METAL_FLAGS) -c $(MUSE_SRC)/kernels/muse_glimmer.metal -o $(MUSE_DIR)/muse_glimmer_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 $(MUSE_METAL_FLAGS) -c $(MUSE_FLASH_TENSOR) -o $(MUSE_DIR)/muse_flash_tensor_metal4.air
	$(if $(MUSE_W4A8_AIR),xcrun -sdk macosx metal -std=metal4.0 $(MUSE_METAL_FLAGS) -c $(MUSE_SRC)/kernels/muse_w4a8.metal -o $(MUSE_W4A8_AIR))
	xcrun -sdk macosx metallib $(MUSE_DIR)/granite_attention_metal4.air $(MUSE_DIR)/granite_gemm_common_metal4.air \
		$(MUSE_DIR)/granite_gemm_metal4.air $(MUSE_DIR)/muse_vision_metal4.air \
		$(MUSE_DIR)/muse_glimmer_metal4.air $(MUSE_DIR)/muse_flash_tensor_metal4.air $(MUSE_W4A8_AIR) -o $@

$(MUSE_DIR)/muse_glimmer_backend: $(MUSE_BACKEND_SOURCES) $(MUSE_HEADERS) \
		$(MUSE_DIR)/muse_glimmer_kernels.metallib \
		$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib $(SAMPLING_STAMP) | $(MUSE_DIR)
	$(CC) $(CFLAGS) $(MUSE_CFLAGS) \
		-DMOIRAE_METALLIB_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib\" \
		$(MUSE_BACKEND_SOURCES) $(LDFLAGS) -o $@

muse_backend: $(MUSE_DIR)/muse_glimmer_backend
muse_all: muse_frontends muse_backend
.PHONY: muse_backend muse_all

.PHONY: muse_kivi8_g128_q4_k
muse_kivi8_g128_q4_k: $(SAMPLING_STAMP)
	$(MAKE) muse_all MUSE_KIVI8_G128=1 SAMPLING="$(SAMPLING)"

.PHONY: muse_w4a8_q4_k
muse_w4a8_q4_k: $(SAMPLING_STAMP)
	$(MAKE) muse_all MUSE_W4A8=1 SAMPLING="$(SAMPLING)"

test_muse_w4a8_kernels:
	$(PYTHON) -m unittest tests.test_muse_w4a8_kernels
.PHONY: test_muse_w4a8_kernels

test_muse_flash_tensor:
	$(PYTHON) -m unittest tests.test_muse_flash_tensor
.PHONY: test_muse_flash_tensor

test_muse_frontends: muse_frontends
	$(PYTHON) tests/test_muse_frontends.py
.PHONY: test_muse_frontends

build/test_muse_image_prep: tests/test_muse_image_prep.c \
		$(MUSE_SRC)/frontend/muse_image_prep.c \
		$(MUSE_SRC)/frontend/muse_video_prep.c \
		include/muse_image_prep.h include/muse_video_prep.h | prep
	$(CC) $(CFLAGS) $(MUSE_FLAGS) tests/test_muse_image_prep.c \
		$(MUSE_SRC)/frontend/muse_image_prep.c \
		$(MUSE_SRC)/frontend/muse_video_prep.c -o $@

test_muse_image_prep: build/test_muse_image_prep
	$(PYTHON) -m unittest tests.test_muse_image_prep
.PHONY: test_muse_image_prep

build/test_muse_images: tests/test_muse_images.c \
		$(MUSE_SRC)/backend/muse_images.c \
		include/muse_image.h include/muse_images.h include/muse_vision.h | prep
	$(CC) $(CFLAGS) $(MUSE_FLAGS) tests/test_muse_images.c \
		$(MUSE_SRC)/backend/muse_images.c -o $@

test_muse_images: build/test_muse_images
	build/test_muse_images
.PHONY: test_muse_images

$(MUSE_TINY_DIR):
	mkdir -p $@

$(MUSE_TINY_DIR)/muse_glimmer_kernels.metallib: \
		include/muse_config.h \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/fp16/granite_gemm.metal \
		$(MUSE_SRC)/kernels/muse_glimmer.metal | $(MUSE_TINY_DIR)
	xcrun -sdk macosx metal $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $(MUSE_TINY_DIR)/granite_attention.air
	xcrun -sdk macosx metal $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $(MUSE_TINY_DIR)/granite_gemm_common.air
	xcrun -sdk macosx metal $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/fp16/granite_gemm.metal -o $(MUSE_TINY_DIR)/granite_gemm.air
	xcrun -sdk macosx metal $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_SRC)/kernels/muse_glimmer.metal -o $(MUSE_TINY_DIR)/muse_glimmer.air
	xcrun -sdk macosx metallib $(MUSE_TINY_DIR)/granite_attention.air $(MUSE_TINY_DIR)/granite_gemm_common.air \
		$(MUSE_TINY_DIR)/granite_gemm.air $(MUSE_TINY_DIR)/muse_glimmer.air -o $@

$(MUSE_TINY_DIR)/muse_glimmer_kernels_metal4.metallib: \
		include/muse_config.h \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal \
		$(MUSE_GRANITE_KERNEL_DIR)/fp16/granite_gemm.metal \
		$(MUSE_SRC)/kernels/muse_glimmer.metal $(MUSE_FLASH_TENSOR) | $(MUSE_TINY_DIR)
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $(MUSE_TINY_DIR)/granite_attention_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $(MUSE_TINY_DIR)/granite_gemm_common_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_GRANITE_KERNEL_DIR)/fp16/granite_gemm.metal -o $(MUSE_TINY_DIR)/granite_gemm_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_SRC)/kernels/muse_glimmer.metal -o $(MUSE_TINY_DIR)/muse_glimmer_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 $(MUSE_TINY_METAL_FLAGS) -c $(MUSE_FLASH_TENSOR) -o $(MUSE_TINY_DIR)/muse_flash_tensor_metal4.air
	xcrun -sdk macosx metallib $(MUSE_TINY_DIR)/granite_attention_metal4.air $(MUSE_TINY_DIR)/granite_gemm_common_metal4.air \
		$(MUSE_TINY_DIR)/granite_gemm_metal4.air $(MUSE_TINY_DIR)/muse_glimmer_metal4.air \
		$(MUSE_TINY_DIR)/muse_flash_tensor_metal4.air -o $@

$(MUSE_TINY_DIR)/test_muse_forward: tests/test_muse_forward.c \
		$(MUSE_SRC)/backend/muse_weights.c $(MUSE_SRC)/backend/muse_forward.c \
		$(MUSE_GRANITE_SRC)/backend/granite_precision_fp16.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m $(SRC_SHARED)/shm_utils.c \
		$(MUSE_HEADERS) $(MUSE_TINY_DIR)/muse_glimmer_kernels.metallib \
		$(MUSE_TINY_DIR)/muse_glimmer_kernels_metal4.metallib $(SAMPLING_STAMP)
	$(CC) $(CFLAGS) -DMUSE_TINY -DGRANITE_8B \
		-DMOIRAE_METALLIB_PATH=\"$(MUSE_TINY_DIR)/muse_glimmer_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$(MUSE_TINY_DIR)/muse_glimmer_kernels_metal4.metallib\" \
		tests/test_muse_forward.c $(MUSE_SRC)/backend/muse_weights.c \
		$(MUSE_SRC)/backend/muse_forward.c \
		$(MUSE_GRANITE_SRC)/backend/granite_precision_fp16.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m \
		$(SRC_SHARED)/shm_utils.c $(LDFLAGS) -o $@

build/muse_tiny/test_muse_weight_map: tests/test_muse_weight_map.c \
		$(MUSE_SRC)/backend/muse_weights.c $(MUSE_SRC)/backend/muse_precision_q4_k.c \
		$(SRC_SHARED)/shm_utils.c $(MUSE_HEADERS)
	mkdir -p build/muse_tiny
	$(CC) $(CFLAGS) -DMUSE_TINY \
		-DMOIRAE_METALLIB_PATH=\"unused\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"unused-m4\" \
		tests/test_muse_weight_map.c $(MUSE_SRC)/backend/muse_weights.c \
		$(MUSE_SRC)/backend/muse_precision_q4_k.c $(SRC_SHARED)/shm_utils.c \
		$(LDFLAGS) -o $@

$(MUSE_DIR)/test_muse_full_kernels: tests/test_muse_full_kernels.c \
		include/muse_config.h include/qwen_model_config.h $(MUSE_CACHE_DEPS) \
		$(MUSE_SRC)/backend/muse_precision_q4_k.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m $(SRC_SHARED)/shm_utils.c \
		$(MUSE_DIR)/muse_glimmer_kernels.metallib \
		$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib
	$(CC) $(CFLAGS) $(MUSE_CFLAGS) \
		-DMOIRAE_METALLIB_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib\" \
		tests/test_muse_full_kernels.c \
		$(MUSE_SRC)/backend/muse_precision_q4_k.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m \
		$(SRC_SHARED)/shm_utils.c $(LDFLAGS) -o $@

$(MUSE_DIR)/test_muse_vision: tests/test_muse_vision.c \
		$(MUSE_SRC)/backend/muse_vision.c \
		$(MUSE_SRC)/backend/muse_precision_q4_k.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m \
		$(SRC_SHARED)/shm_utils.c $(MUSE_HEADERS) \
		$(MUSE_DIR)/muse_glimmer_kernels.metallib \
		$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib
	$(CC) $(CFLAGS) $(MUSE_CFLAGS) \
		-DMOIRAE_METALLIB_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib\" \
		tests/test_muse_vision.c $(MUSE_SRC)/backend/muse_vision.c \
		$(MUSE_SRC)/backend/muse_precision_q4_k.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m \
		$(SRC_SHARED)/shm_utils.c $(LDFLAGS) -o $@

# Next-token logits along a token history, for tests/compare_muse_logits.py.
$(MUSE_DIR)/muse_logits: tests/muse_logits.c \
		$(MUSE_SRC)/backend/muse_weights.c $(MUSE_SRC)/backend/muse_forward.c \
		$(MUSE_SRC)/backend/muse_precision_q4_k.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m $(SRC_SHARED)/shm_utils.c \
		$(MUSE_HEADERS) $(MUSE_DIR)/muse_glimmer_kernels.metallib \
		$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib
	$(CC) $(CFLAGS) $(MUSE_CFLAGS) \
		-DMOIRAE_METALLIB_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$(MUSE_DIR)/muse_glimmer_kernels_metal4.metallib\" \
		tests/muse_logits.c $(MUSE_SRC)/backend/muse_weights.c \
		$(MUSE_SRC)/backend/muse_forward.c $(MUSE_SRC)/backend/muse_precision_q4_k.c \
		$(MUSE_GRANITE_SRC)/backend/metal_bridge_granite.m \
		$(SRC_SHARED)/shm_utils.c $(LDFLAGS) -o $@

muse_logits: $(MUSE_DIR)/muse_logits
.PHONY: muse_logits

.PHONY: test_muse_forward
test_muse_forward: $(MUSE_TINY_DIR)/test_muse_forward \
		build/muse_tiny/test_muse_weight_map $(MUSE_DIR)/test_muse_full_kernels \
		build/test_muse_images
	$(PYTHON) -m unittest tests.test_muse_forward
	$(MUSE_DIR)/test_muse_full_kernels
	build/test_muse_images

.PHONY: test_muse_kivi
test_muse_kivi:
	$(MAKE) build/$(MUSE_KIVI_MODEL)/q4_k/test_muse_full_kernels MUSE_KIVI8_G128=1
	build/$(MUSE_KIVI_MODEL)/q4_k/test_muse_full_kernels
	MOIRAE_QWEN_DISABLE_METAL4=1 build/$(MUSE_KIVI_MODEL)/q4_k/test_muse_full_kernels

.PHONY: test_muse_oracle
test_muse_oracle: override SAMPLING = -DMOIRAE_TEMPERATURE=0
test_muse_oracle: muse_all $(MUSE_DIR)/test_muse_vision
	$(PYTHON) tests/test_greedy_oracle.py --engine $(MUSE_MODEL) --precision q4_k

.PHONY: test_muse_checkpoint
test_muse_checkpoint: override SAMPLING = -DMOIRAE_TEMPERATURE=0
test_muse_checkpoint: muse_all
	MUSE_KIVI8_G128=$(MUSE_KIVI8_G128) MUSE_W4A8=$(MUSE_W4A8) $(PYTHON) -m unittest tests.test_muse_checkpoint

# FP16 backends against Hugging Face greedy oracles captured with
# tools/qwen_export/capture_hf_oracle.py (needs local weights and oracles).
# The Qwen FP16 weights must be converted from the original Safetensors checkpoint:
# the published FP16 GGUF holds slightly different weights and diverges at close calls.
test_qwen_oracle: qwen_backend_fp16 qwen_input_frontend qwen_output_frontend qwen_session_create
	python3 tests/test_greedy_oracle.py --engine qwen

test_deepseek_oracle: deepseek_backend_fp16 deepseek_input_frontend deepseek_output_frontend deepseek_session_create
	python3 tests/test_greedy_oracle.py --engine deepseek-r1

# ---- Qwen3.5 hybrid engine (Qwen3.8): Gated DeltaNet and gated attention ----
# The kernels are checked against ananke/tools/qwen35_export/reference.py before the engine exists.
QWEN3_5_BUILD_DIR = build/qwen3.5
.PHONY: qwen3_5_kernels test_qwen3_5_kernels
qwen3_5_kernels: $(QWEN3_5_BUILD_DIR)/qwen3_5_kernels.metallib

$(QWEN3_5_BUILD_DIR)/qwen3_5_kernels.metallib: engines/qwen3.5/kernels/qwen3_5.metal
	mkdir -p $(QWEN3_5_BUILD_DIR)
	xcrun -sdk macosx metal -O3 -c $< -o $(QWEN3_5_BUILD_DIR)/qwen3_5.air
	xcrun -sdk macosx metallib $(QWEN3_5_BUILD_DIR)/qwen3_5.air -o $@

test_qwen3_5_kernels:
	python3 -m unittest tests.test_qwen3_5_kernels tests.test_q4_k_m_dequant_kernel

# ---- Dense GQA engine: Granite 4.2 8B/30B, DeepSeek-R1-Distill-Llama-70B, Qwen 2.5 72B ----
SRC_GRANITE = engines/granite-4.2
GRANITE_KERNEL_DIR = $(SRC_GRANITE)/kernels
GRANITE_KERNEL_SOURCES = $(GRANITE_KERNEL_DIR)/common/granite_attention.metal \
	$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal \
	$(GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal \
	$(GRANITE_KERNEL_DIR)/fp16/granite_gemm.metal include/granite_config.h
GRANITE_BACKEND_SOURCES = $(SRC_GRANITE)/backend/granite_engine.c \
	$(SRC_GRANITE)/backend/granite_weights.c \
	$(SRC_GRANITE)/backend/metal_bridge_granite.m \
	$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c \
	$(SRC_SHARED)/moirae_sampler.c $(SRC_SHARED)/qwen_session.c
GRANITE_SESSION_HEADERS = include/qwen_session.h include/qwen_model_config.h
# 1 opens a <think> block (the model's default); 0 makes it answer directly.
GRANITE_THINKING ?= 1

# The engine is a generic dense grouped-query-attention transformer; its
# dimensions come from include/granite_config.h, one binary set per model.
# $(1) = target prefix; $(2) = precision (fp16, q8_0, q4_k_m).
define DENSE_PRECISION_RULES
$(1)_$(2) = $$($(1)_DIR)/$(2)
$(1)_$(2)_SOURCES = $$(GRANITE_KERNEL_DIR)/common/granite_attention.metal \
	$$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal $$(GRANITE_KERNEL_DIR)/$(2)/granite_gemm.metal

$$($(1)_$(2)):
	mkdir -p $$@

$$($(1)_$(2))/granite_kernels.metallib: $$($(1)_$(2)_SOURCES) \
		$$(GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal include/granite_config.h $$($(1)_KERNEL_DEPS) | $$($(1)_$(2))
	xcrun -sdk macosx metal $$($(1)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $$($(1)_$(2))/granite_attention.air
	xcrun -sdk macosx metal $$($(1)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $$($(1)_$(2))/granite_gemm_common.air
	xcrun -sdk macosx metal $$($(1)_METAL) -c $$(GRANITE_KERNEL_DIR)/$(2)/granite_gemm.metal -o $$($(1)_$(2))/granite_gemm.air
	xcrun -sdk macosx metallib $$($(1)_$(2))/granite_attention.air $$($(1)_$(2))/granite_gemm_common.air $$($(1)_$(2))/granite_gemm.air -o $$@

$$($(1)_$(2))/granite_kernels_metal4.metallib: $$($(1)_$(2)_SOURCES) \
		$$(GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal include/granite_config.h $$($(1)_KERNEL_DEPS) | $$($(1)_$(2))
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $$($(1)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $$($(1)_$(2))/granite_attention_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $$($(1)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $$($(1)_$(2))/granite_gemm_common_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $$($(1)_METAL) -c $$(GRANITE_KERNEL_DIR)/$(2)/granite_gemm.metal -o $$($(1)_$(2))/granite_gemm_metal4.air
	xcrun -sdk macosx metallib $$($(1)_$(2))/granite_attention_metal4.air $$($(1)_$(2))/granite_gemm_common_metal4.air $$($(1)_$(2))/granite_gemm_metal4.air -o $$@

$$($(1)_$(2))/$$($(1)_BIN)_backend: $$(GRANITE_BACKEND_SOURCES) $$(SRC_GRANITE)/backend/granite_precision_$(2).c \
		$$($(1)_EXTRA_BACKEND) $$($(1)_BACKEND_DEPS) \
		include/granite_config.h include/qwen_model_config.h include/metal_bridge.h include/qwen_weights.h \
		include/shm_ipc_protocol.h include/qwen_session.h include/moirae_sampler.h \
		include/moirae_generation_limit.h include/prefill_progress.h \
		$$($(1)_$(2))/granite_kernels.metallib \
		$$($(1)_$(2))/granite_kernels_metal4.metallib $$(SAMPLING_STAMP) | $$($(1)_$(2))
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) \
		-DMOIRAE_METALLIB_PATH=\"$$($(1)_$(2))/granite_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$$($(1)_$(2))/granite_kernels_metal4.metallib\" \
		$$(LDFLAGS) $$(GRANITE_BACKEND_SOURCES) $$($(1)_EXTRA_BACKEND) $$(SRC_GRANITE)/backend/granite_precision_$(2).c -o $$@

$(1)_backend_$(2): $$($(1)_$(2))/$$($(1)_BIN)_backend
.PHONY: $(1)_backend_$(2)
endef

# $(1) = target prefix; $(2) = model macro for include/granite_config.h;
# $(3) = build directory; $(4) = binary prefix; $(5) = control-token source;
# $(6) = model-specific compiler flags.
define DENSE_RULES
$(1)_DIR = $(3)
$(1)_BIN = $(4)
$(1)_FP16 = $$($(1)_DIR)/fp16
$(1)_METAL = -O3 -I$$(GRANITE_KERNEL_DIR) -I./include -D$(2)
$(1)_CFLAGS = -D$(2) $(6) -DMOIRAE_WEIGHTS_ENV=\"MOIRAE_GRANITE_WEIGHTS\"

$$(eval $$(call DENSE_PRECISION_RULES,$(1),fp16))
$$(eval $$(call DENSE_PRECISION_RULES,$(1),q8_0))
$$(eval $$(call DENSE_PRECISION_RULES,$(1),q4_k_m))

$(1)_backend: $(1)_backend_fp16 $(1)_backend_q8_0 $(1)_backend_q4_k_m

$(1)_session_create: tools/qwen_session_create.c shared/qwen_session.c $$(GRANITE_SESSION_HEADERS) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) tools/qwen_session_create.c shared/qwen_session.c -o $$($(1)_DIR)/$(4)_session_create

$(1)_session_status: tools/qwen_session_status.c shared/qwen_session.c $$(GRANITE_SESSION_HEADERS) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) tools/qwen_session_status.c shared/qwen_session.c -o $$($(1)_DIR)/$(4)_session_status

$(1)_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c $$(GRANITE_SESSION_HEADERS) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) tools/qwen_shutdown.c $$(SRC_SHARED)/uds_client.c \
		shared/qwen_session.c -o $$($(1)_DIR)/$(4)_shutdown

$(1)_input_frontend: $$(SRC_QWEN)/frontend/input_qwen.c $(5) include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) -I$$(SRC_QWEN)/frontend $$(SRC_QWEN)/frontend/input_qwen.c $(5) \
		$$(ANANKE_BPE) $$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c \
		$$(SRC_SHARED)/qwen_session.c -o $$($(1)_DIR)/$(4)_input_frontend

$(1)_output_frontend: $$(SRC_QWEN)/frontend/output_qwen.c $(5) include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) -I$$(SRC_QWEN)/frontend $$(SRC_QWEN)/frontend/output_qwen.c $(5) \
		$$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c $$(SRC_SHARED)/uds_server.c \
		$$(SRC_SHARED)/qwen_session.c -o $$($(1)_DIR)/$(4)_output_frontend

$(1)_all: $(1)_backend $(1)_input_frontend $(1)_output_frontend \
	$(1)_session_create $(1)_session_status $(1)_shutdown

.PHONY: $(1)_all $(1)_backend $(1)_input_frontend $(1)_output_frontend \
	$(1)_session_create $(1)_session_status $(1)_shutdown
endef

# $(1) = profile; $(2) = optional shared weights and vocabulary profile.
GRANITE_FLAGS = -DMOIRAE_MODEL_ID=\"granite-4.2-$(1)\" -DMOIRAE_MODEL_AOT_ROOT=\"granite-4.2/$(if $(2),$(2),$(1))\" \
	-DMOIRAE_CONTEXT_LIMIT=131072u -DMOIRAE_RMS_NORM_EPS=1e-5f \
	-DMOIRAE_EOS_TOKEN=100257u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_GRANITE_CHAT_TEMPLATE=1 -DMOIRAE_GRANITE_THINKING=$$(GRANITE_THINKING) \
	-DMOIRAE_SESSION_LINK_FAMILY=\"granite-4.2\" -DMOIRAE_SESSION_LINK_SIZE=\"$(1)\"
$(eval $(call DENSE_RULES,granite_8b,GRANITE_8B,build/granite-4.2/8b,granite,$(SRC_GRANITE)/frontend/granite_tokens.c,$(call GRANITE_FLAGS,8b)))
$(eval $(call DENSE_RULES,granite_30b,GRANITE_30B,build/granite-4.2/30b,granite,$(SRC_GRANITE)/frontend/granite_tokens.c,$(call GRANITE_FLAGS,30b)))
GRANITE_8B_TRANSMLA_FLAGS = \
	-DMOIRAE_MODEL_ID=\"granite-4.2-8b-transmla\" \
	-DMOIRAE_MODEL_AOT_ROOT=\"granite-4.2/8b-transmla\" \
	-DMOIRAE_CONTEXT_LIMIT=131072u -DMOIRAE_RMS_NORM_EPS=1e-5f \
	-DMOIRAE_EOS_TOKEN=100257u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_GRANITE_CHAT_TEMPLATE=1 -DMOIRAE_GRANITE_THINKING=$$(GRANITE_THINKING) \
	-DMOIRAE_SESSION_LINK_FAMILY=\"granite-4.2-transmla\" \
	-DMOIRAE_SESSION_LINK_SIZE=\"8b-50pct\"
$(eval $(call DENSE_RULES,granite_8b_transmla,GRANITE_8B_TRANSMLA,build/granite-4.2/8b-transmla,granite,$(SRC_GRANITE)/frontend/granite_tokens.c,$(GRANITE_8B_TRANSMLA_FLAGS)))
$(eval $(call DENSE_RULES,granite_8b_transmla_int8,GRANITE_8B_TRANSMLA_INT8,build/granite-4.2/8b-transmla-int8,granite,$(SRC_GRANITE)/frontend/granite_tokens.c,$(call GRANITE_FLAGS,8b-transmla-int8)))
$(eval $(call DENSE_RULES,granite_8b_transmla_int4,GRANITE_8B_TRANSMLA_INT4,build/granite-4.2/8b-transmla-int4,granite,$(SRC_GRANITE)/frontend/granite_tokens.c,$(call GRANITE_FLAGS,8b-transmla-int4,8b-transmla-int8)))

define GRANITE_TRANSMLA_RULES
$$($(1)_DIR)/test_contract: tests/test_granite_transmla_contract.c \
		include/granite_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) $$< -o $$@

test_$(1)_contract: $$($(1)_DIR)/test_contract
	$$<

$$($(1)_DIR)/test_kernels: \
		tests/test_granite_transmla_kernels.c \
		$$(SRC_GRANITE)/backend/metal_bridge_granite.m \
		$$(SRC_GRANITE)/backend/granite_precision_fp16.c \
		$$(SRC_SHARED)/shm_utils.c \
		$$($(1)_FP16)/granite_kernels.metallib \
		$$($(1)_FP16)/granite_kernels_metal4.metallib
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) \
		-DMOIRAE_METALLIB_PATH=\"$$($(1)_FP16)/granite_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$$($(1)_FP16)/granite_kernels_metal4.metallib\" \
		$$(filter %.c %.m,$$^) $$(LDFLAGS) -o $$@

test_$(1)_kernels: $$($(1)_DIR)/test_kernels
	$$<

$(1)_fp16: $(1)_backend_fp16 $(1)_input_frontend $(1)_output_frontend \
		$(1)_session_create $(1)_session_status $(1)_shutdown
.PHONY: $(1)_fp16 test_$(1)_contract test_$(1)_kernels
endef
$(eval $(call GRANITE_TRANSMLA_RULES,granite_8b_transmla))
$(eval $(call GRANITE_TRANSMLA_RULES,granite_8b_transmla_int8))
$(eval $(call GRANITE_TRANSMLA_RULES,granite_8b_transmla_int4))

# Both 512K profiles share the ordinary 30B AOT weights and vocabulary.
# Managed conversations compact at 256K. FP16 reserves 272K active slots
# (68 GiB); KIVI-8 can keep the full 512K active (66.03 GiB).
GRANITE_30B_512K_CONTEXT ?= 524288
GRANITE_30B_512K_ACTIVE_CONTEXT ?= 278528
# $(1) = profile suffix, $(2) = active capacity for the backend and frontends.
GRANITE_30B_512K_FLAGS = \
	-DMOIRAE_MODEL_ID=\"granite-4.2-30b-512k$(1)\" -DMOIRAE_MODEL_AOT_ROOT=\"granite-4.2/30b\" \
	-DGRANITE_PREFILL_CHECKPOINT \
	-DMOIRAE_CONTEXT_LIMIT=$(GRANITE_30B_512K_CONTEXT)u \
	-DMOIRAE_ACTIVE_CONTEXT_LIMIT=$(2)u \
	-DMOIRAE_RMS_NORM_EPS=1e-5f -DMOIRAE_EOS_TOKEN=100257u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_GRANITE_CHAT_TEMPLATE=1 -DMOIRAE_GRANITE_THINKING=$$(GRANITE_THINKING) \
	-DMOIRAE_SESSION_LINK_FAMILY=\"granite-4.2\" -DMOIRAE_SESSION_LINK_SIZE=\"30b-512k$(1)\"
granite_30b_512k_EXTRA_BACKEND = $(SRC_GRANITE)/backend/granite_checkpoint.c $(SRC_SHARED)/kv_cache_limit.c
granite_30b_512k_BACKEND_DEPS = include/granite_checkpoint.h include/mamba_checkpoint.h include/kv_cache_limit.h
$(eval $(call DENSE_RULES,granite_30b_512k,GRANITE_30B,build/granite-4.2/30b-512k,granite,$(SRC_GRANITE)/frontend/granite_tokens.c,$(call GRANITE_30B_512K_FLAGS,,$(GRANITE_30B_512K_ACTIVE_CONTEXT))))
granite_30b_512k_kivi8_g128_KERNEL_DEPS = include/granite_kivi.h include/kivi_g128.h $(GRANITE_KERNEL_DIR)/common/granite_kivi.metal
granite_30b_512k_kivi8_g128_BACKEND_DEPS = $(granite_30b_512k_BACKEND_DEPS) Makefile
granite_30b_512k_kivi8_g128_EXTRA_BACKEND = $(granite_30b_512k_EXTRA_BACKEND) $(SRC_GRANITE)/backend/granite_kivi.c
$(eval $(call DENSE_RULES,granite_30b_512k_kivi8_g128,GRANITE_30B_KIVI8_G128,build/granite-4.2/30b-512k-kivi8-g128,granite,$(SRC_GRANITE)/frontend/granite_tokens.c,$(call GRANITE_30B_512K_FLAGS,-kivi8-g128,$(GRANITE_30B_512K_CONTEXT))))

# Q4_K_M is the supported default for the 512K profile on the 128 GiB target.
granite_30b_512k_q4_k_m: granite_30b_512k_backend_q4_k_m \
	granite_30b_512k_input_frontend granite_30b_512k_output_frontend \
	granite_30b_512k_session_create granite_30b_512k_session_status granite_30b_512k_shutdown
.PHONY: granite_30b_512k_q4_k_m

granite_30b_512k_kivi8_g128_q4_k_m: granite_30b_512k_kivi8_g128_backend_q4_k_m \
	granite_30b_512k_kivi8_g128_input_frontend granite_30b_512k_kivi8_g128_output_frontend \
	granite_30b_512k_kivi8_g128_session_create granite_30b_512k_kivi8_g128_session_status granite_30b_512k_kivi8_g128_shutdown
.PHONY: granite_30b_512k_kivi8_g128_q4_k_m

$(granite_30b_512k_kivi8_g128_DIR)/test_kivi: tests/test_granite_kivi.c \
		$(SRC_GRANITE)/backend/granite_kivi.c $(SRC_GRANITE)/backend/metal_bridge_granite.m \
		$(SRC_GRANITE)/backend/granite_precision_q4_k_m.c $(SRC_SHARED)/shm_utils.c \
		$(granite_30b_512k_kivi8_g128_q4_k_m)/granite_kernels.metallib \
		$(granite_30b_512k_kivi8_g128_q4_k_m)/granite_kernels_metal4.metallib
	$(CC) $(CFLAGS) $(granite_30b_512k_kivi8_g128_CFLAGS) \
		-DMOIRAE_METALLIB_PATH=\"$(granite_30b_512k_kivi8_g128_q4_k_m)/granite_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$(granite_30b_512k_kivi8_g128_q4_k_m)/granite_kernels_metal4.metallib\" \
		$(filter %.c %.m,$^) $(LDFLAGS) -o $@

test_granite_kivi: $(granite_30b_512k_kivi8_g128_DIR)/test_kivi
	$<
.PHONY: test_granite_kivi

test_granite_8b_oracle: granite_8b_all
	python3 tests/test_greedy_oracle.py --engine granite-8b

test_granite_30b_oracle: granite_30b_all
	python3 tests/test_greedy_oracle.py --engine granite-30b

test_granite_30b_512k_oracle: override SAMPLING = -DMOIRAE_TEMPERATURE=0
test_granite_30b_512k_oracle: granite_30b_512k_q4_k_m \
		granite_30b_backend_q4_k_m granite_30b_session_create granite_30b_input_frontend granite_30b_output_frontend
	python3 tests/test_greedy_oracle.py --engine granite-30b-512k \
		--compare-engine granite-30b --precision q4_k_m

.PHONY: test_granite_kivi_oracle
test_granite_kivi_oracle: override SAMPLING = -DMOIRAE_TEMPERATURE=0
test_granite_kivi_oracle: granite_30b_512k_kivi8_g128_q4_k_m granite_30b_512k_q4_k_m
	python3 tests/test_greedy_oracle.py --engine granite-30b-512k-kivi8-g128 \
		--compare-engine granite-30b-512k --precision q4_k_m

.PHONY: test_granite_checkpoint
test_granite_checkpoint: override SAMPLING = -DMOIRAE_SEED=21
test_granite_checkpoint: granite_30b_512k_kivi8_g128_q4_k_m granite_30b_512k_q4_k_m
	$(PYTHON) tests/test_granite_checkpoint.py

# Context sizes of the larger models. The KV cache is reserved up front (40 GB
# for 131072 tokens), which together with Q8_0 weights is more than 128 GB allows.
R1_LLAMA_70B_CONTEXT ?= 131072
# Larger models on the same engine. Their FP16 weights do not fit in 128 GB,
# so they are meant to run from the q4_k_m (or q8_0) backend.
$(eval $(call DENSE_RULES,r1_llama_70b,GRANITE_R1_LLAMA_70B,build/deepseek-r1-distill-llama-70b,r1_llama,$(SRC_GRANITE)/frontend/r1_llama_tokens.c,\
	-DMOIRAE_MODEL_ID=\"deepseek-r1-distill-llama-70b\" -DMOIRAE_MODEL_AOT_ROOT=\"deepseek-r1-distill-llama-70b\" \
	-DMOIRAE_CONTEXT_LIMIT=$(R1_LLAMA_70B_CONTEXT)u -DMOIRAE_RMS_NORM_EPS=1e-5f \
	-DMOIRAE_EOS_TOKEN=128001u -DMOIRAE_ALT_EOS_TOKEN=128009u -DMOIRAE_DEEPSEEK_CHAT_TEMPLATE=1 \
	-DMOIRAE_SESSION_LINK_FAMILY=\"deepseek-r1-distill-llama-70b\"))
$(eval $(call DENSE_RULES,qwen_72b,GRANITE_QWEN_72B,build/qwen2.5/72b,qwen72,$(SRC_QWEN)/frontend/qwen_tokens.c,\
	-DMOIRAE_MODEL_ID=\"qwen2.5-72b\" -DMOIRAE_MODEL_AOT_ROOT=\"qwen2.5/72b\" \
	-DMOIRAE_CONTEXT_LIMIT=32768u -DMOIRAE_RMS_NORM_EPS=1e-6f \
	-DMOIRAE_SESSION_LINK_FAMILY=\"qwen\" -DMOIRAE_SESSION_LINK_SIZE=\"72b\"))

# Devstral 2 (123B). Its Q4_K_M weights are about 71 GiB and the KV cache, reserved up front, is
# 0.34 MiB per token, so 65536 tokens (22 GiB) fit in the 107 GiB the GPU can bind on a 128 GB Mac and
# 131072 (44 GiB) do not. -B is needed to rebuild after changing the variable.
DEVSTRAL_123B_CONTEXT ?= 65536
$(eval $(call DENSE_RULES,devstral_123b,GRANITE_DEVSTRAL_123B,build/devstral-2-123b-instruct-2512,devstral,$(SRC_GRANITE)/frontend/devstral_tokens.c,\
	-DMOIRAE_MODEL_ID=\"devstral-2-123b-instruct-2512\" -DMOIRAE_MODEL_AOT_ROOT=\"devstral-2-123b-instruct-2512\" \
	-DMOIRAE_CONTEXT_LIMIT=$(DEVSTRAL_123B_CONTEXT)u -DMOIRAE_RMS_NORM_EPS=1e-5f \
	-DMOIRAE_EOS_TOKEN=2u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX -DMOIRAE_DEVSTRAL_CHAT_TEMPLATE=1 \
	-DMOIRAE_SESSION_LINK_FAMILY=\"devstral-2-123b-instruct-2512\"))
.PHONY: test_granite_8b_oracle test_granite_30b_oracle test_granite_30b_512k_oracle

# ---- Qwen3.5 hybrid engine (Qwen3.8) -------------------------------------------------------------------
# The dense engine's GEMM, norm and bridge, with the Gated DeltaNet and gated-attention kernels added to the
# library (metal_dispatch_custom). The dense attention kernels are built for a Granite model only because
# the library must hold every kernel the bridge loads; this engine never calls them.
SRC_QWEN35 = engines/qwen3.5
QWEN35_KERNELS = $(SRC_QWEN35)/kernels/qwen3_5.metal
QWEN35_KIVI_KERNELS = $(SRC_QWEN35)/kernels/qwen3_5_kivi.metal include/kivi_g128.h
QWEN35_VISION_KERNELS = $(SRC_QWEN35)/kernels/qwen3_5_vision.metal
QWEN35_BACKEND = $(SRC_QWEN35)/backend/qwen3_5_weights.c $(SRC_QWEN35)/backend/qwen3_5_forward.c \
	$(SRC_QWEN35)/backend/qwen3_5_kivi.c \
	$(SRC_QWEN35)/backend/qwen3_5_vision.c $(SRC_QWEN35)/backend/qwen3_5_positions.c \
	$(SRC_QWEN35)/backend/qwen3_5_images.c \
	$(SRC_GRANITE)/backend/metal_bridge_granite.m $(SRC_SHARED)/shm_utils.c
QWEN35_HEADERS = include/qwen3_5_config.h include/qwen3_5_weights.h include/qwen3_5_forward.h include/qwen3_5_vision.h \
	include/qwen3_5_positions.h include/qwen3_5_images.h include/qwen3_5_image.h include/metal_bridge.h \
	include/qwen3_5_kivi.h include/kivi_g128.h

# $(1) build name, $(2) model macro, $(3) precision (fp16, q8_0, q4_k_m), $(4) build directory
define QWEN35_PRECISION_RULES
$(1)_$(3) = $(4)/$(3)
$(1)_$(3)_METAL = -O3 -I$$(GRANITE_KERNEL_DIR) -I./include -DGRANITE_8B \
	$$(if $$(filter 1,$$(QWEN35_KIVI8_G128)),-DQ35_KIVI)
$$($(1)_$(3)):
	mkdir -p $$@

$$($(1)_$(3))/qwen3_5_kernels.metallib: Makefile $$(GRANITE_KERNEL_DIR)/common/granite_attention.metal \
		$$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal $$(GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal \
		$$(GRANITE_KERNEL_DIR)/$(3)/granite_gemm.metal $$(QWEN35_KERNELS) $$(QWEN35_KIVI_KERNELS) $$(QWEN35_VISION_KERNELS) | $$($(1)_$(3))
	xcrun -sdk macosx metal $$($(1)_$(3)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $$($(1)_$(3))/granite_attention.air
	xcrun -sdk macosx metal $$($(1)_$(3)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $$($(1)_$(3))/granite_gemm_common.air
	xcrun -sdk macosx metal $$($(1)_$(3)_METAL) -c $$(GRANITE_KERNEL_DIR)/$(3)/granite_gemm.metal -o $$($(1)_$(3))/granite_gemm.air
	xcrun -sdk macosx metal $$($(1)_$(3)_METAL) -c $$(QWEN35_KERNELS) -o $$($(1)_$(3))/qwen3_5.air
	xcrun -sdk macosx metal $$($(1)_$(3)_METAL) -c $$(QWEN35_VISION_KERNELS) -o $$($(1)_$(3))/qwen3_5_vision.air
	xcrun -sdk macosx metallib $$($(1)_$(3))/granite_attention.air $$($(1)_$(3))/granite_gemm_common.air \
		$$($(1)_$(3))/granite_gemm.air $$($(1)_$(3))/qwen3_5.air $$($(1)_$(3))/qwen3_5_vision.air -o $$@

$$($(1)_$(3))/qwen3_5_kernels_metal4.metallib: Makefile $$(GRANITE_KERNEL_DIR)/common/granite_attention.metal \
		$$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal $$(GRANITE_KERNEL_DIR)/common/granite_gemm_types.metal \
		$$(GRANITE_KERNEL_DIR)/$(3)/granite_gemm.metal $$(QWEN35_KERNELS) $$(QWEN35_KIVI_KERNELS) $$(QWEN35_VISION_KERNELS) | $$($(1)_$(3))
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $$($(1)_$(3)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_attention.metal -o $$($(1)_$(3))/granite_attention_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $$($(1)_$(3)_METAL) -c $$(GRANITE_KERNEL_DIR)/common/granite_gemm_common.metal -o $$($(1)_$(3))/granite_gemm_common_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $$($(1)_$(3)_METAL) -c $$(GRANITE_KERNEL_DIR)/$(3)/granite_gemm.metal -o $$($(1)_$(3))/granite_gemm_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 -DQWEN_METAL_USE_TENSOR $$($(1)_$(3)_METAL) -c $$(QWEN35_KERNELS) -o $$($(1)_$(3))/qwen3_5_metal4.air
	xcrun -sdk macosx metal -std=metal4.0 $$($(1)_$(3)_METAL) -c $$(QWEN35_VISION_KERNELS) -o $$($(1)_$(3))/qwen3_5_vision_metal4.air
	xcrun -sdk macosx metallib $$($(1)_$(3))/granite_attention_metal4.air $$($(1)_$(3))/granite_gemm_common_metal4.air \
		$$($(1)_$(3))/granite_gemm_metal4.air $$($(1)_$(3))/qwen3_5_metal4.air $$($(1)_$(3))/qwen3_5_vision_metal4.air -o $$@

$(1)_kernels_$(3): $$($(1)_$(3))/qwen3_5_kernels.metallib $$($(1)_$(3))/qwen3_5_kernels_metal4.metallib

# The forward pass on a prompt, for comparison with the NumPy reference (tests/test_qwen3_5_forward.py).
$$($(1)_$(3))/test_qwen3_5_forward: tests/test_qwen3_5_forward.c $$(QWEN35_BACKEND) \
		$$(SRC_GRANITE)/backend/granite_precision_$(3).c $$(QWEN35_HEADERS) $$($(1)_$(3))/qwen3_5_kernels.metallib \
		$$($(1)_$(3))/qwen3_5_kernels_metal4.metallib $$(SAMPLING_STAMP)
	$$(CC) $$(CFLAGS) -D$(2) -DGRANITE_8B \
		-DMOIRAE_METALLIB_PATH=\"$$($(1)_$(3))/qwen3_5_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$$($(1)_$(3))/qwen3_5_kernels_metal4.metallib\" \
		tests/test_qwen3_5_forward.c $$(QWEN35_BACKEND) $$(SRC_GRANITE)/backend/granite_precision_$(3).c \
		$$(LDFLAGS) -o $$@

# The vision tower, for comparison with the NumPy reference (tests/test_qwen3_5_vision.py).
$$($(1)_$(3))/test_qwen3_5_vision: tests/test_qwen3_5_vision.c $$(QWEN35_BACKEND) \
		$$(SRC_GRANITE)/backend/granite_precision_$(3).c $$(QWEN35_HEADERS) $$($(1)_$(3))/qwen3_5_kernels.metallib \
		$$($(1)_$(3))/qwen3_5_kernels_metal4.metallib $$(SAMPLING_STAMP)
	$$(CC) $$(CFLAGS) -D$(2) -DGRANITE_8B \
		-DMOIRAE_METALLIB_PATH=\"$$($(1)_$(3))/qwen3_5_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$$($(1)_$(3))/qwen3_5_kernels_metal4.metallib\" \
		tests/test_qwen3_5_vision.c $$(QWEN35_BACKEND) $$(SRC_GRANITE)/backend/granite_precision_$(3).c \
		$$(LDFLAGS) -o $$@
endef

QWEN35_TINY_PRECISIONS = fp16 q8_0
$(foreach p,$(QWEN35_TINY_PRECISIONS),$(eval $(call QWEN35_PRECISION_RULES,qwen3_5_tiny,QWEN35_TINY,$(p),build/qwen3_5_tiny)))
.PHONY: test_qwen3_5_forward test_qwen3_5_vision
test_qwen3_5_forward: $(foreach p,$(QWEN35_TINY_PRECISIONS),build/qwen3_5_tiny/$(p)/test_qwen3_5_forward)
	$(PYTHON) -m unittest tests.test_qwen3_5_forward

test_qwen3_5_vision: build/qwen3_5_tiny/fp16/test_qwen3_5_vision build/qwen3_5_tiny/q8_0/test_qwen3_5_vision
	$(PYTHON) -m unittest tests.test_qwen3_5_vision

# The rotary positions of a conversation with images: plain C, no Metal.
build/test_qwen3_5_positions: tests/test_qwen3_5_positions.c engines/qwen3.5/backend/qwen3_5_positions.c \
		include/qwen3_5_positions.h
	mkdir -p build
	$(CC) $(CFLAGS) tests/test_qwen3_5_positions.c engines/qwen3.5/backend/qwen3_5_positions.c -o $@
.PHONY: test_qwen3_5_positions
test_qwen3_5_positions: build/test_qwen3_5_positions
	$(PYTHON) -m unittest tests.test_qwen3_5_positions

# The Qwen3.8 frontend's image preprocessing, against Pillow and the Hugging Face image processor.
build/test_qwen3_5_image_prep: tests/test_qwen3_5_image_prep.c engines/qwen3.5/frontend/qwen3_5_image_prep.c \
		include/qwen3_5_image_prep.h
	mkdir -p build
	$(CC) $(CFLAGS) tests/test_qwen3_5_image_prep.c engines/qwen3.5/frontend/qwen3_5_image_prep.c -lm -o $@
.PHONY: test_qwen3_5_image_prep
test_qwen3_5_image_prep: build/test_qwen3_5_image_prep
	$(PYTHON) -m unittest tests.test_qwen3_5_image_prep

# The Qwen3.8 frontend's video preprocessing (frames taken, sizes, time text, pair patches), against the NumPy reference.
build/test_qwen3_5_video_prep: tests/test_qwen3_5_video_prep.c engines/qwen3.5/frontend/qwen3_5_video_prep.c \
		engines/qwen3.5/frontend/qwen3_5_image_prep.c include/qwen3_5_video_prep.h include/qwen3_5_image_prep.h
	mkdir -p build
	$(CC) $(CFLAGS) tests/test_qwen3_5_video_prep.c engines/qwen3.5/frontend/qwen3_5_video_prep.c \
		engines/qwen3.5/frontend/qwen3_5_image_prep.c -lm -o $@
.PHONY: test_qwen3_5_video_prep
test_qwen3_5_video_prep: build/test_qwen3_5_video_prep
	$(PYTHON) -m unittest tests.test_qwen3_5_video_prep

# The Qwen3.8 frontend's video decoder (AVFoundation), on small videos written by tests/make_test_video.m.
build/test_qwen3_5_video_decode: tests/test_qwen3_5_video_decode.c engines/qwen3.5/frontend/qwen3_5_video_decode.m \
		engines/qwen3.5/frontend/qwen3_5_image_prep.c include/qwen3_5_video_decode.h include/qwen3_5_image_prep.h
	mkdir -p build
	$(CC) $(CFLAGS) tests/test_qwen3_5_video_decode.c engines/qwen3.5/frontend/qwen3_5_video_decode.m \
		engines/qwen3.5/frontend/qwen3_5_image_prep.c -framework AVFoundation -framework CoreMedia \
		-framework CoreVideo -framework Foundation -lm -o $@
.PHONY: test_qwen3_5_video_decode
test_qwen3_5_video_decode: build/test_qwen3_5_video_decode
	$(PYTHON) -m unittest tests.test_qwen3_5_video_decode

# A restarted Qwen3.8 backend resumes from its checkpoint and the history is what one backend that served it all makes
# (the backend is built greedy for it; the next build without SAMPLING builds it back).
.PHONY: test_qwen3_5_checkpoint
test_qwen3_5_checkpoint: override SAMPLING = -DMOIRAE_TEMPERATURE=0
test_qwen3_5_checkpoint: qwen3_5_backend_q4_k_m qwen3_5_tools_q4_k_m
	$(PYTHON) -m unittest tests.test_qwen3_5_checkpoint

.PHONY: test_kv_cache_limit
test_kv_cache_limit: tests/test_kv_cache_limit.c shared/kv_cache_limit.c include/kv_cache_limit.h | prep
	$(CC) $(CFLAGS) tests/test_kv_cache_limit.c shared/kv_cache_limit.c -o $(BUILD_DIR)/test_kv_cache_limit
	$(BUILD_DIR)/test_kv_cache_limit

.PHONY: test_qwen_context
test_qwen_context:
	$(PYTHON) -m unittest tests.test_qwen_context

# The Qwen3.8 input frontend with pictures (dummy backend sockets; needs the vocabulary under $MOIRAE_PATH).
.PHONY: test_qwen3_5_input_images
test_qwen3_5_input_images: qwen3_5_tools_q4_k_m
	$(PYTHON) -m unittest tests.test_qwen3_5_input_images

.PHONY: test_qwen3_5_input_video
test_qwen3_5_input_video: qwen3_5_tools_q4_k_m
	$(PYTHON) -m unittest tests.test_qwen3_5_input_video

# The backend, session tools and frontends of Qwen3.8-27B. Weights: ~/.moirae/bin/qwen3.8-27b/<precision>/
# qwen3_5_weights_aot.bin, or $MOIRAE_QWEN3_5_WEIGHTS.
# The context limit, in tokens, is compiled into every program of an engine, and each precision has its own: the largest of
# 16K to 256K whose KV cache (64 KiB a token, a sparse file) fits this Mac's memory beside that precision's weights (see
# tools/qwen_context.py for the reference calculation). The session tools and frontends are built beside the backend of the precision, in
# build/qwen3.8-27b/<precision>/, so that all of them agree on the limit. QWEN35_27B_CONTEXT=65536 (or another number)
# sets one limit for every precision, and QWEN35_27B_CONTEXT_fp16, _q8_0 or _q4_k_m sets one.
qwen35_context = $(shell mem=$$(sysctl -n hw.memsize 2>/dev/null) && awk -v m="$$mem" -v w="$(1)" '\
BEGIN { room=m*0.75-w-805306368; n=split("262144 131072 65536 32768 16384", c, " "); \
        for (i=1; i<=n; i++) if (c[i]*65536 <= room) { print c[i]; exit } print 16384 }' \
	|| printf '%s\n' 65536)
QWEN35_27B_CONTEXT_fp16 ?= $(or $(QWEN35_27B_CONTEXT),$(call qwen35_context,53801746432))
QWEN35_27B_CONTEXT_q8_0 ?= $(or $(QWEN35_27B_CONTEXT),$(call qwen35_context,28584000000))
QWEN35_27B_CONTEXT_q4_k_m ?= $(or $(QWEN35_27B_CONTEXT),$(call qwen35_context,16250716160))
# Qwen3.5-27B is the same engine built under its own name, so that its vocabulary, vision weights and AOT weights are
# looked for under ~/.moirae/bin/qwen3.5-27b (see qwen3_5_v35_all).
QWEN35_27B_MODEL ?= qwen3.8-27b
QWEN35_27B_AOT_ROOT ?= $(QWEN35_27B_MODEL)
# The checkpoint recommends static YaRN factor 2 for a 524,288-token profile.
QWEN35_27B_YARN ?= 0
QWEN35_27B_YARN_FLAGS = $(if $(filter 1,$(QWEN35_27B_YARN)),-DQ35_ROPE_YARN=1 \
	-DQ35_YARN_FACTOR=2.0f -DQ35_YARN_LOW=14.0f -DQ35_YARN_HIGH=22.0f \
	-DQ35_YARN_MSCALE=1.0693147180559945f)
# The model's generation_config.json temperature (Qwen3.5-27B: 0.6).
QWEN35_27B_TEMPERATURE ?= 1.0
# The input frontend's own prompt layout: 1 is Qwen3.8's, 2 Qwen3.5's (moirae_chat_templates.h).
QWEN35_27B_TEMPLATE ?= 1
QWEN35_KIVI8_G128 ?= 0
QWEN35_27B_DIR = build/qwen3.8-27b
QWEN35_27B_FLAGS = -DQWEN35_27B -DGRANITE_8B -DMOIRAE_MODEL_ID=\"$(QWEN35_27B_MODEL)\" \
	-DMOIRAE_MODEL_AOT_ROOT=\"$(QWEN35_27B_AOT_ROOT)\" $(QWEN35_27B_YARN_FLAGS) \
	$(if $(filter 1,$(QWEN35_KIVI8_G128)),-DQ35_KIVI) \
	-DQWEN35_DEFAULT_TEMPERATURE=$(QWEN35_27B_TEMPERATURE) \
	-DMOIRAE_RMS_NORM_EPS=1e-6f -DMOIRAE_EOS_TOKEN=248044u \
	-DMOIRAE_ALT_EOS_TOKEN=248046u -DMOIRAE_QWEN3_5_CHAT_TEMPLATE=$(QWEN35_27B_TEMPLATE) -DMOIRAE_SESSION_LINK_FAMILY=\"$(QWEN35_27B_MODEL)\" \
	-DMOIRAE_WEIGHTS_ENV=\"MOIRAE_QWEN3_5_WEIGHTS\"
QWEN35_ENGINE_SOURCES = $(SRC_QWEN35)/backend/qwen3_5_engine.c $(QWEN35_BACKEND) $(SRC_SHARED)/uds_server.c \
	$(SRC_SHARED)/uds_client.c $(SRC_SHARED)/moirae_sampler.c $(SRC_SHARED)/qwen_session.c $(SRC_SHARED)/kv_cache_limit.c
QWEN35_SESSION_HEADERS = include/qwen_session.h include/qwen_model_config.h
QWEN35_TOKENS = $(SRC_QWEN35)/frontend/qwen3_5_tokens.c

define QWEN35_BACKEND_RULES
$(call QWEN35_PRECISION_RULES,qwen3_5_27b,QWEN35_27B,$(1),$(QWEN35_27B_DIR))
$$(QWEN35_27B_DIR)/$(1)/qwen3_5_backend: $$(QWEN35_ENGINE_SOURCES) $$(SRC_GRANITE)/backend/granite_precision_$(1).c \
		$$(QWEN35_HEADERS) $$(QWEN35_SESSION_HEADERS) include/moirae_sampler.h include/moirae_generation_limit.h include/prefill_progress.h \
		$$(QWEN35_27B_DIR)/$(1)/qwen3_5_kernels.metallib $$(QWEN35_27B_DIR)/$(1)/qwen3_5_kernels_metal4.metallib \
		$$(SAMPLING_STAMP)
	@echo "[$$(QWEN35_27B_MODEL)] $(1): context limit $$(QWEN35_27B_CONTEXT_$(1)) tokens (QWEN35_27B_CONTEXT=N sets it)"
	$$(CC) $$(CFLAGS) $$(QWEN35_27B_FLAGS) -DMOIRAE_CONTEXT_LIMIT=$$(QWEN35_27B_CONTEXT_$(1))u \
		-DMOIRAE_METALLIB_PATH=\"$$(QWEN35_27B_DIR)/$(1)/qwen3_5_kernels.metallib\" \
		-DMOIRAE_METALLIB_METAL4_PATH=\"$$(QWEN35_27B_DIR)/$(1)/qwen3_5_kernels_metal4.metallib\" \
		$$(QWEN35_ENGINE_SOURCES) $$(SRC_GRANITE)/backend/granite_precision_$(1).c $$(LDFLAGS) -o $$@
qwen3_5_backend_$(1): $$(QWEN35_27B_DIR)/$(1)/qwen3_5_backend
.PHONY: qwen3_5_backend_$(1)
endef
$(foreach p,fp16 q8_0 q4_k_m,$(eval $(call QWEN35_BACKEND_RULES,$(p))))

# The session tools and the frontends of a precision, built with its context limit beside its backend.
QWEN35_FRONTEND_IMAGES = $(SRC_QWEN35)/frontend/qwen3_5_image_prep.c $(SRC_QWEN35)/frontend/qwen3_5_image_decode.c \
	$(SRC_QWEN35)/frontend/qwen3_5_video_prep.c $(SRC_QWEN35)/frontend/qwen3_5_video_decode.m
QWEN35_TOOLS = qwen3_5_session_create qwen3_5_session_status qwen3_5_shutdown qwen3_5_input_frontend qwen3_5_output_frontend
define QWEN35_TOOL_RULES
$$(QWEN35_27B_DIR)/$(1)/qwen3_5_session_create: tools/qwen_session_create.c shared/qwen_session.c $$(QWEN35_SESSION_HEADERS)
	mkdir -p $$(@D)
	$$(CC) $$(CFLAGS) $$(QWEN35_27B_FLAGS) -DMOIRAE_CONTEXT_LIMIT=$$(QWEN35_27B_CONTEXT_$(1))u tools/qwen_session_create.c shared/qwen_session.c -o $$@
$$(QWEN35_27B_DIR)/$(1)/qwen3_5_session_status: tools/qwen_session_status.c shared/qwen_session.c $$(QWEN35_SESSION_HEADERS)
	mkdir -p $$(@D)
	$$(CC) $$(CFLAGS) $$(QWEN35_27B_FLAGS) -DMOIRAE_CONTEXT_LIMIT=$$(QWEN35_27B_CONTEXT_$(1))u tools/qwen_session_status.c shared/qwen_session.c -o $$@
$$(QWEN35_27B_DIR)/$(1)/qwen3_5_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c $$(QWEN35_SESSION_HEADERS)
	mkdir -p $$(@D)
	$$(CC) $$(CFLAGS) $$(QWEN35_27B_FLAGS) -DMOIRAE_CONTEXT_LIMIT=$$(QWEN35_27B_CONTEXT_$(1))u tools/qwen_shutdown.c $$(SRC_SHARED)/uds_client.c shared/qwen_session.c -o $$@
$$(QWEN35_27B_DIR)/$(1)/qwen3_5_input_frontend: $$(SRC_QWEN)/frontend/input_qwen.c $$(QWEN35_TOKENS) include/qwen_model_config.h \
		$$(QWEN35_FRONTEND_IMAGES) $$(SRC_QWEN35)/frontend/qwen3_5_input_images.h include/input_protocol.h \
		include/qwen3_5_image.h include/qwen3_5_image_prep.h include/qwen3_5_image_decode.h \
		include/qwen3_5_video_prep.h include/qwen3_5_video_decode.h
	mkdir -p $$(@D)
	$$(CC) $$(CFLAGS) $$(QWEN35_27B_FLAGS) -DMOIRAE_CONTEXT_LIMIT=$$(QWEN35_27B_CONTEXT_$(1))u -I$$(SRC_QWEN)/frontend -I$$(SRC_QWEN35)/frontend $$(SRC_QWEN)/frontend/input_qwen.c \
		$$(QWEN35_TOKENS) $$(QWEN35_FRONTEND_IMAGES) $$(ANANKE_BPE) $$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c \
		$$(SRC_SHARED)/qwen_session.c -framework ImageIO -framework CoreGraphics -framework CoreFoundation \
		-framework AVFoundation -framework CoreMedia -framework CoreVideo -framework Foundation -lm \
		-o $$@
$$(QWEN35_27B_DIR)/$(1)/qwen3_5_output_frontend: $$(SRC_QWEN)/frontend/output_qwen.c $$(QWEN35_TOKENS) include/qwen_model_config.h $$(ANANKE)/include/moirae_wire.h
	mkdir -p $$(@D)
	$$(CC) $$(CFLAGS) $$(QWEN35_27B_FLAGS) -DMOIRAE_CONTEXT_LIMIT=$$(QWEN35_27B_CONTEXT_$(1))u -I$$(SRC_QWEN)/frontend $$(SRC_QWEN)/frontend/output_qwen.c $$(QWEN35_TOKENS) \
		$$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c $$(SRC_SHARED)/uds_server.c \
		$$(SRC_SHARED)/qwen_session.c -o $$@
qwen3_5_tools_$(1): $$(foreach t,$$(QWEN35_TOOLS),$$(QWEN35_27B_DIR)/$(1)/$$(t))
.PHONY: qwen3_5_tools_$(1)
endef
$(foreach p,fp16 q8_0 q4_k_m,$(eval $(call QWEN35_TOOL_RULES,$(p))))
# Each tool for every precision.
$(foreach t,$(QWEN35_TOOLS),$(eval $(t): $(foreach p,fp16 q8_0 q4_k_m,$(QWEN35_27B_DIR)/$(p)/$(t))))
qwen3_5_all: qwen3_5_backend_fp16 qwen3_5_backend_q8_0 qwen3_5_backend_q4_k_m qwen3_5_tools_fp16 qwen3_5_tools_q8_0 \
	qwen3_5_tools_q4_k_m
.PHONY: qwen3_5_all $(QWEN35_TOOLS) test_qwen3_5_oracle

# Greedy backend against the Hugging Face oracles (tools/qwen_export/capture_hf_oracle.py --engine qwen3_5).
test_qwen3_5_oracle: qwen3_5_backend_fp16 qwen3_5_tools_fp16
	python3 tests/test_greedy_oracle.py --engine qwen3.8-27b

# Qwen3.5-27B: the same sources built under its own name into build/qwen3.5-27b.
QWEN35_V35 = QWEN35_27B_MODEL=qwen3.5-27b QWEN35_27B_DIR=build/qwen3.5-27b QWEN35_27B_TEMPERATURE=0.6 QWEN35_27B_TEMPLATE=2
.PHONY: qwen3_5_v35_all test_qwen3_5_v35_oracle
qwen3_5_v35_all:
	$(MAKE) qwen3_5_all $(QWEN35_V35)

test_qwen3_5_v35_oracle:
	$(MAKE) qwen3_5_backend_fp16 qwen3_5_tools_fp16 $(QWEN35_V35)
	python3 tests/test_greedy_oracle.py --engine qwen3.5-27b

# Qwen3.8-27B's opt-in 512K profile uses the official static YaRN factor 2 and
# the ordinary model's weights, vocabulary and vision assets. Q4_K_M keeps the
# 32 GiB KV cache comfortably inside a 128 GiB host.
QWEN35_512K = QWEN35_27B_MODEL=qwen3.8-27b-512k \
	QWEN35_27B_AOT_ROOT=qwen3.8-27b QWEN35_27B_DIR=build/qwen3.8-27b-512k \
	QWEN35_27B_CONTEXT_q4_k_m=524288 QWEN35_27B_YARN=1
.PHONY: qwen3_5_512k_q4_k_m
qwen3_5_512k_q4_k_m:
	$(MAKE) qwen3_5_backend_q4_k_m qwen3_5_tools_q4_k_m $(QWEN35_512K)

QWEN35_512K_KIVI = $(filter-out QWEN35_27B_MODEL=% QWEN35_27B_DIR=%,$(QWEN35_512K)) \
	QWEN35_27B_MODEL=qwen3.8-27b-512k-kivi8-g128 \
	QWEN35_27B_DIR=build/qwen3.8-27b-512k-kivi8-g128 QWEN35_KIVI8_G128=1
.PHONY: qwen3_5_512k_kivi8_g128_q4_k_m
qwen3_5_512k_kivi8_g128_q4_k_m:
	$(MAKE) qwen3_5_backend_q4_k_m qwen3_5_tools_q4_k_m $(QWEN35_512K_KIVI) SAMPLING="$(SAMPLING)"

build/test_qwen3_5_kivi: tests/test_qwen3_5_kivi.c $(SRC_QWEN35)/backend/qwen3_5_kivi.c \
		include/qwen3_5_kivi.h include/kivi_g128.h include/qwen3_5_config.h
	mkdir -p build
	$(CC) $(CFLAGS) -DQWEN35_27B tests/test_qwen3_5_kivi.c $(SRC_QWEN35)/backend/qwen3_5_kivi.c -o $@

.PHONY: test_qwen3_5_kivi test_qwen3_5_kivi_checkpoint
test_qwen3_5_kivi: build/test_qwen3_5_kivi
	build/test_qwen3_5_kivi
	$(PYTHON) -m unittest tests.test_qwen3_5_kernels

test_qwen3_5_kivi_checkpoint: override SAMPLING = -DMOIRAE_TEMPERATURE=0
test_qwen3_5_kivi_checkpoint: qwen3_5_512k_kivi8_g128_q4_k_m
	QWEN35_TEST_KIVI=1 $(PYTHON) -m unittest tests.test_qwen3_5_checkpoint

granite_all: granite_8b_all granite_30b_all granite_30b_512k_q4_k_m granite_30b_512k_kivi8_g128_q4_k_m

# ---- Mamba2 engine: Granite 4.0 H Small (hybrid with attention and MoE), Mamba-Codestral-7B (pure Mamba2) ----
SRC_GRANITE_H = engines/granite-4.0-h-small
GRANITE_H_HEADERS = include/granite_h_config.h include/granite_h_metal.h include/granite_h_weights.h
GRANITE_H_BACKEND_SOURCES = $(SRC_GRANITE_H)/backend/granite_h_engine.c \
	$(SRC_GRANITE_H)/backend/granite_h_weights.c \
	$(SRC_GRANITE_H)/backend/metal_bridge_granite_h.m \
	$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c \
	$(SRC_SHARED)/moirae_sampler.c $(SRC_SHARED)/qwen_session.c
GRANITE_H_KERNEL_DEPS = $(SRC_GRANITE_H)/kernels/granite_h.metal include/granite_h_config.h shared/kernels/moirae_kquant.metal

# $(1) = target and binary prefix; $(2) = build directory; $(3) = model macro
# for include/granite_h_config.h (empty for Granite 4.0 H Small);
# $(4) = control-token source; $(5) = model-specific compiler flags.
define MAMBA_RULES
$(1)_DIR = $(2)
$(1)_FP16 = $$($(1)_DIR)/fp16
$(1)_CFLAGS = $(3) $(5) -DMOIRAE_METALLIB_PATH=\"$$($(1)_FP16)/granite_h_kernels.metallib\"

$$($(1)_FP16):
	mkdir -p $$@

$$($(1)_FP16)/granite_h_kernels.metallib: $$(GRANITE_H_KERNEL_DEPS) | $$($(1)_FP16)
	xcrun -sdk macosx metal -O3 $(3) -I./include -I./shared/kernels -c $$< -o $$($(1)_FP16)/granite_h.air
	xcrun -sdk macosx metallib $$($(1)_FP16)/granite_h.air -o $$@

$$($(1)_FP16)/granite_h_kernels_metal4.metallib: $$(GRANITE_H_KERNEL_DEPS) | $$($(1)_FP16)
	xcrun -sdk macosx metal -std=metal4.0 -DGH_METAL4 -O3 $(3) -I./include -I./shared/kernels -c $$< -o $$($(1)_FP16)/granite_h_metal4.air
	xcrun -sdk macosx metallib $$($(1)_FP16)/granite_h_metal4.air -o $$@

$$($(1)_FP16)/$(1)_backend: $$(GRANITE_H_BACKEND_SOURCES) $$(GRANITE_H_HEADERS) include/mamba_checkpoint.h \
		include/qwen_model_config.h include/shm_ipc_protocol.h include/qwen_session.h include/moirae_sampler.h \
		include/moirae_generation_limit.h include/prefill_progress.h \
		$$($(1)_FP16)/granite_h_kernels.metallib \
		$$($(1)_FP16)/granite_h_kernels_metal4.metallib $$(SAMPLING_STAMP) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) $$($(1)_BACKEND_FLAGS) $$(LDFLAGS) $$(GRANITE_H_BACKEND_SOURCES) -o $$@

# The Q8_0 and Q4_K_M backends are the same program with another default weight
# directory; they load the kernels built for FP16, which include the others.
$$($(1)_DIR)/q8_0/$(1)_backend: $$($(1)_FP16)/$(1)_backend
	mkdir -p $$($(1)_DIR)/q8_0
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) $$($(1)_BACKEND_FLAGS) -DGH_PRECISION=\"q8_0\" $$(LDFLAGS) $$(GRANITE_H_BACKEND_SOURCES) -o $$@

$$($(1)_DIR)/q4_k_m/$(1)_backend: $$($(1)_FP16)/$(1)_backend
	mkdir -p $$($(1)_DIR)/q4_k_m
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) $$($(1)_BACKEND_FLAGS) -DGH_PRECISION=\"q4_k_m\" $$(LDFLAGS) $$(GRANITE_H_BACKEND_SOURCES) -o $$@

$(1)_backend: $$($(1)_FP16)/$(1)_backend $$($(1)_DIR)/q8_0/$(1)_backend $$($(1)_DIR)/q4_k_m/$(1)_backend

$(1)_session_create: tools/qwen_session_create.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) $$< shared/qwen_session.c -o $$($(1)_DIR)/$(1)_session_create

$(1)_session_status: tools/qwen_session_status.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) $$< shared/qwen_session.c -o $$($(1)_DIR)/$(1)_session_status

$(1)_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c include/qwen_session.h include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) tools/qwen_shutdown.c $$(SRC_SHARED)/uds_client.c \
		shared/qwen_session.c -o $$($(1)_DIR)/$(1)_shutdown

$(1)_input_frontend: $$(SRC_QWEN)/frontend/input_qwen.c $(4) include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) -I$$(SRC_QWEN)/frontend $$(SRC_QWEN)/frontend/input_qwen.c $(4) \
		$$(ANANKE_BPE) $$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c \
		$$(SRC_SHARED)/qwen_session.c -o $$($(1)_DIR)/$(1)_input_frontend

$(1)_output_frontend: $$(SRC_QWEN)/frontend/output_qwen.c $(4) include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) -I$$(SRC_QWEN)/frontend $$(SRC_QWEN)/frontend/output_qwen.c $(4) \
		$$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c $$(SRC_SHARED)/uds_server.c \
		$$(SRC_SHARED)/qwen_session.c -o $$($(1)_DIR)/$(1)_output_frontend

$(1)_all: $(1)_backend $(1)_input_frontend $(1)_output_frontend \
	$(1)_session_create $(1)_session_status $(1)_shutdown

.PHONY: $(1)_all $(1)_backend $(1)_input_frontend $(1)_output_frontend \
	$(1)_session_create $(1)_session_status $(1)_shutdown
endef

$(eval $(call MAMBA_RULES,granite_h,build/granite-4.0-h-small,,$(SRC_GRANITE_H)/frontend/granite_h_tokens.c,\
	-DMOIRAE_MODEL_ID=\"granite-4.0-h-small\" -DMOIRAE_MODEL_AOT_ROOT=\"granite-4.0-h-small\" \
	-DMOIRAE_CONTEXT_LIMIT=131072u -DMOIRAE_EOS_TOKEN=100257u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_GRANITE_H_CHAT_TEMPLATE=1 -DMOIRAE_SESSION_LINK_FAMILY=\"granite-4.0-h-small\"))
$(eval $(call MAMBA_RULES,codestral,build/mamba-codestral-7b,-DGH_MODEL_CODESTRAL_MAMBA,$(SRC_GRANITE_H)/frontend/codestral_tokens.c,\
	-DMOIRAE_MODEL_ID=\"mamba-codestral-7b\" -DMOIRAE_MODEL_AOT_ROOT=\"mamba-codestral-7b\" \
	-DMOIRAE_CONTEXT_LIMIT=131072u -DMOIRAE_EOS_TOKEN=2u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_MISTRAL_CHAT_TEMPLATE=1 -DMOIRAE_SESSION_LINK_FAMILY=\"mamba-codestral-7b\" \
	-DMOIRAE_HISTORY_CHECKPOINT=1))

$(eval $(call MAMBA_RULES,zamba2,build/zamba2-7b-instruct,-DGH_MODEL_ZAMBA2,$(SRC_GRANITE_H)/frontend/zamba2_tokens.c,\
	-DMOIRAE_MODEL_ID=\"zamba2-7b-instruct\" -DMOIRAE_MODEL_AOT_ROOT=\"zamba2-7b-instruct\" \
	-DMOIRAE_CONTEXT_LIMIT=4096u -DMOIRAE_EOS_TOKEN=2u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_ZAMBA2_CHAT_TEMPLATE=1 -DMOIRAE_SESSION_LINK_FAMILY=\"zamba2-7b-instruct\"))

$(eval $(call MAMBA_RULES,jamba,build/jamba-v0.1,-DGH_MODEL_JAMBA,$(SRC_GRANITE_H)/frontend/jamba_tokens.c,\
	-DMOIRAE_MODEL_ID=\"jamba-v0.1\" -DMOIRAE_MODEL_AOT_ROOT=\"jamba-v0.1\" \
	-DMOIRAE_CONTEXT_LIMIT=262144u -DMOIRAE_EOS_TOKEN=2u -DMOIRAE_ALT_EOS_TOKEN=UINT32_MAX \
	-DMOIRAE_JAMBA_CHAT_TEMPLATE=1 -DMOIRAE_SESSION_LINK_FAMILY=\"jamba-v0.1\"))

# Hybrids (with attention layers) resume from a checkpoint after a restart; only the backend
# knows, because their frontends must not start the history over. See include/mamba_checkpoint.h.
granite_h_BACKEND_FLAGS = -DMOIRAE_STATE_CHECKPOINT=1
zamba2_BACKEND_FLAGS = -DMOIRAE_STATE_CHECKPOINT=1
jamba_BACKEND_FLAGS = -DMOIRAE_STATE_CHECKPOINT=1

test_granite_h_oracle: granite_h_all
	python3 tests/test_greedy_oracle.py --engine granite-h

# The input and output frontends of three model families against ananke/docs/PROTOCOL.md; no weights.
test_input_protocol: granite_8b_input_frontend granite_8b_output_frontend granite_8b_session_create \
		granite_30b_512k_kivi8_g128_input_frontend granite_30b_512k_kivi8_g128_output_frontend \
		granite_30b_512k_kivi8_g128_session_create \
		codestral_input_frontend codestral_output_frontend codestral_session_create rwkv7_frontends \
		rwkv7_session_tools
	$(PYTHON) tests/test_input_protocol.py

.PHONY: test_input_protocol

test_codestral_history_reset: codestral_all
	$(PYTHON) tests/test_mamba_history_reset.py

.PHONY: test_codestral_history_reset

test_zamba2_oracle: zamba2_all
	python3 tests/test_greedy_oracle.py --engine zamba2

test_codestral_oracle: codestral_all
	python3 tests/test_greedy_oracle.py --engine codestral

.PHONY: test_granite_h_oracle test_codestral_oracle test_zamba2_oracle

# ---- Ternary-weight models: BitNet b1.58 2B and Falcon3 10B 1.58bit ----
SRC_BITNET = engines/bitnet
BITNET_HEADERS = include/bitnet_config.h include/bitnet_metal.h include/bitnet_weights.h
BITNET_BACKEND_SOURCES = $(SRC_BITNET)/backend/bitnet_engine.c \
	$(SRC_BITNET)/backend/bitnet_weights.c \
	$(SRC_BITNET)/backend/metal_bridge_bitnet.m \
	$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_server.c $(SRC_SHARED)/uds_client.c \
	$(SRC_SHARED)/moirae_sampler.c $(SRC_SHARED)/qwen_session.c
BITNET_SESSION_HEADERS = include/qwen_session.h include/qwen_model_config.h

# $(1) = binary and target prefix; $(2) = model ID, build and AOT directory;
# $(3) = model macro for include/bitnet_config.h; $(4) = chat template macro;
# $(5) = EOS token; $(6) = alternative EOS token; $(7) = context limit.
define BITNET_RULES
$(1)_BUILD = build/$(2)
$(1)_FP16 = $$($(1)_BUILD)/fp16
$(1)_CFLAGS = -D$(3) -DMOIRAE_MODEL_ID=\"$(2)\" -DMOIRAE_MODEL_AOT_ROOT=\"$(2)\" \
	-DMOIRAE_CONTEXT_LIMIT=$(7)u -DMOIRAE_EOS_TOKEN=$(5)u -DMOIRAE_ALT_EOS_TOKEN=$(6)u -D$(4)=1 \
	-DMOIRAE_METALLIB_PATH=\"$$($(1)_FP16)/$(1)_kernels.metallib\" \
	-DMOIRAE_SESSION_LINK_FAMILY=\"$(2)\"

$$($(1)_FP16):
	mkdir -p $$@

$$($(1)_FP16)/$(1)_kernels.metallib: $$(SRC_BITNET)/kernels/bitnet.metal include/bitnet_config.h | $$($(1)_FP16)
	xcrun -sdk macosx metal -O3 -fno-fast-math -I./include -D$(3) -c $$< -o $$($(1)_FP16)/$(1).air
	xcrun -sdk macosx metallib $$($(1)_FP16)/$(1).air -o $$@

$$($(1)_FP16)/$(1)_backend: $$(BITNET_BACKEND_SOURCES) $$(BITNET_HEADERS) \
		include/qwen_model_config.h include/shm_ipc_protocol.h include/qwen_session.h include/moirae_sampler.h \
		include/moirae_generation_limit.h include/prefill_progress.h \
		$$($(1)_FP16)/$(1)_kernels.metallib $$(SAMPLING_STAMP) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) $$(LDFLAGS) $$(BITNET_BACKEND_SOURCES) -o $$@

$(1)_backend: $$($(1)_FP16)/$(1)_backend

$(1)_session_create: tools/qwen_session_create.c shared/qwen_session.c $$(BITNET_SESSION_HEADERS) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) tools/qwen_session_create.c shared/qwen_session.c -o $$($(1)_BUILD)/$(1)_session_create

$(1)_session_status: tools/qwen_session_status.c shared/qwen_session.c $$(BITNET_SESSION_HEADERS) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) tools/qwen_session_status.c shared/qwen_session.c -o $$($(1)_BUILD)/$(1)_session_status

$(1)_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c $$(BITNET_SESSION_HEADERS) | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) tools/qwen_shutdown.c $$(SRC_SHARED)/uds_client.c \
		shared/qwen_session.c -o $$($(1)_BUILD)/$(1)_shutdown

$(1)_input_frontend: $$(SRC_QWEN)/frontend/input_qwen.c $$(SRC_BITNET)/frontend/$(1)_tokens.c include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) -I$$(SRC_QWEN)/frontend $$(SRC_QWEN)/frontend/input_qwen.c $$(SRC_BITNET)/frontend/$(1)_tokens.c \
		$$(ANANKE_BPE) $$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c \
		$$(SRC_SHARED)/qwen_session.c -o $$($(1)_BUILD)/$(1)_input_frontend

$(1)_output_frontend: $$(SRC_QWEN)/frontend/output_qwen.c $$(SRC_BITNET)/frontend/$(1)_tokens.c include/qwen_model_config.h | $$($(1)_FP16)
	$$(CC) $$(CFLAGS) $$($(1)_CFLAGS) -I$$(SRC_QWEN)/frontend $$(SRC_QWEN)/frontend/output_qwen.c $$(SRC_BITNET)/frontend/$(1)_tokens.c \
		$$(SRC_SHARED)/shm_utils.c $$(SRC_SHARED)/uds_client.c $$(SRC_SHARED)/uds_server.c \
		$$(SRC_SHARED)/qwen_session.c -o $$($(1)_BUILD)/$(1)_output_frontend

$(1)_all: $(1)_backend $(1)_input_frontend $(1)_output_frontend \
	$(1)_session_create $(1)_session_status $(1)_shutdown

test_$(1)_oracle: $(1)_all
	python3 tests/test_greedy_oracle.py --engine $(1)

.PHONY: $(1)_all $(1)_backend $(1)_input_frontend $(1)_output_frontend \
	$(1)_session_create $(1)_session_status $(1)_shutdown test_$(1)_oracle
endef

$(eval $(call BITNET_RULES,bitnet,bitnet-b1.58-2b-4t,BN_MODEL_BITNET_2B,MOIRAE_BITNET_CHAT_TEMPLATE,128009,128001,4096))
$(eval $(call BITNET_RULES,falcon3,falcon3-10b-instruct-1.58bit,BN_MODEL_FALCON3_10B,MOIRAE_FALCON3_CHAT_TEMPLATE,11,11,32768))

# Requantizes an FP16 AOT weight file as a Q4_K_M-style mix of Q4_K and Q6_K.
build/moirae_quantize: tools/moirae_quantize.c include/shm_ipc_protocol.h \
		$(ANANKE)/include/ananke_kquant.h $(ANANKE)/src/ananke_kquant.c
	mkdir -p build
	$(CC) -Wall -O3 -I./include -I$(ANANKE)/include -isysroot $(SDKROOT) \
		$< $(ANANKE)/src/ananke_kquant.c -o $@

moirae_quantize: build/moirae_quantize
.PHONY: moirae_quantize

SAMPLER_TEST_CFLAGS = $(filter-out -DMOIRAE_%,$(CFLAGS))
test_sampler: tests/test_sampler.c $(SRC_SHARED)/moirae_sampler.c include/moirae_sampler.h
	mkdir -p build
	$(CC) $(SAMPLER_TEST_CFLAGS) tests/test_sampler.c $(SRC_SHARED)/moirae_sampler.c -o build/test_sampler
	build/test_sampler
	! $(CC) $(SAMPLER_TEST_CFLAGS) -DMOIRAE_TEMPERATURE=-1 -fsyntax-only $(SRC_SHARED)/moirae_sampler.c 2>/dev/null
	! $(CC) $(SAMPLER_TEST_CFLAGS) -DMOIRAE_TEMPERATURE=1 -DMOIRAE_TOP_P=0 -fsyntax-only $(SRC_SHARED)/moirae_sampler.c 2>/dev/null

test_generation_limit: tests/test_generation_limit.c include/moirae_generation_limit.h
	mkdir -p build
	$(CC) $(CFLAGS) tests/test_generation_limit.c -o build/test_generation_limit
	build/test_generation_limit

# The oracles are greedy, so these targets rebuild the backends without sampling.
# Every model's binaries, and every oracle test in one run: one line per model
# and precision. Needs each model's weights and oracles; whatever is missing is
# reported as skipped.
models_all: qwen_all deepseek_all deepseek_backend_q8_0 deepseek_backend_q4_k_m deepseek_v2_all kanana_all \
	granite_all r1_llama_70b_all qwen_72b_all devstral_123b_all qwen3_5_all qwen3_5_512k_q4_k_m granite_h_all codestral_all zamba2_all jamba_all bitnet_all falcon3_all \
	rwkv7_all muse_all

.PHONY: rwkv7_weights
rwkv7_weights:
	$(PYTHON) $(ANANKE)/tools/aot_install.py rwkv7-1.5b-20260805 \
		--prefix $(PREFIX) $(AOT_ACCEPT_FLAGS) --precision $(RWKV7_PRECISION)

RWKV7_PRECISION ?= fp16

test_all_oracles: models_all $(MUSE_DIR)/test_muse_vision
	$(PYTHON) tests/test_greedy_oracle.py --all

.PHONY: models_all test_all_oracles

test_all_oracles test_qwen_oracle test_deepseek_oracle test_deepseek_v2_oracle test_kanana_oracle test_granite_8b_oracle test_granite_30b_oracle test_granite_30b_512k_oracle test_granite_h_oracle test_codestral_oracle test_zamba2_oracle test_bitnet_oracle test_falcon3_oracle: override SAMPLING = -DMOIRAE_TEMPERATURE=0

# Rebuild the backends when the sampling flags change.
$(SAMPLING_STAMP): FORCE
	@mkdir -p build
	@echo '$(SAMPLING)' | cmp -s - $@ || echo '$(SAMPLING)' > $@
FORCE:
$(DEEPSEEK_FP16_DIR)/deepseek_backend \
	$(DEEPSEEK_FP16_DIR)/deepseek_backend_validate \
	$(DEEPSEEK_Q4_K_M_DIR)/deepseek_backend \
	$(DEEPSEEK_Q8_0_DIR)/deepseek_backend \
	$(DEEPSEEK_V2_FP16_DIR)/deepseek_v2_backend \
	$(FP16_DIR)/qwen_backend \
	$(KANANA_FP16_DIR)/kanana_backend \
	$(Q4_CPU_PIPELINE_DIR)/qwen_backend \
	$(Q4_K64_DIR)/qwen_backend \
	$(Q4_K64_DIR)/qwen_backend_validate \
	$(Q4_K_M_DIR)/qwen_backend \
	$(Q4_K_M_DIR)/qwen_backend_validate \
	$(Q8_0_DIR)/qwen_backend: $(SAMPLING_STAMP) include/prefill_progress.h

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
		$(SRC_QWEN)/frontend/qwen_tokens.c \
		$(ANANKE_BPE) \
		$(SRC_SHARED)/shm_utils.c \
		$(SRC_SHARED)/uds_client.c \
		$(SRC_SHARED)/qwen_session.c \
		-o $(BUILD_DIR)/qwen_input_frontend

qwen_output_frontend:
	$(CC) $(CFLAGS) \
		$(SRC_QWEN)/frontend/output_qwen.c \
		$(SRC_QWEN)/frontend/qwen_tokens.c \
		$(SRC_SHARED)/shm_utils.c \
		$(SRC_SHARED)/uds_client.c \
		$(SRC_SHARED)/uds_server.c \
		$(SRC_SHARED)/qwen_session.c \
		-o $(BUILD_DIR)/qwen_output_frontend

deepseek_session_create: tools/qwen_session_create.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(DEEPSEEK_BUILD_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) tools/qwen_session_create.c \
		shared/qwen_session.c -o $(DEEPSEEK_BUILD_DIR)/deepseek_session_create

deepseek_session_status: tools/qwen_session_status.c shared/qwen_session.c \
		include/qwen_session.h include/qwen_model_config.h | $(DEEPSEEK_BUILD_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) tools/qwen_session_status.c \
		shared/qwen_session.c -o $(DEEPSEEK_BUILD_DIR)/deepseek_session_status

deepseek_shutdown: tools/qwen_shutdown.c shared/uds_client.c shared/qwen_session.c \
		include/shm_ipc_protocol.h include/qwen_session.h include/qwen_model_config.h | $(DEEPSEEK_BUILD_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) tools/qwen_shutdown.c $(SRC_SHARED)/uds_client.c \
		shared/qwen_session.c -o $(DEEPSEEK_BUILD_DIR)/deepseek_shutdown

deepseek_input_frontend: $(SRC_QWEN)/frontend/input_qwen.c \
		engines/deepseek-r1-distill-qwen-32b/frontend/deepseek_tokens.c \
		include/qwen_model_config.h | $(DEEPSEEK_BUILD_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) \
		-I$(SRC_QWEN)/frontend \
		$(SRC_QWEN)/frontend/input_qwen.c \
		engines/deepseek-r1-distill-qwen-32b/frontend/deepseek_tokens.c \
		$(ANANKE_BPE) \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/qwen_session.c \
		-o $(DEEPSEEK_BUILD_DIR)/deepseek_input_frontend

deepseek_output_frontend: $(SRC_QWEN)/frontend/output_qwen.c \
		engines/deepseek-r1-distill-qwen-32b/frontend/deepseek_tokens.c \
		include/qwen_model_config.h | $(DEEPSEEK_BUILD_DIR)
	$(CC) $(CFLAGS) $(DEEPSEEK_CFLAGS) \
		-I$(SRC_QWEN)/frontend \
		$(SRC_QWEN)/frontend/output_qwen.c \
		engines/deepseek-r1-distill-qwen-32b/frontend/deepseek_tokens.c \
		$(SRC_SHARED)/shm_utils.c $(SRC_SHARED)/uds_client.c $(SRC_SHARED)/uds_server.c \
		$(SRC_SHARED)/qwen_session.c -o $(DEEPSEEK_BUILD_DIR)/deepseek_output_frontend

qwen_kernels_fp16: $(FP16_DIR)/qwen_kernels.metallib

qwen_kernels_q8_0: $(Q8_0_DIR)/qwen_kernels.metallib

qwen_kernels: qwen_kernels_fp16

# Copies what is already built (never builds) from build/<model>/... to
# $(PREFIX)/bin/<model>/..., next to the AOT weights. Backends load their
# .metallib from the directory of their own executable.
install:
	@test -d build || { echo "nothing to install: run a build target first"; exit 1; }
	@cd build && find . -mindepth 2 -type f \( -perm -u+x -o -name '*.metallib' \) \
		! -name 'test_*' | while read -r f; do \
		mkdir -p "$(PREFIX)/bin/$$(dirname "$$f")"; \
		if [ -x "$$f" ]; then mode=755; else mode=644; fi; \
		install -m $$mode "$$f" "$(PREFIX)/bin/$$f" && echo "installed $(PREFIX)/bin/$${f#./}"; \
	done

# Removes only the files `make install` would write; AOT weights stay.
uninstall:
	@cd build && find . -mindepth 2 -type f \( -perm -u+x -o -name '*.metallib' \) \
		! -name 'test_*' | while read -r f; do rm -f "$(PREFIX)/bin/$$f"; done

clean:
	rm -f $(BUILD_DIR)/*.air $(BUILD_DIR)/*.metallib
	rm -rf $(KANANA_BUILD_DIR)
	rm -rf build/granite-4.2
	rm -rf build/deepseek-r1-distill-llama-70b build/qwen2.5/72b
	rm -rf build/granite-4.0-h-small build/mamba-codestral-7b build/zamba2-7b-instruct build/jamba-v0.1
	rm -rf build/bitnet-b1.58-2b-4t build/falcon3-10b-instruct-1.58bit
	rm -rf $(RWKV7_BUILD_DIR)
	rm -rf build/qwen3.8-27b build/qwen3.8-27b-512k build/qwen3.8-27b-512k-kivi8-g128 \
		build/qwen3.5 build/qwen3_5_tiny build/test_qwen3_5_image_prep build/test_qwen3_5_video_prep \
		build/test_qwen3_5_video_decode build/test_qwen3_5_positions build/test_qwen3_5_kivi
	rm -rf build/muse-glimmer-1.5-30b build/muse-glimmer-1.5-30b-kivi8-g128 build/muse_tiny
	rm -f build/bpe_tokenize_cli build/muse_tokenizer_cli build/test_sampler build/test_generation_limit \
		build/moirae_quantize $(SAMPLING_STAMP)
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
	rm -f $(DEEPSEEK_FP16_DIR)/*.air $(DEEPSEEK_FP16_DIR)/*.metallib \
		$(DEEPSEEK_FP16_DIR)/deepseek_backend $(DEEPSEEK_FP16_DIR)/deepseek_backend_validate
	rm -f $(DEEPSEEK_Q8_0_DIR)/*.air $(DEEPSEEK_Q8_0_DIR)/*.metallib \
		$(DEEPSEEK_Q8_0_DIR)/deepseek_backend \
	rm -f $(DEEPSEEK_Q4_K_M_DIR)/*.air $(DEEPSEEK_Q4_K_M_DIR)/*.metallib \
		$(DEEPSEEK_Q4_K_M_DIR)/deepseek_backend \
		$(DEEPSEEK_BUILD_DIR)/deepseek_session_create $(DEEPSEEK_BUILD_DIR)/deepseek_session_status \
		$(DEEPSEEK_BUILD_DIR)/deepseek_shutdown $(DEEPSEEK_BUILD_DIR)/deepseek_input_frontend \
		$(DEEPSEEK_BUILD_DIR)/deepseek_output_frontend $(DEEPSEEK_BUILD_DIR)/test_deepseek_session
