#include "testbench.h"
#include "systolic_debug_artifacts.h"
#include "systolic_window_trace.h"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kMagic = 0x54414343u;
constexpr uint16_t kLegacyVersion = 0x0001u;
constexpr uint16_t kRuntimeMetadataVersion = 0x0002u;
constexpr uint16_t kVersion = 0x0003u;
constexpr size_t kLegacyHeaderSize = 32;
constexpr size_t kHeaderSize = 64;

struct CliOptions {
    struct ReadInjection {
        uint64_t beat_idx = 0;
        int resp = 0;
        int force_last = -1;
    };

    struct BrespInjection {
        uint64_t resp_idx = 0;
        int resp = 0;
    };

    struct ReadAddrInjection {
        uint64_t addr = 0;
        int resp = 0;
        int force_last = -1;
    };

    std::string program_path;
    std::string json_out_path;
    std::string trace_json_out_path;
    std::string snapshot_request_path;
    std::string snapshot_manifest_out_path;
    std::string snapshot_data_out_path;
    std::string systolic_window_json_out_path;
    std::string accum_write_json_out_path;
    std::string sram_write_json_out_path;
    std::string systolic_hidden_snapshot_json_out_path;
    std::string dram_dump_out_path;
    std::string patches_raw_path;
    std::string cls_raw_path;
    uint64_t dram_dump_offset = 0;
    uint64_t dram_dump_size = 0;
    int patch_rows = 0;
    int patch_cols = 0;
    int num_classes = 1000;
    int max_cycles = 500000;
    int latency = 2;
    bool fast_beats = false;   // --fast-beats: 1-beat/cycle ideal AXI (measurement only)
    int beat_interval = 0;     // --beat-interval N: cycles/read-beat (T0.1 DRAM-BW model; 0=unset)
    int systolic_window_start_pc = -1;
    int systolic_window_end_pc = -1;
    int accum_write_start_pc = -1;
    int accum_write_end_pc = -1;
    int sram_write_start_pc = -1;
    int sram_write_end_pc = -1;
    int systolic_hidden_snapshot_pc = -1;
    bool folded_pos_embed = false;
    bool dram_dump_offset_set = false;
    bool dram_dump_size_set = false;
    int inject_next_rresp = -1;
    int inject_next_rlast = -1;
    int inject_next_bresp = -1;
    std::vector<ReadInjection> inject_rresp_at;
    std::vector<ReadAddrInjection> inject_rresp_addr;
    std::vector<BrespInjection> inject_bresp_at;
};

// Only the header needs to live outside simulated memory.
struct ProgramLayout {
    size_t instruction_size = 0;
    size_t data_size = 0;
    size_t data_base = 0;
    uint32_t input_offset = 0;
    uint32_t pos_embed_patch_dram_offset = 0;
    uint32_t pos_embed_cls_dram_offset = 0;
    uint32_t cls_token_dram_offset = 0;
};

// Count each enabled logical 128-bit port at the clock edge, after arbitration.
struct BankAccesses {
    uint64_t reads = 0, writes = 0;
    void observe(bool a_en, bool a_we, bool b_en) {
        reads += (a_en && !a_we) + b_en;
        writes += a_en && a_we;
    }
};

struct Summary {
    BankAccesses abuf, wbuf, accum;
    uint64_t array_steps = 0;
    // Host observations. Vector cycles are already in systolic_busy_cycles.
    uint64_t stream_gemv_cycles = 0, stream_gemv_dispatches = 0, stream_gemv_beats = 0;
    uint64_t vector_busy_cycles = 0;
    uint64_t vector_dma_overlap_cycles = 0;
    uint64_t vector_dispatches = 0;
    std::string status = "unknown";
    bool done = false;
    bool fault = false;
    int fault_code = 0;
    bool timeout = false;
    std::string parse_error;
    uint64_t cycles = 0;
    int sfu_synth_mode = 0;
    int helper_synth_mode = 0;
    bool fetch_buffer_enabled = false;
    uint64_t instruction_read_count = 0;
    uint64_t retired_instructions = 0;
    uint64_t sync_wait_dma_cycles = 0;
    uint64_t sync_wait_sys_cycles = 0;
    uint64_t sync_wait_sfu_cycles = 0;
    uint64_t dma_burst_count = 0;
    uint64_t dma_beat_count = 0;
    uint64_t dma_read_burst_count = 0;
    uint64_t dma_write_burst_count = 0;
    uint64_t dma_read_beat_count = 0;
    uint64_t dma_write_beat_count = 0;
    uint64_t helper_busy_cycles = 0;
    uint64_t sfu_busy_cycles = 0;
    uint64_t systolic_busy_cycles = 0;
    uint64_t systolic_load_cycles = 0;
    uint64_t systolic_data_cycles = 0;
    uint64_t systolic_k_boundary_cycles = 0;
    uint64_t systolic_flush_cycles = 0;
    uint64_t systolic_drain_cycles = 0;
    uint64_t systolic_other_cycles = 0;
    uint64_t systolic_compute_steps = 0;
    // T0.2: cycles the fetch unit stalled on the shared AXI read port (fetch/DMA
    // contention). Lets the overlap campaign separate real exposed DMA from
    // instruction-fetch starvation.
    uint64_t fetch_ar_stall_cycles = 0;
    // Shared-Port-A arbitration (DMA vs systolic). `dma_sys_cobusy_cycles` is
    // the denominator: a zero loss count is meaningless if the two engines
    // never overlapped. Any nonzero `sys_porta_lost` is silent corruption —
    // see the block comment in taccel_top.sv.
    uint64_t dma_sys_cobusy_cycles = 0;
    uint64_t sys_porta_lost = 0;
    uint64_t sys_porta_lost_wr = 0;
    uint64_t sys_porta_lost_abuf = 0;
    uint64_t sys_porta_lost_wbuf = 0;
    uint64_t sys_porta_lost_accum = 0;
    // The ACCUM losses split into harmless and corrupting. A dropped PRECLEAR
    // write only loses zeros that ST_DRAIN_WR overwrites anyway; a dropped
    // DRAIN write loses a real accumulator result forever.
    uint64_t sys_porta_lost_preclear = 0;
    uint64_t dma_sys_coaccess_same_buf = 0;
    uint64_t dma_sys_coaccess_diff_buf = 0;
    uint64_t sys_a_abuf_cycles = 0;
    uint64_t dma_a_abuf_cycles = 0;
    uint64_t sys_porta_lost_drain = 0;
    bool forbidden_overlap_violation = false;
    bool fault_context_valid = false;
    uint64_t fault_pc = 0;
    int fault_opcode = 0;
    bool fault_opcode_valid = false;
    int fault_source = 0;
    int latched_fault_code = 0;
    std::vector<int32_t> logits;
    std::vector<std::string> violations;
};

struct RetireEvent {
    uint64_t cycle = 0;
    uint64_t pc = 0;
    int opcode = 0;
    // T0.2 exposure census: cumulative counters snapshotted AT this retire. The
    // profiler diffs consecutive events, so the gap before opcode i carries
    // (dma_beats[i]-dma_beats[i-1]) beats of which (dma_cobusy[i]-..[i-1])
    // overlapped the systolic; the remainder is exposed DMA, attributed to the
    // op whose gap it fell in. Bucketing by pc-range gives per-phase exposure
    // (lm_head vs fc2 vs attention).
    uint64_t dma_beats = 0;
    uint64_t dma_cobusy = 0;
    uint64_t fetch_stall = 0;
};

struct SnapshotRequest {
    uint64_t pc = 0;
    int event_index = 0;
    std::string node_name;
    int buf_id = 0;
    int offset_units = 0;
    int mem_rows = 0;
    int mem_cols = 0;
    int logical_rows = 0;
    int logical_cols = 0;
    int full_rows = 0;
    int full_cols = 0;
    int row_start = 0;
    std::string dtype;
    double scale = 0.0;
    std::string source;
    std::string capture_phase = "retire_cycle";
};

struct SnapshotCapture {
    SnapshotRequest req;
    std::string status;
    uint64_t cycle = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
};

struct PendingSnapshotCapture {
    SnapshotRequest req;
    uint64_t due_cycle = 0;
    // #114: when true, capture when the systolic array is idle (ACCUM drain
    // complete) instead of at due_cycle. Used only for buf_id==BUF_ACCUM —
    // accum_read_logical_i32 is byte-exact on a settled ACCUM but reads
    // all-zeros if the snapshot anchor PC retires before ST_DRAIN_WR runs.
    bool wait_sys_idle = false;
};

uint16_t read_be16(const std::vector<uint8_t>& data, size_t off) {
    if (off + 2 > data.size()) {
        throw std::runtime_error("Unexpected EOF while reading BE16");
    }
    return (uint16_t(data[off]) << 8) | uint16_t(data[off + 1]);
}

uint32_t read_be32(const std::vector<uint8_t>& data, size_t off) {
    if (off + 4 > data.size()) {
        throw std::runtime_error("Unexpected EOF while reading BE32");
    }
    return (uint32_t(data[off]) << 24) |
           (uint32_t(data[off + 1]) << 16) |
           (uint32_t(data[off + 2]) << 8) |
           uint32_t(data[off + 3]);
}

// Validate file ranges before allocating DRAM. For regular files the only
// large buffer is DRAM itself. A pipe still needs buffering to get its length.
class BinaryInput {
    std::ifstream file_;
    std::vector<uint8_t> buffered_;
    size_t size_ = 0;
    size_t pos_ = 0;

public:
    explicit BinaryInput(const std::string& path) {
        if (path.empty()) return;  // Optional runtime input.
        file_.open(path, std::ios::binary);
        if (!file_) {
            throw std::runtime_error("Failed to open file: " + path);
        }
        file_.seekg(0, std::ios::end);
        const std::streamoff end = file_.tellg();
        if (end < 0) {
            file_.clear();
            buffered_.assign(std::istreambuf_iterator<char>(file_), {});
            size_ = buffered_.size();
            return;
        }
        if (uint64_t(end) > std::numeric_limits<size_t>::max() || !file_.seekg(0)) {
            throw std::runtime_error("Failed to size file: " + path);
        }
        size_ = static_cast<size_t>(end);
    }

    size_t size() const { return size_; }

    void read(uint8_t* dst, size_t count) {
        if (!count) return;
        if (count > size_ - pos_) throw std::runtime_error("Unexpected EOF in binary input");
        if (!buffered_.empty()) {
            std::memcpy(dst, buffered_.data() + pos_, count);
        } else if (!file_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count))) {
            throw std::runtime_error("Failed to read binary input");
        }
        pos_ += count;
    }
};

void write_text_file(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open output file: " + path);
    }
    f << text;
}

void write_dram_range(const std::string& path, const AXI4SlaveModel& dram,
                      uint64_t offset, uint64_t size) {
    const uint64_t max_size = uint64_t(std::numeric_limits<size_t>::max());
    if (offset > max_size || size > max_size || offset > max_size - size) {
        throw std::runtime_error("DRAM dump is too large for this host");
    }
    if (offset + size > uint64_t(dram.size())) {
        throw std::runtime_error("DRAM dump range exceeds simulated DRAM size");
    }
    // Write directly while the simulated memory is alive. Bound each write
    // even when the dump spans more than a host stream can write at once.
    const uint8_t* data = dram.data_at(size_t(offset), size_t(size));
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output file: " + path);
    while (size && out) {
        const auto n = std::min<uint64_t>(size, 1024 * 1024);
        out.write(reinterpret_cast<const char*>(data), std::streamsize(n));
        data += n;
        size -= n;
    }
    out.close();
    if (!out) throw std::runtime_error("Failed to write DRAM dump: " + path);
}

std::string json_escape(const std::string& in) {
    std::ostringstream oss;
    for (char ch : in) {
        switch (ch) {
            case '\\': oss << "\\\\"; break;
            case '"':  oss << "\\\""; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << int(static_cast<unsigned char>(ch))
                        << std::dec << std::setfill(' ');
                } else {
                    oss << ch;
                }
                break;
        }
    }
    return oss.str();
}

std::string fault_source_name(int src) {
    switch (src) {
        case 0: return "none";
        case 1: return "fetch";
        case 2: return "dma";
        case 3: return "helper";
        case 4: return "sfu";
        case 5: return "sram";
        case 6: return "control";
        default: return "unknown";
    }
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    std::stringstream ss(line);
    while (std::getline(ss, field, ',')) {
        fields.push_back(field);
    }
    return fields;
}

std::vector<SnapshotRequest> load_snapshot_requests(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("Failed to open snapshot request file: " + path);
    }

    std::vector<SnapshotRequest> requests;
    std::string line;
    int lineno = 0;
    while (std::getline(f, line)) {
        lineno++;
        if (line.empty()) {
            continue;
        }
        const auto fields = split_csv_line(line);
        if (fields.size() != 15 && fields.size() != 16) {
            std::ostringstream oss;
            oss << "Bad snapshot request line " << lineno << ": expected 15 or 16 CSV fields";
            throw std::runtime_error(oss.str());
        }

        SnapshotRequest req;
        req.pc = std::stoull(fields[0]);
        req.event_index = std::stoi(fields[1]);
        req.node_name = fields[2];
        req.buf_id = std::stoi(fields[3]);
        req.offset_units = std::stoi(fields[4]);
        req.mem_rows = std::stoi(fields[5]);
        req.mem_cols = std::stoi(fields[6]);
        req.logical_rows = std::stoi(fields[7]);
        req.logical_cols = std::stoi(fields[8]);
        req.full_rows = std::stoi(fields[9]);
        req.full_cols = std::stoi(fields[10]);
        req.row_start = std::stoi(fields[11]);
        req.dtype = fields[12];
        req.scale = std::stod(fields[13]);
        req.source = fields[14];
        if (fields.size() == 16) {
            req.capture_phase = fields[15];
        }
        if (req.capture_phase != "retire_cycle" && req.capture_phase != "retire_plus_1") {
            std::ostringstream oss;
            oss << "Bad snapshot request line " << lineno
                << ": unsupported capture_phase " << req.capture_phase;
            throw std::runtime_error(oss.str());
        }
        requests.push_back(req);
    }

    std::sort(
        requests.begin(),
        requests.end(),
        [](const SnapshotRequest& lhs, const SnapshotRequest& rhs) {
            if (lhs.pc != rhs.pc) {
                return lhs.pc < rhs.pc;
            }
            return lhs.event_index < rhs.event_index;
        }
    );
    return requests;
}

std::string snapshot_manifest_to_json(const std::vector<SnapshotCapture>& captures) {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"entries\": [\n";
    for (size_t i = 0; i < captures.size(); ++i) {
        const auto& cap = captures[i];
        oss << "    {\n";
        oss << "      \"pc\": " << cap.req.pc << ",\n";
        oss << "      \"event_index\": " << cap.req.event_index << ",\n";
        oss << "      \"node_name\": \"" << json_escape(cap.req.node_name) << "\",\n";
        oss << "      \"buf_id\": " << cap.req.buf_id << ",\n";
        oss << "      \"offset_units\": " << cap.req.offset_units << ",\n";
        oss << "      \"mem_rows\": " << cap.req.mem_rows << ",\n";
        oss << "      \"mem_cols\": " << cap.req.mem_cols << ",\n";
        oss << "      \"logical_rows\": " << cap.req.logical_rows << ",\n";
        oss << "      \"logical_cols\": " << cap.req.logical_cols << ",\n";
        oss << "      \"full_rows\": " << cap.req.full_rows << ",\n";
        oss << "      \"full_cols\": " << cap.req.full_cols << ",\n";
        oss << "      \"row_start\": " << cap.req.row_start << ",\n";
        oss << "      \"dtype\": \"" << json_escape(cap.req.dtype) << "\",\n";
        oss << "      \"scale\": " << cap.req.scale << ",\n";
        oss << "      \"source\": \"" << json_escape(cap.req.source) << "\",\n";
        oss << "      \"capture_phase\": \"" << json_escape(cap.req.capture_phase) << "\",\n";
        oss << "      \"status\": \"" << json_escape(cap.status) << "\",\n";
        oss << "      \"cycle\": " << cap.cycle << ",\n";
        oss << "      \"byte_offset\": " << cap.byte_offset << ",\n";
        oss << "      \"byte_size\": " << cap.byte_size << "\n";
        oss << "    }";
        if (i + 1 != captures.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

ProgramLayout parse_program_header(BinaryInput& input) {
    if (input.size() < kLegacyHeaderSize) {
        throw std::runtime_error("Program too short for header");
    }

    std::vector<uint8_t> bytes(kHeaderSize);
    input.read(bytes.data(), kLegacyHeaderSize);
    const uint32_t magic = read_be32(bytes, 0);
    const uint16_t version = read_be16(bytes, 4);
    if (magic != kMagic) {
        throw std::runtime_error("Bad program magic");
    }

    ProgramLayout program;
    size_t header_size = kLegacyHeaderSize;
    const uint32_t data_offset = read_be32(bytes, 12);
    program.data_size = read_be32(bytes, 16);
    const uint64_t data_end = uint64_t(data_offset) + program.data_size;
    if (version == kRuntimeMetadataVersion || version == kVersion) {
        if (input.size() < kHeaderSize) {
            throw std::runtime_error("Program too short for v2/v3 header");
        }
        header_size = kHeaderSize;
        input.read(bytes.data() + kLegacyHeaderSize, kHeaderSize - kLegacyHeaderSize);
        program.data_base = read_be32(bytes, 24);
        program.input_offset = read_be32(bytes, 28);
        program.pos_embed_patch_dram_offset = read_be32(bytes, 32);
        program.pos_embed_cls_dram_offset = read_be32(bytes, 36);
        program.cls_token_dram_offset = read_be32(bytes, 40);
        if (version == kVersion) {
            const uint32_t metadata_offset = read_be32(bytes, 44);
            const uint32_t metadata_size = read_be32(bytes, 48);
            if ((metadata_offset != 0 || metadata_size != 0) &&
                (metadata_offset < data_end ||
                 uint64_t(metadata_offset) + metadata_size > input.size())) {
                throw std::runtime_error("Invalid metadata range in ProgramBinary");
            }
        }
    } else if (version != kLegacyVersion) {
        throw std::runtime_error("Unsupported ProgramBinary version");
    }

    if (data_offset < header_size) {
        throw std::runtime_error("Program data offset overlaps header");
    }
    if (data_end > input.size()) {
        throw std::runtime_error("Program data range exceeds file size");
    }

    program.instruction_size = data_offset - header_size;
    if (!program.data_base) {
        program.data_base = (program.instruction_size + 15u) & ~size_t(15u);
    }
    if (program.data_base < program.instruction_size) {
        throw std::runtime_error("Program data_base is smaller than instruction payload");
    }
    return program;
}

size_t required_dram_size(const ProgramLayout& program, size_t patch_size, size_t cls_size) {
    size_t need = 16 * 1024 * 1024;
    const auto include_range = [&need](size_t offset, size_t size) {
        constexpr size_t limit = std::numeric_limits<size_t>::max() - 4096;
        if (offset > limit || size > limit - offset) {
            throw std::runtime_error("Program DRAM range is too large for this host");
        }
        need = std::max(need, offset + size + 4096);
    };
    include_range(program.data_base, program.data_size);
    if (patch_size) {
        include_range(program.input_offset, patch_size);
        include_range(program.pos_embed_patch_dram_offset, patch_size);
    }
    if (cls_size) {
        include_range(program.cls_token_dram_offset, cls_size);
        include_range(program.pos_embed_cls_dram_offset, cls_size);
    }
    return need;
}

tbutil::SimHarness load_program(const CliOptions& opts) {
    BinaryInput input(opts.program_path);
    const ProgramLayout program = parse_program_header(input);
    BinaryInput patches(opts.patches_raw_path);
    BinaryInput cls(opts.cls_raw_path);

    // parse_args requires positive dimensions when patches are supplied.
    const size_t rows = patches.size() ? opts.patch_rows : 0;
    const size_t cols = patches.size() ? opts.patch_cols : 0;
    const size_t stride = (cols + 15u) & ~size_t(15u);
    if (rows && stride > std::numeric_limits<size_t>::max() / rows) {
        throw std::runtime_error("Patch input is too large for this host");
    }
    if (patches.size() != rows * cols) {
        std::ostringstream oss;
        oss << "Patch input size mismatch: expected " << rows * cols
            << " bytes, got " << patches.size();
        throw std::runtime_error(oss.str());
    }
    const size_t patch_size = rows * stride;

    // The file stores instructions and data consecutively. The gap at their
    // DRAM addresses is zero from construction. Metadata is never loaded.
    tbutil::SimHarness sim(required_dram_size(program, patch_size, cls.size()));
    auto& dram = sim.dram;
    input.read(dram.data_at(0, program.instruction_size), program.instruction_size);
    input.read(dram.data_at(program.data_base, program.data_size), program.data_size);

    if (patch_size) {
        std::vector<uint8_t> abuf;
        if (!program.input_offset) {
            const auto& mem = sim.dut->rootp->taccel_top__DOT__u_sram__DOT__u_abuf__DOT__u_impl__DOT__mem;
            if (patch_size > mem.size() * 16) {
                throw std::runtime_error("Patch input exceeds ABUF size");
            }
            abuf.resize(patch_size);
        }
        uint8_t* dst = program.input_offset ? dram.data_at(program.input_offset, patch_size) : abuf.data();
        for (size_t r = 0; r < rows; ++r) {
            patches.read(dst, cols);
            std::memset(dst + cols, 0, stride - cols);
            dst += stride;
        }
        if (!program.input_offset) {
            tbutil::sram_write_bytes(sim.dut.get(), tbutil::BUF_ABUF_ID, 0, abuf);
        }
    }
    if (cls.size() && program.cls_token_dram_offset) {
        cls.read(dram.data_at(program.cls_token_dram_offset, cls.size()), cls.size());
    }
    if (opts.folded_pos_embed) {
        if (patch_size && program.pos_embed_patch_dram_offset) {
            std::memset(dram.data_at(program.pos_embed_patch_dram_offset, patch_size), 0, patch_size);
        }
        if (cls.size() && program.pos_embed_cls_dram_offset) {
            std::memset(dram.data_at(program.pos_embed_cls_dram_offset, cls.size()), 0, cls.size());
        }
    }
    return sim;
}

Summary build_summary(Vtaccel_top* dut, int num_classes) {
    auto* root = dut->rootp;
    Summary summary;
    summary.done = dut->done;
    summary.fault = dut->fault;
    summary.fault_code = dut->fault_code;
    summary.cycles = root->taccel_top__DOT__obs_cycle_count_q;
    summary.sfu_synth_mode = root->taccel_top__DOT__obs_sfu_synth_mode_w;
    summary.helper_synth_mode = root->taccel_top__DOT__obs_helper_synth_mode_w;
    summary.fetch_buffer_enabled = root->taccel_top__DOT__obs_fetch_buffer_enable_w;
    summary.instruction_read_count = root->taccel_top__DOT__obs_fetch_read_count_q;
    summary.retired_instructions = root->taccel_top__DOT__obs_retired_insn_count_q;
    summary.sync_wait_dma_cycles = root->taccel_top__DOT__obs_sync_wait_dma_cycles_q;
    summary.sync_wait_sys_cycles = root->taccel_top__DOT__obs_sync_wait_sys_cycles_q;
    summary.sync_wait_sfu_cycles = root->taccel_top__DOT__obs_sync_wait_sfu_cycles_q;
    summary.dma_burst_count = root->taccel_top__DOT__obs_dma_burst_count_q;
    summary.dma_beat_count = root->taccel_top__DOT__obs_dma_beat_count_q;
    summary.dma_read_burst_count = root->taccel_top__DOT__obs_dma_read_burst_count_q;
    summary.dma_write_burst_count = root->taccel_top__DOT__obs_dma_write_burst_count_q;
    summary.dma_read_beat_count = root->taccel_top__DOT__obs_dma_read_beat_count_q;
    summary.dma_write_beat_count = root->taccel_top__DOT__obs_dma_write_beat_count_q;
    summary.helper_busy_cycles = root->taccel_top__DOT__obs_helper_busy_cycles_q;
    summary.sfu_busy_cycles = root->taccel_top__DOT__obs_sfu_busy_cycles_q;
    summary.systolic_busy_cycles = root->taccel_top__DOT__obs_sys_busy_cycles_q;
    summary.systolic_load_cycles = root->taccel_top__DOT__obs_sys_load_cycles_q;
    summary.systolic_data_cycles = root->taccel_top__DOT__obs_sys_data_cycles_q;
    summary.systolic_k_boundary_cycles = root->taccel_top__DOT__obs_sys_k_boundary_cycles_q;
    summary.systolic_flush_cycles = root->taccel_top__DOT__obs_sys_flush_cycles_q;
    summary.systolic_drain_cycles = root->taccel_top__DOT__obs_sys_drain_cycles_q;
    summary.systolic_other_cycles = root->taccel_top__DOT__obs_sys_other_cycles_q;
    summary.systolic_compute_steps = root->taccel_top__DOT__obs_sys_compute_steps_q;
    summary.dma_sys_cobusy_cycles = root->taccel_top__DOT__obs_dma_sys_cobusy_cycles_q;
    summary.fetch_ar_stall_cycles = root->taccel_top__DOT__obs_fetch_ar_stall_cycles_q;
    summary.sys_porta_lost = root->taccel_top__DOT__obs_sys_porta_lost_q;
    summary.sys_porta_lost_wr = root->taccel_top__DOT__obs_sys_porta_lost_wr_q;
    summary.sys_porta_lost_abuf = root->taccel_top__DOT__obs_sys_porta_lost_abuf_q;
    summary.sys_porta_lost_wbuf = root->taccel_top__DOT__obs_sys_porta_lost_wbuf_q;
    summary.sys_porta_lost_accum = root->taccel_top__DOT__obs_sys_porta_lost_accum_q;
    summary.sys_porta_lost_preclear = root->taccel_top__DOT__obs_sys_porta_lost_preclear_q;
    summary.dma_sys_coaccess_same_buf = root->taccel_top__DOT__obs_dma_sys_coaccess_same_buf_q;
    summary.dma_sys_coaccess_diff_buf = root->taccel_top__DOT__obs_dma_sys_coaccess_diff_buf_q;
    summary.sys_a_abuf_cycles = root->taccel_top__DOT__obs_sys_a_abuf_cycles_q;
    summary.dma_a_abuf_cycles = root->taccel_top__DOT__obs_dma_a_abuf_cycles_q;
    summary.sys_porta_lost_drain = root->taccel_top__DOT__obs_sys_porta_lost_drain_q;
    summary.forbidden_overlap_violation = root->taccel_top__DOT__obs_forbidden_overlap_violation_q;
    summary.fault_context_valid = root->taccel_top__DOT__obs_fault_valid_q;
    summary.fault_pc = root->taccel_top__DOT__obs_fault_pc_q;
    summary.fault_opcode = root->taccel_top__DOT__obs_fault_opcode_q;
    summary.fault_opcode_valid = root->taccel_top__DOT__obs_fault_opcode_valid_q;
    summary.fault_source = root->taccel_top__DOT__obs_fault_source_q;
    summary.latched_fault_code = root->taccel_top__DOT__obs_fault_code_q;

    if (summary.done) {
        summary.status = "halted";
    } else if (summary.fault) {
        summary.status = "fault";
    }

    const auto logits_bytes = tbutil::sram_read_bytes(dut, tbutil::BUF_ACCUM_ID, 0,
                                                      size_t(num_classes) * 4u);
    summary.logits = tbutil::unpack_i32_le(logits_bytes);

    if (summary.fault && summary.fault_code == 0) {
        summary.violations.push_back("terminal_fault_has_zero_fault_code");
    }
    if (summary.fault && summary.fault_context_valid &&
        summary.latched_fault_code == 0) {
        summary.violations.push_back("latched_fault_context_has_zero_fault_code");
    }
    if (summary.forbidden_overlap_violation) {
        summary.violations.push_back("forbidden_async_engine_overlap");
    }
    const uint64_t phase_total = summary.systolic_load_cycles + summary.systolic_data_cycles +
        summary.systolic_k_boundary_cycles + summary.systolic_flush_cycles +
        summary.systolic_drain_cycles + summary.systolic_other_cycles;
    if (phase_total != summary.systolic_busy_cycles)
        summary.violations.push_back("systolic_phase_count_mismatch");
    if (summary.systolic_compute_steps != summary.systolic_data_cycles + summary.systolic_flush_cycles)
        summary.violations.push_back("systolic_compute_step_count_mismatch");
    if (summary.dma_beat_count != summary.dma_read_beat_count + summary.dma_write_beat_count ||
        summary.dma_burst_count != summary.dma_read_burst_count + summary.dma_write_burst_count)
        summary.violations.push_back("dma_direction_count_mismatch");

    return summary;
}

std::string summary_to_json(const Summary& summary) {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"status\": \"" << json_escape(summary.status) << "\",\n";
    oss << "  \"done\": " << (summary.done ? "true" : "false") << ",\n";
    oss << "  \"fault\": " << (summary.fault ? "true" : "false") << ",\n";
    oss << "  \"fault_code\": " << summary.fault_code << ",\n";
    oss << "  \"timeout\": " << (summary.timeout ? "true" : "false") << ",\n";
    if (!summary.parse_error.empty()) {
        oss << "  \"parse_error\": \"" << json_escape(summary.parse_error) << "\",\n";
    } else {
        oss << "  \"parse_error\": null,\n";
    }
    oss << "  \"cycles\": " << summary.cycles << ",\n";
    if (summary.stream_gemv_dispatches) {
        oss << "  \"stream_gemv_dispatches\": " << summary.stream_gemv_dispatches << ",\n";
        oss << "  \"stream_gemv_cycles\": " << summary.stream_gemv_cycles << ",\n";
        oss << "  \"stream_gemv_beats\": " << summary.stream_gemv_beats << ",\n";
    }
    oss << "  \"vector_busy_cycles\": " << summary.vector_busy_cycles << ",\n";
    // Keep reports for existing serialized programs byte-compatible.
    if (summary.vector_dma_overlap_cycles)
        oss << "  \"vector_dma_overlap_cycles\": " << summary.vector_dma_overlap_cycles << ",\n";
    oss << "  \"vector_dispatches\": " << summary.vector_dispatches << ",\n";
    oss << "  \"array_steps\": " << summary.array_steps << ",\n";
    auto bank_json = [&](const char *name, const BankAccesses& bank) {
        oss << "    \"" << name << "\": {\"reads\": " << bank.reads
            << ", \"writes\": " << bank.writes << "}";
    };
    oss << "  \"sram_accesses\": {\n";
    bank_json("abuf", summary.abuf);
    oss << ",\n";
    bank_json("wbuf", summary.wbuf);
    oss << ",\n";
    bank_json("accum", summary.accum);
    oss << "\n  },\n";
    oss << "  \"configuration\": {\n";
    oss << "    \"sfu_synth_mode\": " << summary.sfu_synth_mode << ",\n";
    oss << "    \"helper_synth_mode\": " << summary.helper_synth_mode << ",\n";
    oss << "    \"fetch_buffer_enabled\": "
        << (summary.fetch_buffer_enabled ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"instruction_read_count\": " << summary.instruction_read_count << ",\n";
    oss << "  \"retired_instructions\": " << summary.retired_instructions << ",\n";
    oss << "  \"sync_wait_cycles\": {\n";
    oss << "    \"dma\": " << summary.sync_wait_dma_cycles << ",\n";
    oss << "    \"systolic\": " << summary.sync_wait_sys_cycles << ",\n";
    oss << "    \"sfu\": " << summary.sync_wait_sfu_cycles << "\n";
    oss << "  },\n";
    oss << "  \"dma\": {\n";
    oss << "    \"burst_count\": " << summary.dma_burst_count << ",\n";
    oss << "    \"beat_count\": " << summary.dma_beat_count << ",\n";
    oss << "    \"accepted_bytes\": " << summary.dma_beat_count * 16 << ",\n";
    oss << "    \"read_burst_count\": " << summary.dma_read_burst_count << ",\n";
    oss << "    \"write_burst_count\": " << summary.dma_write_burst_count << ",\n";
    oss << "    \"read_beat_count\": " << summary.dma_read_beat_count << ",\n";
    oss << "    \"write_beat_count\": " << summary.dma_write_beat_count << ",\n";
    oss << "    \"read_bytes\": " << summary.dma_read_beat_count * 16 << ",\n";
    oss << "    \"write_bytes\": " << summary.dma_write_beat_count * 16 << "\n";
    oss << "  },\n";
    oss << "  \"busy_cycles\": {\n";
    oss << "    \"helper\": " << summary.helper_busy_cycles << ",\n";
    oss << "    \"sfu\": " << summary.sfu_busy_cycles << ",\n";
    oss << "    \"systolic\": " << summary.systolic_busy_cycles << "\n";
    oss << "  },\n";
    oss << "  \"fetch_ar_stall_cycles\": " << summary.fetch_ar_stall_cycles << ",\n";
    oss << "  \"systolic_phases\": {\n";
    oss << "    \"load_cycles\": " << summary.systolic_load_cycles << ",\n";
    oss << "    \"data_cycles\": " << summary.systolic_data_cycles << ",\n";
    oss << "    \"k_boundary_cycles\": " << summary.systolic_k_boundary_cycles << ",\n";
    oss << "    \"flush_cycles\": " << summary.systolic_flush_cycles << ",\n";
    oss << "    \"drain_cycles\": " << summary.systolic_drain_cycles << ",\n";
    oss << "    \"other_cycles\": " << summary.systolic_other_cycles << ",\n";
    oss << "    \"compute_steps\": " << summary.systolic_compute_steps << "\n";
    oss << "  },\n";
    // Shared-Port-A arbitration. `dma_sys_cobusy` is the denominator; any
    // nonzero `sys_lost` is a silently dropped systolic access.
    oss << "  \"port_a\": {\n";
    oss << "    \"dma_sys_cobusy\": " << summary.dma_sys_cobusy_cycles << ",\n";
    oss << "    \"sys_lost\": " << summary.sys_porta_lost << ",\n";
    oss << "    \"sys_lost_write\": " << summary.sys_porta_lost_wr << ",\n";
    oss << "    \"sys_lost_abuf\": " << summary.sys_porta_lost_abuf << ",\n";
    oss << "    \"sys_lost_wbuf\": " << summary.sys_porta_lost_wbuf << ",\n";
    oss << "    \"sys_lost_accum\": " << summary.sys_porta_lost_accum << ",\n";
    oss << "    \"sys_lost_preclear\": " << summary.sys_porta_lost_preclear << ",\n";
    oss << "    \"sys_lost_drain\": " << summary.sys_porta_lost_drain << ",\n";
    oss << "    \"coaccess_same_buf\": " << summary.dma_sys_coaccess_same_buf << ",\n";
    oss << "    \"coaccess_diff_buf\": " << summary.dma_sys_coaccess_diff_buf << ",\n";
    oss << "    \"sys_a_abuf_cycles\": " << summary.sys_a_abuf_cycles << ",\n";
    oss << "    \"dma_a_abuf_cycles\": " << summary.dma_a_abuf_cycles << "\n";
    oss << "  },\n";
    oss << "  \"forbidden_overlap_violation\": "
        << (summary.forbidden_overlap_violation ? "true" : "false") << ",\n";
    oss << "  \"fault_context\": {\n";
    oss << "    \"valid\": " << (summary.fault_context_valid ? "true" : "false") << ",\n";
    oss << "    \"pc\": " << summary.fault_pc << ",\n";
    oss << "    \"opcode\": " << summary.fault_opcode << ",\n";
    oss << "    \"opcode_valid\": " << (summary.fault_opcode_valid ? "true" : "false") << ",\n";
    oss << "    \"source\": " << summary.fault_source << ",\n";
    oss << "    \"source_name\": \"" << fault_source_name(summary.fault_source) << "\",\n";
    oss << "    \"fault_code\": " << summary.latched_fault_code << "\n";
    oss << "  },\n";
    oss << "  \"violations\": [";
    for (size_t i = 0; i < summary.violations.size(); ++i) {
        if (i != 0) {
            oss << ", ";
        }
        oss << "\"" << json_escape(summary.violations[i]) << "\"";
    }
    oss << "],\n";
    oss << "  \"logits\": [";
    for (size_t i = 0; i < summary.logits.size(); ++i) {
        if (i != 0) {
            oss << ", ";
        }
        oss << summary.logits[i];
    }
    oss << "]\n";
    oss << "}\n";
    return oss.str();
}

void write_trace(const std::string& path, const std::vector<RetireEvent>& retire_events,
                 const Summary& summary) {
    std::ofstream oss(path, std::ios::binary);
    if (!oss) throw std::runtime_error("Failed to open output file: " + path);
    oss << "{\n";
    oss << "  \"retire_events\": [\n";
    for (size_t i = 0; i < retire_events.size(); ++i) {
        const auto& ev = retire_events[i];
        oss << "    {\"cycle\": " << ev.cycle
            << ", \"pc\": " << ev.pc
            << ", \"opcode\": " << ev.opcode
            << ", \"dma_beats\": " << ev.dma_beats
            << ", \"dma_cobusy\": " << ev.dma_cobusy
            << ", \"fetch_stall\": " << ev.fetch_stall << "}";
        if (i + 1 != retire_events.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << "  ],\n";
    oss << "  \"final_fault_context\": {\n";
    oss << "    \"valid\": " << (summary.fault_context_valid ? "true" : "false") << ",\n";
    oss << "    \"pc\": " << summary.fault_pc << ",\n";
    oss << "    \"opcode\": " << summary.fault_opcode << ",\n";
    oss << "    \"opcode_valid\": " << (summary.fault_opcode_valid ? "true" : "false") << ",\n";
    oss << "    \"source\": " << summary.fault_source << ",\n";
    oss << "    \"fault_code\": " << summary.latched_fault_code << "\n";
    oss << "  },\n";
    oss << "  \"forbidden_overlap_violation\": "
        << (summary.forbidden_overlap_violation ? "true" : "false") << "\n";
    oss << "}\n";
    oss.close();
    if (!oss) throw std::runtime_error("Failed to write trace: " + path);
}

void print_usage(const char* argv0) {
    std::cerr
        << "Usage: " << argv0 << " --program <program.bin> --json-out <summary.json> [options]\n"
        << "Options:\n"
        << "  --trace-json-out <path>      Optional retire/fault trace JSON\n"
        << "  --snapshot-request <path>    Optional CSV snapshot request list\n"
        << "  --snapshot-manifest-out <p>  Snapshot manifest JSON output\n"
        << "  --snapshot-data-out <path>   Snapshot raw-data binary output\n"
        << "  --systolic-window-start-pc <pc> Start PC for optional systolic microtrace window\n"
        << "  --systolic-window-end-pc <pc>   End PC for optional systolic microtrace window\n"
        << "  --systolic-window-json-out <p>  Optional systolic microtrace JSON output\n"
        << "  --accum-write-start-pc <pc>   Start PC for optional ACCUM write provenance window\n"
        << "  --accum-write-end-pc <pc>     End PC for optional ACCUM write provenance window\n"
        << "  --accum-write-json-out <path> Optional ACCUM write provenance JSON output\n"
        << "  --sram-write-start-pc <pc>    Start PC for optional generic SRAM write provenance window\n"
        << "  --sram-write-end-pc <pc>      End PC for optional generic SRAM write provenance window\n"
        << "  --sram-write-json-out <path>  Optional generic SRAM write provenance JSON output\n"
        << "  --systolic-hidden-snapshot-pc <pc> Tagged retire PC for optional hidden systolic snapshot\n"
        << "  --systolic-hidden-snapshot-json-out <path> Optional hidden systolic snapshot JSON output\n"
        << "  --dram-dump-offset <bytes>   Byte offset for optional DRAM dump\n"
        << "  --dram-dump-size <bytes>     Byte count for optional DRAM dump\n"
        << "  --dram-dump-out <path>       Optional raw DRAM dump output\n"
        << "  --patches-raw <path>         Raw INT8 patch rows\n"
        << "  --patch-rows <rows>          Patch row count for raw input\n"
        << "  --patch-cols <cols>          Patch column count before 16-byte padding\n"
        << "  --cls-raw <path>             Optional raw INT8 CLS row\n"
        << "  --folded-pos-embed           Zero folded position-embedding regions\n"
        << "  --num-classes <n>            Number of ACCUM logits to dump (default 1000)\n"
        << "  --max-cycles <n>             Timeout budget (default 500000)\n"
        << "  --latency <n>                AXI memory latency in cycles (default 2)\n"
        << "  --inject-next-rresp <0..3>   Inject next AXI read response code\n"
        << "  --inject-next-rlast <0|1>    Override next AXI read last flag\n"
        << "  --inject-next-bresp <0..3>   Inject next AXI write response code\n"
        << "  --inject-rresp-at <b:r[:l]>  Inject read beat b with resp r and optional last l\n"
        << "  --inject-rresp-addr <a:r[:l]> Inject read address a with resp r and optional last l\n"
        << "  --inject-bresp-at <b:r>      Inject write response b with resp r\n";
}

CliOptions::ReadInjection parse_read_injection_spec(const std::string& spec) {
    CliOptions::ReadInjection inj;
    size_t first = spec.find(':');
    if (first == std::string::npos) {
        throw std::runtime_error("Bad --inject-rresp-at format");
    }
    size_t second = spec.find(':', first + 1);
    inj.beat_idx = std::stoull(spec.substr(0, first));
    inj.resp = std::stoi(spec.substr(first + 1, second == std::string::npos
                                                  ? std::string::npos
                                                  : second - first - 1));
    if (second != std::string::npos) {
        inj.force_last = std::stoi(spec.substr(second + 1));
    }
    return inj;
}

CliOptions::BrespInjection parse_bresp_injection_spec(const std::string& spec) {
    CliOptions::BrespInjection inj;
    size_t first = spec.find(':');
    if (first == std::string::npos) {
        throw std::runtime_error("Bad --inject-bresp-at format");
    }
    inj.resp_idx = std::stoull(spec.substr(0, first));
    inj.resp = std::stoi(spec.substr(first + 1));
    return inj;
}

CliOptions::ReadAddrInjection parse_read_addr_injection_spec(const std::string& spec) {
    CliOptions::ReadAddrInjection inj;
    size_t first = spec.find(':');
    if (first == std::string::npos) {
        throw std::runtime_error("Bad --inject-rresp-addr format");
    }
    size_t second = spec.find(':', first + 1);
    inj.addr = std::stoull(spec.substr(0, first), nullptr, 0);
    inj.resp = std::stoi(spec.substr(first + 1, second == std::string::npos
                                                  ? std::string::npos
                                                  : second - first - 1));
    if (second != std::string::npos) {
        inj.force_last = std::stoi(spec.substr(second + 1));
    }
    return inj;
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--program") {
            opts.program_path = need_value("--program");
        } else if (arg == "--json-out") {
            opts.json_out_path = need_value("--json-out");
        } else if (arg == "--trace-json-out") {
            opts.trace_json_out_path = need_value("--trace-json-out");
        } else if (arg == "--snapshot-request") {
            opts.snapshot_request_path = need_value("--snapshot-request");
        } else if (arg == "--snapshot-manifest-out") {
            opts.snapshot_manifest_out_path = need_value("--snapshot-manifest-out");
        } else if (arg == "--snapshot-data-out") {
            opts.snapshot_data_out_path = need_value("--snapshot-data-out");
        } else if (arg == "--systolic-window-start-pc") {
            opts.systolic_window_start_pc = std::stoi(need_value("--systolic-window-start-pc"));
        } else if (arg == "--systolic-window-end-pc") {
            opts.systolic_window_end_pc = std::stoi(need_value("--systolic-window-end-pc"));
        } else if (arg == "--systolic-window-json-out") {
            opts.systolic_window_json_out_path = need_value("--systolic-window-json-out");
        } else if (arg == "--accum-write-start-pc") {
            opts.accum_write_start_pc = std::stoi(need_value("--accum-write-start-pc"));
        } else if (arg == "--accum-write-end-pc") {
            opts.accum_write_end_pc = std::stoi(need_value("--accum-write-end-pc"));
        } else if (arg == "--accum-write-json-out") {
            opts.accum_write_json_out_path = need_value("--accum-write-json-out");
        } else if (arg == "--sram-write-start-pc") {
            opts.sram_write_start_pc = std::stoi(need_value("--sram-write-start-pc"));
        } else if (arg == "--sram-write-end-pc") {
            opts.sram_write_end_pc = std::stoi(need_value("--sram-write-end-pc"));
        } else if (arg == "--sram-write-json-out") {
            opts.sram_write_json_out_path = need_value("--sram-write-json-out");
        } else if (arg == "--systolic-hidden-snapshot-pc") {
            opts.systolic_hidden_snapshot_pc = std::stoi(need_value("--systolic-hidden-snapshot-pc"));
        } else if (arg == "--systolic-hidden-snapshot-json-out") {
            opts.systolic_hidden_snapshot_json_out_path = need_value("--systolic-hidden-snapshot-json-out");
        } else if (arg == "--dram-dump-offset") {
            opts.dram_dump_offset = std::stoull(need_value("--dram-dump-offset"), nullptr, 0);
            opts.dram_dump_offset_set = true;
        } else if (arg == "--dram-dump-size") {
            opts.dram_dump_size = std::stoull(need_value("--dram-dump-size"), nullptr, 0);
            opts.dram_dump_size_set = true;
        } else if (arg == "--dram-dump-out") {
            opts.dram_dump_out_path = need_value("--dram-dump-out");
        } else if (arg == "--patches-raw") {
            opts.patches_raw_path = need_value("--patches-raw");
        } else if (arg == "--patch-rows") {
            opts.patch_rows = std::stoi(need_value("--patch-rows"));
        } else if (arg == "--patch-cols") {
            opts.patch_cols = std::stoi(need_value("--patch-cols"));
        } else if (arg == "--cls-raw") {
            opts.cls_raw_path = need_value("--cls-raw");
        } else if (arg == "--folded-pos-embed") {
            opts.folded_pos_embed = true;
        } else if (arg == "--num-classes") {
            opts.num_classes = std::stoi(need_value("--num-classes"));
        } else if (arg == "--max-cycles") {
            opts.max_cycles = std::stoi(need_value("--max-cycles"));
        } else if (arg == "--latency") {
            opts.latency = std::stoi(need_value("--latency"));
        } else if (arg == "--fast-beats") {
            opts.fast_beats = true;
        } else if (arg == "--beat-interval") {
            opts.beat_interval = std::stoi(need_value("--beat-interval"));
        } else if (arg == "--inject-next-rresp") {
            opts.inject_next_rresp = std::stoi(need_value("--inject-next-rresp"));
        } else if (arg == "--inject-next-rlast") {
            opts.inject_next_rlast = std::stoi(need_value("--inject-next-rlast"));
        } else if (arg == "--inject-next-bresp") {
            opts.inject_next_bresp = std::stoi(need_value("--inject-next-bresp"));
        } else if (arg == "--inject-rresp-at") {
            opts.inject_rresp_at.push_back(parse_read_injection_spec(need_value("--inject-rresp-at")));
        } else if (arg == "--inject-rresp-addr") {
            opts.inject_rresp_addr.push_back(parse_read_addr_injection_spec(need_value("--inject-rresp-addr")));
        } else if (arg == "--inject-bresp-at") {
            opts.inject_bresp_at.push_back(parse_bresp_injection_spec(need_value("--inject-bresp-at")));
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (opts.program_path.empty()) {
        throw std::runtime_error("--program is required");
    }
    if (opts.json_out_path.empty()) {
        throw std::runtime_error("--json-out is required");
    }
    if (!opts.patches_raw_path.empty() && (opts.patch_rows <= 0 || opts.patch_cols <= 0)) {
        throw std::runtime_error("--patch-rows and --patch-cols are required with --patches-raw");
    }
    const bool snapshot_enabled = !opts.snapshot_request_path.empty() ||
                                  !opts.snapshot_manifest_out_path.empty() ||
                                  !opts.snapshot_data_out_path.empty();
    if (snapshot_enabled &&
        (opts.snapshot_request_path.empty() ||
         opts.snapshot_manifest_out_path.empty() ||
         opts.snapshot_data_out_path.empty())) {
        throw std::runtime_error(
            "--snapshot-request, --snapshot-manifest-out, and --snapshot-data-out must be used together"
        );
    }
    const bool window_enabled = !opts.systolic_window_json_out_path.empty() ||
                                opts.systolic_window_start_pc >= 0 ||
                                opts.systolic_window_end_pc >= 0;
    if (window_enabled &&
        (opts.systolic_window_json_out_path.empty() ||
         opts.systolic_window_start_pc < 0 ||
         opts.systolic_window_end_pc < 0)) {
        throw std::runtime_error(
            "--systolic-window-start-pc, --systolic-window-end-pc, and --systolic-window-json-out must be used together"
        );
    }
    const bool accum_write_enabled = !opts.accum_write_json_out_path.empty() ||
                                     opts.accum_write_start_pc >= 0 ||
                                     opts.accum_write_end_pc >= 0;
    if (accum_write_enabled &&
        (opts.accum_write_json_out_path.empty() ||
         opts.accum_write_start_pc < 0 ||
         opts.accum_write_end_pc < 0)) {
        throw std::runtime_error(
            "--accum-write-start-pc, --accum-write-end-pc, and --accum-write-json-out must be used together"
        );
    }
    const bool sram_write_enabled = !opts.sram_write_json_out_path.empty() ||
                                    opts.sram_write_start_pc >= 0 ||
                                    opts.sram_write_end_pc >= 0;
    if (sram_write_enabled &&
        (opts.sram_write_json_out_path.empty() ||
         opts.sram_write_start_pc < 0 ||
         opts.sram_write_end_pc < 0)) {
        throw std::runtime_error(
            "--sram-write-start-pc, --sram-write-end-pc, and --sram-write-json-out must be used together"
        );
    }
    const bool hidden_snapshot_enabled = !opts.systolic_hidden_snapshot_json_out_path.empty() ||
                                         opts.systolic_hidden_snapshot_pc >= 0;
    if (hidden_snapshot_enabled &&
        (opts.systolic_hidden_snapshot_json_out_path.empty() ||
         opts.systolic_hidden_snapshot_pc < 0)) {
        throw std::runtime_error(
            "--systolic-hidden-snapshot-pc and --systolic-hidden-snapshot-json-out must be used together"
        );
    }
    const bool dram_dump_enabled = !opts.dram_dump_out_path.empty() ||
                                   opts.dram_dump_offset_set ||
                                   opts.dram_dump_size_set;
    if (dram_dump_enabled &&
        (opts.dram_dump_out_path.empty() ||
         !opts.dram_dump_offset_set ||
         !opts.dram_dump_size_set)) {
        throw std::runtime_error(
            "--dram-dump-offset, --dram-dump-size, and --dram-dump-out must be used together"
        );
    }
    if (dram_dump_enabled && opts.dram_dump_size == 0) {
        throw std::runtime_error("--dram-dump-size must be greater than zero");
    }
    if (dram_dump_enabled &&
        opts.dram_dump_offset > std::numeric_limits<uint64_t>::max() - opts.dram_dump_size) {
        throw std::runtime_error("DRAM dump range overflows uint64");
    }
    return opts;
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opts;
    try {
        opts = parse_args(argc, argv);
    } catch (const std::exception& ex) {
        print_usage(argv[0]);
        std::cerr << ex.what() << "\n";
        return 2;
    }

    Summary summary;
    std::vector<RetireEvent> retire_events;
    std::vector<SnapshotCapture> snapshot_captures;
    tbutil::SystolicWindowCollector window_collector(0, 0);
    bool window_trace_enabled = false;
    tbutil::AccumWriteLogCollector accum_write_collector(0, 0);
    bool accum_write_log_enabled = false;
    tbutil::SramWriteLogCollector sram_write_collector(0, 0);
    bool sram_write_log_enabled = false;
    tbutil::SystolicHiddenSnapshotCollector hidden_snapshot_collector(0);
    bool hidden_snapshot_enabled = false;

    try {
        auto sim = load_program(opts);
        const auto snapshot_requests = opts.snapshot_request_path.empty()
            ? std::vector<SnapshotRequest>{}
            : load_snapshot_requests(opts.snapshot_request_path);

        if (opts.inject_next_rresp >= 0 || opts.inject_next_rlast >= 0) {
            sim.dram.inject_next_read(
                (opts.inject_next_rresp >= 0) ? opts.inject_next_rresp : 0,
                opts.inject_next_rlast
            );
        }
        if (opts.inject_next_bresp >= 0) {
            sim.dram.inject_next_bresp(opts.inject_next_bresp);
        }
        for (const auto& inj : opts.inject_rresp_at) {
            sim.dram.inject_read_at(inj.beat_idx, inj.resp, inj.force_last);
        }
        for (const auto& inj : opts.inject_rresp_addr) {
            sim.dram.inject_read_addr(inj.addr, inj.resp, inj.force_last);
        }
        for (const auto& inj : opts.inject_bresp_at) {
            sim.dram.inject_bresp_at(inj.resp_idx, inj.resp);
        }

        sim.dram.set_read_logging(false);
        sim.start_once(opts.latency);
        sim.dram.set_fast_beats(opts.fast_beats);
        if (opts.beat_interval > 0)
            sim.dram.set_beat_interval(opts.beat_interval);
        auto* root = sim.dut->rootp;
        window_trace_enabled = !opts.systolic_window_json_out_path.empty();
        if (window_trace_enabled) {
            window_collector = tbutil::SystolicWindowCollector(
                uint64_t(opts.systolic_window_start_pc),
                uint64_t(opts.systolic_window_end_pc)
            );
        }
        accum_write_log_enabled = !opts.accum_write_json_out_path.empty();
        if (accum_write_log_enabled) {
            accum_write_collector = tbutil::AccumWriteLogCollector(
                uint64_t(opts.accum_write_start_pc),
                uint64_t(opts.accum_write_end_pc)
            );
        }
        sram_write_log_enabled = !opts.sram_write_json_out_path.empty();
        if (sram_write_log_enabled) {
            sram_write_collector = tbutil::SramWriteLogCollector(
                uint64_t(opts.sram_write_start_pc),
                uint64_t(opts.sram_write_end_pc)
            );
        }
        hidden_snapshot_enabled = !opts.systolic_hidden_snapshot_json_out_path.empty();
        if (hidden_snapshot_enabled) {
            hidden_snapshot_collector = tbutil::SystolicHiddenSnapshotCollector(
                uint64_t(opts.systolic_hidden_snapshot_pc)
            );
        }
        size_t next_snapshot_req = 0;
        std::vector<PendingSnapshotCapture> pending_snapshot_reqs;
        const bool want_retire_trace = !opts.trace_json_out_path.empty();
        const bool want_snapshots = !snapshot_requests.empty();

        auto capture_missing_snapshot_requests_until = [&](uint64_t retired_pc) {
            while (next_snapshot_req < snapshot_requests.size() &&
                   snapshot_requests[next_snapshot_req].pc < retired_pc) {
                snapshot_captures.push_back(
                    SnapshotCapture{
                        snapshot_requests[next_snapshot_req],
                        "missing_retire",
                        0,
                        0,
                        0,
                    }
                );
                next_snapshot_req++;
            }
        };

        // Keep only the manifest and one tensor in memory at a time.
        std::ofstream snapshot_data;
        if (!opts.snapshot_data_out_path.empty()) {
            snapshot_data.open(opts.snapshot_data_out_path, std::ios::binary);
            if (!snapshot_data) throw std::runtime_error("Failed to open output file: " + opts.snapshot_data_out_path);
        }
        uint64_t snapshot_size = 0;
        auto append_snapshot = [&](SnapshotCapture& cap, const std::vector<uint8_t>& bytes) {
            cap.status = "captured";
            cap.byte_offset = snapshot_size;
            cap.byte_size = bytes.size();
            snapshot_data.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
            if (!snapshot_data) throw std::runtime_error("Failed to write snapshot data: " + opts.snapshot_data_out_path);
            snapshot_size += bytes.size();
        };
        auto capture_snapshot_request = [&](const SnapshotRequest& req, uint64_t cycle) {
            SnapshotCapture cap;
            cap.req = req;
            cap.cycle = cycle;
            // Dispatch mirrors the golden simulator's _snapshot_traced_tensors
            // EXACTLY (anti-drift): if int32 / elif fp32(==FP16 storage) /
            // else int8*scale. The manifest "fp16" tag (e.g. gen-1 tok_embed)
            // is read by golden via the else/int8 branch, so it must here too;
            // only the "fp32" tag is real 2-byte FP16 storage (gen-2 outputs).
            if (req.source == "virtual") {
                cap.status = "skipped_virtual";
            } else if (req.dtype == "fp32") {
                // gen-2 FP16 storage: flat contiguous read (golden
                // read_fp16_tile), 2 bytes/elem, no scale recovery.
                const auto bytes = tbutil::sfu_read_logical_fp16(
                    sim.dut.get(),
                    req.buf_id,
                    req.offset_units, req.mem_cols,
                    req.logical_rows, req.logical_cols
                );
                append_snapshot(cap, bytes);
            } else if (req.dtype == "int32") {
                std::vector<uint8_t> bytes;
                if (req.buf_id == tbutil::BUF_ACCUM_ID) {
                    // ACCUM uses tile-major physical layout; convert to logical row-major.
                    bytes = tbutil::accum_read_logical_i32(
                        sim.dut.get(),
                        req.offset_units, req.mem_cols,
                        req.logical_rows, req.logical_cols
                    );
                } else {
                    bytes = tbutil::sram_read_bytes(
                        sim.dut.get(),
                        req.buf_id,
                        size_t(req.offset_units) * 16u,
                        size_t(req.logical_rows) * size_t(req.logical_cols) * 4u
                    );
                }
                append_snapshot(cap, bytes);
            } else {
                // golden's else branch: int8 tile * scale. Covers "int8" and
                // the "fp16" tag (gen-1 tok_embed/pos_embed are INT8-stored,
                // dequantized by scale on the golden side via read_int8_tile).
                const auto bytes = tbutil::sfu_read_logical_i8(
                    sim.dut.get(),
                    req.buf_id,
                    req.offset_units, req.mem_cols,
                    req.logical_rows, req.logical_cols
                );
                append_snapshot(cap, bytes);
            }
            snapshot_captures.push_back(cap);
        };

        auto capture_due_pending_snapshot_requests = [&](uint64_t cycle) {
            if (!want_snapshots || pending_snapshot_reqs.empty()) {
                return;
            }
            const bool sys_idle = !root->taccel_top__DOT__sys_busy;
            auto it = pending_snapshot_reqs.begin();
            while (it != pending_snapshot_reqs.end()) {
                // #114: ACCUM captures fire when the systolic drain has
                // settled (sys_busy==0); all others fire at due_cycle.
                const bool ready = it->wait_sys_idle
                                       ? sys_idle
                                       : (it->due_cycle <= cycle);
                if (ready) {
                    capture_snapshot_request(it->req, cycle);
                    it = pending_snapshot_reqs.erase(it);
                } else {
                    ++it;
                }
            }
        };

        auto capture_snapshot_requests_for_pc = [&](uint64_t cycle, uint64_t retired_pc) {
            if (!want_snapshots) {
                return;
            }
            capture_missing_snapshot_requests_until(retired_pc);
            while (next_snapshot_req < snapshot_requests.size() &&
                   snapshot_requests[next_snapshot_req].pc == retired_pc) {
                const auto& req = snapshot_requests[next_snapshot_req];
                // #114: an ACCUM snapshot is meaningful only once the systolic
                // ST_DRAIN_WR has written ACCUM. If systolic is still busy at
                // the anchor retire (the producing matmul has not drained),
                // defer until it goes idle; if already idle the drained value
                // is present, so capture immediately (proven correct by
                // test_accum_snapshot_readback: snap@sync == golden). Strictly
                // buf==BUF_ACCUM-scoped — fp16/int8 capture timing is unchanged.
                if (req.buf_id == tbutil::BUF_ACCUM_ID &&
                    root->taccel_top__DOT__sys_busy) {
                    PendingSnapshotCapture p{req, 0};
                    p.wait_sys_idle = true;
                    pending_snapshot_reqs.push_back(p);
                } else if (req.capture_phase == "retire_plus_1") {
                    pending_snapshot_reqs.push_back(PendingSnapshotCapture{req, cycle + 1});
                } else {
                    capture_snapshot_request(req, cycle);
                }
                next_snapshot_req++;
            }
        };

        uint64_t vector_cycles = 0, vector_dispatches = 0;
        uint64_t vector_dma_overlap = 0;
        uint64_t stream_cycles = 0, stream_dispatches = 0, stream_beats = 0;
        bool vector_was_busy = false, stream_was_busy = false;
        auto process_current_cycle = [&]() {
            const bool streaming = root->taccel_top__DOT__stream_busy;
            stream_cycles += streaming;
            stream_dispatches += streaming && !stream_was_busy;
            stream_beats += root->taccel_top__DOT__obs_stream_beat_q;
            stream_was_busy = streaming;
            const bool vector_busy = root->taccel_top__DOT__gemv_busy;
            vector_cycles += vector_busy;
            vector_dma_overlap += vector_busy && root->taccel_top__DOT__dma_busy;
            vector_dispatches += vector_busy && !vector_was_busy;
            vector_was_busy = vector_busy;
            const bool retire_valid = root->taccel_top__DOT__obs_retire_pulse_w;
            const uint64_t retire_cycle = root->taccel_top__DOT__obs_cycle_count_q;
            const uint64_t retire_pc = root->taccel_top__DOT__obs_retire_pc_w;
            const int retire_opcode = int(root->taccel_top__DOT__obs_retire_opcode_w);
            capture_due_pending_snapshot_requests(retire_cycle);
            if (retire_valid) {
                if (want_retire_trace) {
                    RetireEvent ev{retire_cycle, retire_pc, retire_opcode};
                    ev.dma_beats   = root->taccel_top__DOT__obs_dma_beat_count_q;
                    ev.dma_cobusy  = root->taccel_top__DOT__obs_dma_sys_cobusy_cycles_q;
                    ev.fetch_stall = root->taccel_top__DOT__obs_fetch_ar_stall_cycles_q;
                    retire_events.push_back(ev);
                }
                capture_snapshot_requests_for_pc(retire_cycle, retire_pc);
            }
            if (window_trace_enabled) {
                window_collector.observe(root, retire_valid, retire_pc, retire_opcode);
            }
            if (accum_write_log_enabled) {
                accum_write_collector.observe(root, retire_valid, retire_pc, retire_opcode);
            }
            if (sram_write_log_enabled) {
                sram_write_collector.observe(root, retire_valid, retire_pc, retire_opcode);
            }
            if (hidden_snapshot_enabled) {
                hidden_snapshot_collector.observe(root, retire_valid, retire_pc, retire_opcode);
            }
        };

        BankAccesses abuf, wbuf, accum;
        uint64_t array_steps = 0;
        auto process_negedge_sram_writes = [&]() {
            array_steps += root->taccel_top__DOT__u_systolic__DOT__step_en;
            abuf.observe(root->taccel_top__DOT__u_sram__DOT__abuf_a_en,
                         root->taccel_top__DOT__u_sram__DOT__abuf_a_we,
                         root->taccel_top__DOT__u_sram__DOT__abuf_b_en);
            wbuf.observe(root->taccel_top__DOT__u_sram__DOT__wbuf_a_en,
                         root->taccel_top__DOT__u_sram__DOT__wbuf_a_we,
                         root->taccel_top__DOT__u_sram__DOT__wbuf_b_en);
            accum.observe(root->taccel_top__DOT__u_sram__DOT__accum_a_en,
                          root->taccel_top__DOT__u_sram__DOT__accum_a_we,
                          root->taccel_top__DOT__u_sram__DOT__accum_b_en);
            if (!sram_write_log_enabled) {
                return;
            }
            sram_write_collector.observe(
                root,
                root->taccel_top__DOT__obs_retire_pulse_w,
                root->taccel_top__DOT__obs_retire_pc_w,
                int(root->taccel_top__DOT__obs_retire_opcode_w));
        };

        bool terminated = sim.dut->done || sim.dut->fault;
        process_current_cycle();

        for (int i = 0; !terminated && i < opts.max_cycles; ++i) {
            tick_with_negedge_observer(sim.dut.get(), sim.dram, process_negedge_sram_writes, opts.latency);
            process_current_cycle();
            terminated = sim.dut->done || sim.dut->fault;
        }

        // The top-level observability counters/context latch submodule pulses
        // one cycle after the retiring/faulting event. Advance one extra cycle
        // after HALT/FAULT so the summary reflects the terminal instruction.
        if (terminated) {
            tick_with_negedge_observer(sim.dut.get(), sim.dram, process_negedge_sram_writes, opts.latency);
            process_current_cycle();
        }

        summary = build_summary(sim.dut.get(), opts.num_classes);
        summary.array_steps = array_steps;
        summary.abuf = abuf;
        summary.wbuf = wbuf;
        summary.accum = accum;
        summary.stream_gemv_cycles = stream_cycles;
        summary.stream_gemv_dispatches = stream_dispatches;
        summary.stream_gemv_beats = stream_beats;
        summary.vector_busy_cycles = vector_cycles;
        summary.vector_dma_overlap_cycles = vector_dma_overlap;
        summary.vector_dispatches = vector_dispatches;
        while (next_snapshot_req < snapshot_requests.size()) {
            snapshot_captures.push_back(
                SnapshotCapture{
                    snapshot_requests[next_snapshot_req],
                    "missing_retire",
                    0,
                    0,
                    0,
                }
            );
            next_snapshot_req++;
        }
        for (const auto& pending : pending_snapshot_reqs) {
            snapshot_captures.push_back(
                SnapshotCapture{
                    pending.req,
                    "missing_capture_phase",
                    0,
                    0,
                    0,
                }
            );
        }
        if (!terminated) {
            summary.status = "timeout";
            summary.timeout = true;
            summary.violations.push_back("cycle_budget_exhausted");
        }
        if (snapshot_data.is_open()) {
            snapshot_data.close();
            if (!snapshot_data) throw std::runtime_error("Failed to write snapshot data: " + opts.snapshot_data_out_path);
        }
        if (!opts.dram_dump_out_path.empty()) {
            write_dram_range(opts.dram_dump_out_path, sim.dram,
                             opts.dram_dump_offset, opts.dram_dump_size);
        }
    } catch (const std::exception& ex) {
        summary.status = "parse_error";
        summary.parse_error = ex.what();
        write_text_file(opts.json_out_path, summary_to_json(summary));
        if (!opts.trace_json_out_path.empty()) {
            write_trace(opts.trace_json_out_path, retire_events, summary);
        }
        if (!opts.systolic_window_json_out_path.empty()) {
            tbutil::SystolicWindowTrace trace;
            trace.window_start_pc = uint64_t(opts.systolic_window_start_pc >= 0 ? opts.systolic_window_start_pc : 0);
            trace.window_end_pc = uint64_t(opts.systolic_window_end_pc >= 0 ? opts.systolic_window_end_pc : 0);
            trace.reason = "parse_error";
            write_text_file(opts.systolic_window_json_out_path, tbutil::systolic_window_trace_to_json(trace));
        }
        if (!opts.accum_write_json_out_path.empty()) {
            tbutil::AccumWriteLog log;
            log.window_start_pc = uint64_t(opts.accum_write_start_pc >= 0 ? opts.accum_write_start_pc : 0);
            log.window_end_pc = uint64_t(opts.accum_write_end_pc >= 0 ? opts.accum_write_end_pc : 0);
            log.reason = "parse_error";
            write_text_file(opts.accum_write_json_out_path, tbutil::accum_write_log_to_json(log));
        }
        if (!opts.sram_write_json_out_path.empty()) {
            tbutil::SramWriteLog log;
            log.window_start_pc = uint64_t(opts.sram_write_start_pc >= 0 ? opts.sram_write_start_pc : 0);
            log.window_end_pc = uint64_t(opts.sram_write_end_pc >= 0 ? opts.sram_write_end_pc : 0);
            log.reason = "parse_error";
            write_text_file(opts.sram_write_json_out_path, tbutil::sram_write_log_to_json(log));
        }
        if (!opts.systolic_hidden_snapshot_json_out_path.empty()) {
            tbutil::SystolicHiddenSnapshot snapshot;
            snapshot.requested_pc = uint64_t(opts.systolic_hidden_snapshot_pc >= 0 ? opts.systolic_hidden_snapshot_pc : 0);
            snapshot.reason = "parse_error";
            write_text_file(
                opts.systolic_hidden_snapshot_json_out_path,
                tbutil::hidden_snapshot_to_json(snapshot)
            );
        }
        return 2;
    }

    write_text_file(opts.json_out_path, summary_to_json(summary));
    if (!opts.trace_json_out_path.empty()) {
        write_trace(opts.trace_json_out_path, retire_events, summary);
    }
    if (!opts.snapshot_manifest_out_path.empty()) {
        write_text_file(opts.snapshot_manifest_out_path, snapshot_manifest_to_json(snapshot_captures));
    }
    if (!opts.systolic_window_json_out_path.empty()) {
        write_text_file(
            opts.systolic_window_json_out_path,
            tbutil::systolic_window_trace_to_json(window_collector.finish())
        );
    }
    if (!opts.accum_write_json_out_path.empty()) {
        write_text_file(
            opts.accum_write_json_out_path,
            tbutil::accum_write_log_to_json(accum_write_collector.finish())
        );
    }
    if (!opts.sram_write_json_out_path.empty()) {
        write_text_file(
            opts.sram_write_json_out_path,
            tbutil::sram_write_log_to_json(sram_write_collector.finish())
        );
    }
    if (!opts.systolic_hidden_snapshot_json_out_path.empty()) {
        write_text_file(
            opts.systolic_hidden_snapshot_json_out_path,
            tbutil::hidden_snapshot_to_json(hidden_snapshot_collector.finish())
        );
    }

    if (summary.timeout) {
        return 3;
    }
    if (!summary.violations.empty()) {
        return 4;
    }
    return 0;
}
