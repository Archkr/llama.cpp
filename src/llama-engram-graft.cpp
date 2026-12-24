#include "llama-engram-graft.h"

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"
#include "llama-model.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <unistd.h>
#endif

namespace fs = std::filesystem;

//
// llama_engram_utf8_bridge
//

static inline int utf8_exp_len(uint8_t lead) {
    if (lead <= 0x7F) {
        return 1;
    }
    if (lead >= 0xC2 && lead <= 0xDF) {
        return 2;
    }
    if (lead >= 0xE0 && lead <= 0xEF) {
        return 3;
    }
    if (lead >= 0xF0 && lead <= 0xF4) {
        return 4;
    }
    return 0;
}

static inline bool utf8_valid_cont(const std::vector<uint8_t> & buf, uint8_t b) {
    if (b < 0x80 || b > 0xBF) {
        return false;
    }
    if (buf.size() == 1) {
        const uint8_t lead = buf[0];
        if ((lead == 0xE0 && b < 0xA0) || (lead == 0xED && b > 0x9F)) {
            return false;
        }
        if ((lead == 0xF0 && b < 0x90) || (lead == 0xF4 && b > 0x8F)) {
            return false;
        }
    }
    return true;
}

std::string_view llama_engram_utf8_bridge::step(const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        const uint8_t b = data[i];
        if (pend.empty()) {
            const int n = utf8_exp_len(b);
            if (n == 1) {
                win.push_back(b);
            } else if (n > 1) {
                pend.push_back(b);
            } else {
                win.clear();
            }
        } else {
            if (utf8_valid_cont(pend, b)) {
                pend.push_back(b);
                if ((int) pend.size() == utf8_exp_len(pend[0])) {
                    win.insert(win.end(), pend.begin(), pend.end());
                    pend.clear();
                }
            } else {
                pend.clear();
                win.clear();
                const int n = utf8_exp_len(b);
                if (n == 1) {
                    win.push_back(b);
                } else if (n > 1) {
                    pend.push_back(b);
                }
            }
        }
    }

    if (win.size() > max_bytes) {
        size_t cut = win.size() - max_bytes;
        while (cut < win.size() && (win[cut] & 0xC0) == 0x80) {
            ++cut;
        }
        win.erase(win.begin(), win.begin() + (ptrdiff_t) cut);
    }

    if (!pend.empty() || win.empty()) {
        return {};
    }

    return std::string_view(reinterpret_cast<const char *>(win.data()), win.size());
}

//
// Minimal zero-dependency JSON helpers for safetensors headers & engram-L1.json tables_in_place
//

namespace {

struct st_tensor_info {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_lo = 0;
    uint64_t off_hi = 0;
};

static size_t json_skip_ws(const std::string & s, size_t pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
    return pos;
}

static bool json_parse_string(const std::string & s, size_t & pos, std::string & out) {
    pos = json_skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') {
        return false;
    }
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (pos >= s.size()) {
                return false;
            }
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > s.size()) {
                        return false;
                    }
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (uint32_t) (h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (uint32_t) (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (uint32_t) (h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80) {
                        out.push_back((char) cp);
                    } else if (cp < 0x800) {
                        out.push_back((char) (0xC0 | (cp >> 6)));
                        out.push_back((char) (0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char) (0xE0 | (cp >> 12)));
                        out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char) (0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    out.push_back(e);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static bool json_parse_uint64(const std::string & s, size_t & pos, uint64_t & out) {
    pos = json_skip_ws(s, pos);
    if (pos >= s.size() || !std::isdigit((unsigned char) s[pos])) {
        return false;
    }
    uint64_t v = 0;
    while (pos < s.size() && std::isdigit((unsigned char) s[pos])) {
        v = v * 10 + (uint64_t) (s[pos++] - '0');
    }
    out = v;
    return true;
}

static bool json_parse_u64_array(const std::string & s, size_t & pos, std::vector<uint64_t> & out) {
    pos = json_skip_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') {
        return false;
    }
    ++pos;
    out.clear();
    pos = json_skip_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') {
        ++pos;
        return true;
    }
    while (pos < s.size()) {
        uint64_t v = 0;
        if (!json_parse_uint64(s, pos, v)) {
            return false;
        }
        out.push_back(v);
        pos = json_skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return true;
        }
        return false;
    }
    return false;
}

static bool json_skip_value(const std::string & s, size_t & pos) {
    pos = json_skip_ws(s, pos);
    if (pos >= s.size()) {
        return false;
    }
    char c = s[pos];
    if (c == '"') {
        std::string dummy;
        return json_parse_string(s, pos, dummy);
    }
    if (c == '{' || c == '[') {
        const char close = (c == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        while (pos < s.size()) {
            char ch = s[pos++];
            if (in_str) {
                if (ch == '\\' && pos < s.size()) {
                    ++pos;
                } else if (ch == '"') {
                    in_str = false;
                }
            } else {
                if (ch == '"') {
                    in_str = true;
                } else if (ch == c) {
                    ++depth;
                } else if (ch == close) {
                    --depth;
                    if (depth == 0) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && !std::isspace((unsigned char) s[pos])) {
        ++pos;
    }
    return true;
}

static bool parse_safetensors_tensor_entry(const std::string & hdr, const std::string & tensor_name, st_tensor_info & info) {
    // Locate top-level key matching tensor_name inside the safetensors JSON object
    size_t pos = json_skip_ws(hdr, 0);
    if (pos >= hdr.size() || hdr[pos] != '{') {
        return false;
    }
    ++pos;
    while (pos < hdr.size()) {
        pos = json_skip_ws(hdr, pos);
        if (pos >= hdr.size() || hdr[pos] == '}') {
            return false;
        }
        std::string key;
        if (!json_parse_string(hdr, pos, key)) {
            return false;
        }
        pos = json_skip_ws(hdr, pos);
        if (pos >= hdr.size() || hdr[pos] != ':') {
            return false;
        }
        ++pos;
        if (key != tensor_name) {
            if (!json_skip_value(hdr, pos)) {
                return false;
            }
            pos = json_skip_ws(hdr, pos);
            if (pos < hdr.size() && hdr[pos] == ',') {
                ++pos;
            }
            continue;
        }

        // Parse tensor object {"dtype": "...", "shape": [...], "data_offsets": [lo, hi]}
        pos = json_skip_ws(hdr, pos);
        if (pos >= hdr.size() || hdr[pos] != '{') {
            return false;
        }
        ++pos;
        bool has_dtype = false, has_shape = false, has_offs = false;
        while (pos < hdr.size()) {
            pos = json_skip_ws(hdr, pos);
            if (pos >= hdr.size()) {
                return false;
            }
            if (hdr[pos] == '}') {
                ++pos;
                break;
            }
            std::string fkey;
            if (!json_parse_string(hdr, pos, fkey)) {
                return false;
            }
            pos = json_skip_ws(hdr, pos);
            if (pos >= hdr.size() || hdr[pos] != ':') {
                return false;
            }
            ++pos;
            if (fkey == "dtype") {
                if (!json_parse_string(hdr, pos, info.dtype)) {
                    return false;
                }
                has_dtype = true;
            } else if (fkey == "shape") {
                std::vector<uint64_t> sh;
                if (!json_parse_u64_array(hdr, pos, sh)) {
                    return false;
                }
                info.shape.assign(sh.begin(), sh.end());
                has_shape = true;
            } else if (fkey == "data_offsets") {
                std::vector<uint64_t> offs;
                if (!json_parse_u64_array(hdr, pos, offs) || offs.size() != 2) {
                    return false;
                }
                info.off_lo = offs[0];
                info.off_hi = offs[1];
                has_offs = true;
            } else {
                if (!json_skip_value(hdr, pos)) {
                    return false;
                }
            }
            pos = json_skip_ws(hdr, pos);
            if (pos < hdr.size() && hdr[pos] == ',') {
                ++pos;
            }
        }
        return has_dtype && has_shape && has_offs;
    }
    return false;
}

static bool extract_tables_in_place_l1_path(const fs::path & json_path, std::string & out_path) {
    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs) {
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const size_t tip_pos = content.find("\"tables_in_place\"");
    if (tip_pos == std::string::npos) {
        return false;
    }
    const size_t l1_pos = content.find("\"1\"", tip_pos);
    if (l1_pos == std::string::npos) {
        return false;
    }
    const size_t path_key = content.find("\"path\"", l1_pos);
    if (path_key == std::string::npos) {
        return false;
    }
    size_t colon = content.find(':', path_key + 6);
    if (colon == std::string::npos) {
        return false;
    }
    size_t pos = colon + 1;
    return json_parse_string(content, pos, out_path) && !out_path.empty();
}

static std::string resolve_table_file_path(const std::string & path_or_dir) {
    fs::path p = fs::u8path(path_or_dir);
    if (fs::is_regular_file(p)) {
        return p.u8string();
    }
    if (!fs::is_directory(p)) {
        throw std::runtime_error(format("engram table path does not exist: %s", path_or_dir.c_str()));
    }

    // 1. Check engram-L1.json / engram.json tables_in_place["1"].path
    for (const char * cfg_name : { "engram-L1.json", "engram.json" }) {
        fs::path cfg_p = p / cfg_name;
        if (fs::is_regular_file(cfg_p)) {
            std::string tip_path;
            if (extract_tables_in_place_l1_path(cfg_p, tip_path)) {
                fs::path cand = fs::u8path(tip_path);
                if (fs::is_regular_file(cand)) {
                    return cand.u8string();
                }
            }
        }
    }

    // 2. Check canonical relative paths
    const char * rels[] = {
        "engram-tables/engram-L1.safetensors",
        "engram-layers.1/engram-L1.safetensors",
        "engram-L1.safetensors",
        "engram-table.safetensors",
        "model-00047-of-00048.safetensors",
    };
    for (const char * rel : rels) {
        fs::path cand = p / rel;
        if (fs::is_regular_file(cand)) {
            return cand.u8string();
        }
    }

    throw std::runtime_error(format("no Layer-1 Engram safetensors file found under %s", path_or_dir.c_str()));
}

} // namespace

//
// llama_engram_pool
//

void llama_engram_pool::start(uint32_t n_threads) {
    stop();
    if (n_threads <= 1) {
        return;
    }
    const uint32_t n_workers = n_threads - 1u;
    workers.reserve(n_workers);
    for (uint32_t w = 0; w < n_workers; ++w) {
        workers.emplace_back([this]() {
            uint64_t my_gen = 0;
            while (true) {
                size_t n_local = 0;
                const std::function<void(size_t)> * fn_local = nullptr;
                {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv_work.wait(lock, [&]() { return stopping || job_gen != my_gen; });
                    if (stopping) {
                        return;
                    }
                    my_gen   = job_gen;
                    n_local  = job_n;
                    fn_local = job_fn;
                }

                while (true) {
                    const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_local) {
                        break;
                    }
                    (*fn_local)(i);
                }

                {
                    std::lock_guard<std::mutex> lock(mtx);
                    ++done_workers;
                    if (done_workers == active_workers) {
                        cv_done.notify_one();
                    }
                }
            }
        });
    }
}

void llama_engram_pool::stop() {
    std::lock_guard<std::mutex> call_lock(call_mtx);
    if (workers.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        stopping = true;
    }
    cv_work.notify_all();
    for (auto & t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers.clear();
    {
        std::lock_guard<std::mutex> lock(mtx);
        stopping = false;
        job_gen  = 0;
        job_n    = 0;
        job_fn   = nullptr;
    }
}

void llama_engram_pool::parallel_for(size_t n_items, const std::function<void(size_t)> & fn) {
    if (n_items == 0) {
        return;
    }
    if (n_items == 1 || workers.empty()) {
        for (size_t i = 0; i < n_items; ++i) {
            fn(i);
        }
        return;
    }

    std::lock_guard<std::mutex> call_lock(call_mtx);
    {
        std::lock_guard<std::mutex> lock(mtx);
        job_n          = n_items;
        job_fn         = &fn;
        next_idx.store(0, std::memory_order_relaxed);
        active_workers = (uint32_t) workers.size();
        done_workers   = 0;
        ++job_gen;
    }
    cv_work.notify_all();

    // Calling thread participates alongside workers
    while (true) {
        const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
        if (i >= n_items) {
            break;
        }
        fn(i);
    }

    {
        std::unique_lock<std::mutex> lock(mtx);
        cv_done.wait(lock, [&]() { return done_workers == active_workers; });
        job_fn = nullptr;
    }
}

//
// llama_engram_table_reader
//

void llama_engram_table_reader::init_luts(float e4_lut[256], float e8_lut[256]) {
    for (int i = 0; i < 256; ++i) {
        const int s = (i >> 7) & 1;
        const int e = (i >> 3) & 0xF;
        const int m = i & 7;
        float d = 0.0f;
        if (e == 15 && m == 7) {
            d = 0.0f; // NaN sentinel -> 0.0
        } else if (e == 0) {
            d = (float) m * std::ldexp(1.0f, -9);
        } else {
            d = (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, e - 7);
        }
        e4_lut[i] = s ? -d : d;
        e8_lut[i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
    }
}

llama_engram_table_reader::llama_engram_table_reader() {
    init_luts(e4_lut, e8_lut);
}

llama_engram_table_reader::~llama_engram_table_reader() {
    close();
}

bool llama_engram_table_reader::is_open() const {
#ifdef _WIN32
    return file_handle != nullptr && file_handle != INVALID_HANDLE_VALUE;
#else
    return file_fd >= 0;
#endif
}

void llama_engram_table_reader::close() {
    pool.stop();
#ifdef _WIN32
    if (file_handle != nullptr && file_handle != INVALID_HANDLE_VALUE) {
        CloseHandle((HANDLE) file_handle);
        file_handle = nullptr;
    }
#else
    if (file_fd >= 0) {
        ::close(file_fd);
        file_fd = -1;
    }
#endif
    preloaded_scales.clear();
    preloaded_scales.shrink_to_fit();
    total_rows = 0;
    w_off = 0;
    s_off = 0;
    resolved_path.clear();
}

bool llama_engram_table_reader::read_at(uint64_t offset, void * dst, size_t nbytes) const {
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t remaining = nbytes;
    uint64_t cur_off = offset;

#ifdef _WIN32
    std::lock_guard<std::mutex> lock(io_mtx);
    while (remaining > 0) {
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) (cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD) (cur_off >> 32);
        const DWORD chunk = (DWORD) std::min<size_t>(remaining, 0x40000000ULL);
        DWORD got = 0;
        if (!ReadFile((HANDLE) file_handle, out, chunk, &got, &ov) || got == 0) {
            return false;
        }
        out       += got;
        cur_off   += got;
        remaining -= got;
    }
    return true;
#else
    while (remaining > 0) {
        ssize_t got = ::pread(file_fd, out, remaining, (off_t) cur_off);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (got == 0) {
            return false;
        }
        out       += (size_t) got;
        cur_off   += (uint64_t) got;
        remaining -= (size_t) got;
    }
    return true;
#endif
}

void llama_engram_table_reader::open(const std::string & path_or_dir, uint64_t expected_min_rows, uint32_t cache_mb) {
    close();

    resolved_path = resolve_table_file_path(path_or_dir);

#ifdef _WIN32
    const std::wstring wpath = fs::u8path(resolved_path).wstring();
    HANDLE h = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(format("failed to open Layer-1 Engram shard '%s' (Win32 error %lu)",
                resolved_path.c_str(), (unsigned long) GetLastError()));
    }
    file_handle = (void *) h;
    LARGE_INTEGER fsz = {};
    if (!GetFileSizeEx(h, &fsz)) {
        close();
        throw std::runtime_error(format("failed to query size of '%s'", resolved_path.c_str()));
    }
    const uint64_t file_size = (uint64_t) fsz.QuadPart;
#else
    file_fd = ::open(resolved_path.c_str(), O_RDONLY);
    if (file_fd < 0) {
        throw std::runtime_error(format("failed to open Layer-1 Engram shard '%s'", resolved_path.c_str()));
    }
    const uint64_t file_size = (uint64_t) fs::file_size(fs::u8path(resolved_path));
#endif

    if (file_size < 16) {
        close();
        throw std::runtime_error(format("Engram shard '%s' is too small (%" PRIu64 " bytes)", resolved_path.c_str(), file_size));
    }

    uint64_t hdr_len = 0;
    if (!read_at(0, &hdr_len, sizeof(hdr_len)) || hdr_len == 0 || hdr_len > 256ULL * 1024 * 1024 || 8ULL + hdr_len > file_size) {
        close();
        throw std::runtime_error(format("invalid safetensors header length %" PRIu64 " in '%s'", hdr_len, resolved_path.c_str()));
    }

    std::string hdr((size_t) hdr_len, '\0');
    if (!read_at(8, hdr.data(), (size_t) hdr_len)) {
        close();
        throw std::runtime_error(format("failed to read safetensors header from '%s'", resolved_path.c_str()));
    }

    st_tensor_info w_info, s_info;
    if (!parse_safetensors_tensor_entry(hdr, "layers.1.engram.embed.weight", w_info) ||
        !parse_safetensors_tensor_entry(hdr, "layers.1.engram.embed.scale",  s_info)) {
        close();
        throw std::runtime_error(format("shard '%s' missing 'layers.1.engram.embed.weight' or '.scale'", resolved_path.c_str()));
    }

    if (w_info.dtype != "F8_E4M3") {
        close();
        throw std::runtime_error(format("layers.1.engram.embed.weight must be F8_E4M3 (got '%s')", w_info.dtype.c_str()));
    }
    if (s_info.dtype != "F8_E8M0" && s_info.dtype != "U8") {
        close();
        throw std::runtime_error(format("layers.1.engram.embed.scale must be F8_E8M0 or U8 (got '%s')", s_info.dtype.c_str()));
    }
    if (w_info.shape.size() != 2 || w_info.shape[1] != ROW_DIM ||
        s_info.shape.size() != 2 || s_info.shape[1] != SCALE_COLS ||
        w_info.shape[0] <= 0 || w_info.shape[0] != s_info.shape[0]) {
        close();
        throw std::runtime_error("layers.1.engram.embed weight/scale shapes are invalid or mismatched");
    }

    total_rows = (uint64_t) w_info.shape[0];
    if (expected_min_rows > 0 && total_rows < expected_min_rows) {
        close();
        throw std::runtime_error(format("Engram shard has %" PRIu64 " rows, need at least %" PRIu64 " for Layer-1 primes",
                total_rows, expected_min_rows));
    }

    const uint64_t base = 8ULL + hdr_len;
    if (w_info.off_hi - w_info.off_lo != total_rows * ROW_DIM ||
        s_info.off_hi - s_info.off_lo != total_rows * SCALE_COLS ||
        base + w_info.off_hi > file_size || base + s_info.off_hi > file_size) {
        close();
        throw std::runtime_error(format("Engram tensor byte offsets out of bounds in '%s'", resolved_path.c_str()));
    }

    w_off = base + w_info.off_lo;
    s_off = base + s_info.off_lo;

#if defined(__linux__)
    // Disable Linux 128 KiB sequential readahead on the weights table so each 256-byte random pread()
    // fetches 1 page (4 KiB) instead of 32 pages (32x less NVMe read amplification).
    (void) ::posix_fadvise(file_fd, (off_t) w_off, (off_t) (total_rows * ROW_DIM), POSIX_FADV_RANDOM);
#endif

    // Initialize fixed-size LRU row cache (each cached F32 row = 256 * 4 = 1024 bytes)
    {
        std::lock_guard<std::mutex> lock(cache_mtx);
        row_to_slot.clear();
        lru_nodes.clear();
        lru_data.clear();
        used_slots = 0;
        lru_head   = -1;
        lru_tail   = -1;
        stat_hits.store(0, std::memory_order_relaxed);
        stat_misses.store(0, std::memory_order_relaxed);

        const uint64_t cache_bytes = (uint64_t) cache_mb * 1024ULL * 1024ULL;
        const size_t row_bytes_f32 = (size_t) ROW_DIM * sizeof(float);
        max_cache_rows = (size_t) (cache_bytes / row_bytes_f32);
        if (max_cache_rows > 0) {
            lru_nodes.resize(max_cache_rows);
            lru_data.resize(max_cache_rows * ROW_DIM);
            row_to_slot.reserve(max_cache_rows);
        }
    }

    uint32_t n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) {
        n_threads = 8;
    }
    n_threads = std::clamp<uint32_t>(n_threads, 4u, 16u);
    if (const char * env_thr = std::getenv("LLAMA_ENGRAM_THREADS"); env_thr && env_thr[0] != '\0') {
        const int v = std::atoi(env_thr);
        if (v >= 1) {
            n_threads = std::clamp<uint32_t>((uint32_t) v, 1u, 64u);
        }
    }
    pool.start(n_threads);

    LLAMA_LOG_INFO("%s: opened Layer-1 Engram shard '%s' (%" PRIu64 " rows, LRU cache = %zu rows / %u MiB, io_threads = %u)\n",
            __func__, resolved_path.c_str(), total_rows, max_cache_rows, cache_mb, pool.num_threads());

    if (const char * env_ps = std::getenv("LLAMA_ENGRAM_PRELOAD_SCALES"); env_ps && std::atoi(env_ps) > 0) {
        preload_scales();
    }
}

bool llama_engram_table_reader::preload_scales() {
    if (!is_open() || total_rows == 0) {
        return false;
    }
    if (!preloaded_scales.empty()) {
        return true;
    }

    const uint64_t nbytes = total_rows * (uint64_t) SCALE_COLS;
    const int64_t t0 = ggml_time_us();

    try {
        preloaded_scales.resize((size_t) nbytes);
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: failed to allocate %.2f MiB for Engram scale table: %s\n",
                __func__, (double) nbytes / (1024.0 * 1024.0), e.what());
        preloaded_scales.clear();
        return false;
    }

#if defined(__linux__)
    (void) ::posix_fadvise(file_fd, (off_t) s_off, (off_t) nbytes, POSIX_FADV_SEQUENTIAL);
#endif

    const size_t chunk_sz = 64ULL * 1024ULL * 1024ULL;
    uint64_t done = 0;
    while (done < nbytes) {
        const size_t cur = (size_t) std::min<uint64_t>(chunk_sz, nbytes - done);
        if (!read_at(s_off + done, preloaded_scales.data() + done, cur)) {
            LLAMA_LOG_ERROR("%s: failed reading Engram scale table at offset %" PRIu64 "\n", __func__, done);
            preloaded_scales.clear();
            preloaded_scales.shrink_to_fit();
            return false;
        }
        done += cur;
    }

#if defined(__linux__)
    // Drop the scale pages from OS page cache so they aren't double-buffered in RAM
    (void) ::posix_fadvise(file_fd, (off_t) s_off, (off_t) nbytes, POSIX_FADV_DONTNEED);
#endif

    const double secs = (double) (ggml_time_us() - t0) / 1e6;
    const double mib  = (double) nbytes / (1024.0 * 1024.0);
    LLAMA_LOG_INFO("%s: preloaded Layer-1 Engram UE8M0 scales into RAM (%.2f MiB in %.2f s, %.0f MiB/s)\n",
            __func__, mib, secs, secs > 0.0 ? mib / secs : 0.0);
    return true;
}

void llama_engram_table_reader::lru_move_to_front(int32_t slot) {
    if (slot == lru_head) {
        return;
    }
    auto & node = lru_nodes[slot];
    if (node.prev >= 0) {
        lru_nodes[node.prev].next = node.next;
    }
    if (node.next >= 0) {
        lru_nodes[node.next].prev = node.prev;
    }
    if (slot == lru_tail) {
        lru_tail = node.prev;
    }
    node.prev = -1;
    node.next = lru_head;
    if (lru_head >= 0) {
        lru_nodes[lru_head].prev = slot;
    }
    lru_head = slot;
    if (lru_tail < 0) {
        lru_tail = slot;
    }
}

int32_t llama_engram_table_reader::lru_evict_or_alloc() {
    if (used_slots < max_cache_rows) {
        const int32_t slot = (int32_t) used_slots++;
        auto & node = lru_nodes[slot];
        node.prev = -1;
        node.next = lru_head;
        if (lru_head >= 0) {
            lru_nodes[lru_head].prev = slot;
        }
        lru_head = slot;
        if (lru_tail < 0) {
            lru_tail = slot;
        }
        return slot;
    }

    const int32_t victim = lru_tail;
    row_to_slot.erase(lru_nodes[victim].row_id);
    lru_move_to_front(victim);
    return victim;
}

bool llama_engram_table_reader::read_and_dequant_uncached(uint64_t row_id, float out_256[ROW_DIM]) const {
    uint8_t w_raw[ROW_DIM];
    if (!read_at(w_off + row_id * ROW_DIM, w_raw, ROW_DIM)) {
        return false;
    }

    uint8_t s_raw_stack[SCALE_COLS];
    const uint8_t * s_raw = nullptr;
    if (!preloaded_scales.empty()) {
        s_raw = preloaded_scales.data() + row_id * SCALE_COLS;
    } else {
        if (!read_at(s_off + row_id * SCALE_COLS, s_raw_stack, SCALE_COLS)) {
            return false;
        }
        s_raw = s_raw_stack;
    }

    for (uint32_t b = 0; b < SCALE_COLS; ++b) {
        const float sc = e8_lut[s_raw[b]];
        const uint32_t base = b * BLOCK_SIZE;
        for (uint32_t j = 0; j < BLOCK_SIZE; ++j) {
            out_256[base + j] = e4_lut[w_raw[base + j]] * sc;
        }
    }
    return true;
}

bool llama_engram_table_reader::read_row(uint64_t row_id, float out_256[ROW_DIM]) {
    if (!is_open() || row_id >= total_rows) {
        return false;
    }

    if (max_cache_rows > 0) {
        std::lock_guard<std::mutex> lock(cache_mtx);
        const auto it = row_to_slot.find(row_id);
        if (it != row_to_slot.end()) {
            const int32_t slot = it->second;
            lru_move_to_front(slot);
            std::memcpy(out_256, lru_data.data() + (size_t) slot * ROW_DIM, ROW_DIM * sizeof(float));
            stat_hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }

    if (!read_and_dequant_uncached(row_id, out_256)) {
        return false;
    }

    stat_misses.fetch_add(1, std::memory_order_relaxed);

    if (max_cache_rows > 0) {
        std::lock_guard<std::mutex> lock(cache_mtx);
        // Re-check in case another caller populated the same row concurrently
        const auto it = row_to_slot.find(row_id);
        if (it != row_to_slot.end()) {
            lru_move_to_front(it->second);
            return true;
        }
        const int32_t slot = lru_evict_or_alloc();
        lru_nodes[slot].row_id = row_id;
        std::memcpy(lru_data.data() + (size_t) slot * ROW_DIM, out_256, ROW_DIM * sizeof(float));
        row_to_slot.emplace(row_id, slot);
    }

    return true;
}

bool llama_engram_table_reader::gather_6144(const int32_t hids[NUM_HEADS], float * out_6144) {
    uint8_t valid_flag = 1;
    float   v_out      = 0.0f;
    gather_batch(hids, &valid_flag, 1, out_6144, &v_out);
    return v_out > 0.0f;
}

void llama_engram_table_reader::gather_batch(
        const int32_t * all_hids,
        const uint8_t * valid_flags,
        uint32_t        n_tokens,
        float *         e_buf,
        float *         v_buf) {
    if (!is_open() || n_tokens == 0) {
        return;
    }

    struct pending_copy {
        uint32_t tok_idx;
        uint32_t head_idx;
        uint32_t miss_idx;
    };

    std::vector<uint8_t>      tok_ok(n_tokens, 0);
    std::vector<uint64_t>     miss_rows;
    std::vector<pending_copy> pending;
    std::unordered_map<uint64_t, uint32_t> miss_to_idx;

    const size_t est_lookups = (size_t) n_tokens * NUM_HEADS;
    miss_rows.reserve(std::min<size_t>(est_lookups, 16384));
    pending.reserve(est_lookups);
    miss_to_idx.reserve(std::min<size_t>(est_lookups, 16384));

    uint64_t batch_hits = 0;

    // 1. Validate head IDs, copy LRU cache hits under a single lock, and deduplicate misses across the whole ubatch
    {
        std::unique_lock<std::mutex> lock(cache_mtx, std::defer_lock);
        if (max_cache_rows > 0) {
            lock.lock();
        }

        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (!valid_flags[i]) {
                continue;
            }
            const int32_t * hids = all_hids + (size_t) i * NUM_HEADS;
            bool heads_valid = true;
            for (uint32_t h = 0; h < NUM_HEADS; ++h) {
                if (hids[h] < 0 || (uint64_t) hids[h] >= total_rows) {
                    heads_valid = false;
                    break;
                }
            }
            if (!heads_valid) {
                continue;
            }
            tok_ok[i] = 1;

            float * tok_out = e_buf + (size_t) i * GATHER_DIM;
            for (uint32_t h = 0; h < NUM_HEADS; ++h) {
                const uint64_t row_id = (uint64_t) hids[h];
                if (max_cache_rows > 0) {
                    const auto it = row_to_slot.find(row_id);
                    if (it != row_to_slot.end()) {
                        const int32_t slot = it->second;
                        lru_move_to_front(slot);
                        std::memcpy(tok_out + (size_t) h * ROW_DIM,
                                    lru_data.data() + (size_t) slot * ROW_DIM,
                                    ROW_DIM * sizeof(float));
                        ++batch_hits;
                        continue;
                    }
                }

                auto [mit, inserted] = miss_to_idx.emplace(row_id, (uint32_t) miss_rows.size());
                if (inserted) {
                    miss_rows.push_back(row_id);
                } else {
                    // Deduplicated in-batch hit: avoid duplicate disk read
                    ++batch_hits;
                }
                pending.push_back({ i, h, mit->second });
            }
        }
    }

    const size_t n_miss = miss_rows.size();
    if (n_miss > 0) {
        // 2. Sort unique misses by ascending file offset for better NVMe locality / OS page-cache coalescing
        std::vector<uint32_t> order(n_miss);
        for (size_t k = 0; k < n_miss; ++k) {
            order[k] = (uint32_t) k;
        }
        if (n_miss > 1) {
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return miss_rows[a] < miss_rows[b];
            });
        }

        std::vector<float>   miss_buf(n_miss * ROW_DIM);
        std::vector<uint8_t> miss_ok(n_miss, 0);

        // 3. Parallel positioned reads + FP8 E4M3 x UE8M0 dequantization (QD = io_threads on POSIX pread)
        pool.parallel_for(n_miss, [&](size_t k) {
            const uint32_t idx    = order[k];
            const uint64_t row_id = miss_rows[idx];
            if (read_and_dequant_uncached(row_id, miss_buf.data() + (size_t) idx * ROW_DIM)) {
                miss_ok[idx] = 1;
            }
        });

        // 4. Scatter gathered rows into destination buffer
        for (const auto & p : pending) {
            if (!miss_ok[p.miss_idx]) {
                tok_ok[p.tok_idx] = 0;
                continue;
            }
            std::memcpy(
                e_buf + ((size_t) p.tok_idx * GATHER_DIM + (size_t) p.head_idx * ROW_DIM),
                miss_buf.data() + (size_t) p.miss_idx * ROW_DIM,
                ROW_DIM * sizeof(float));
        }

        // 5. Batch-insert unique fetched rows into the LRU cache under a single lock
        if (max_cache_rows > 0) {
            std::lock_guard<std::mutex> lock(cache_mtx);
            const size_t start_k = (n_miss > max_cache_rows) ? (n_miss - max_cache_rows) : 0;
            for (size_t k = start_k; k < n_miss; ++k) {
                if (!miss_ok[k]) {
                    continue;
                }
                const uint64_t row_id = miss_rows[k];
                const auto it = row_to_slot.find(row_id);
                if (it != row_to_slot.end()) {
                    lru_move_to_front(it->second);
                    continue;
                }
                const int32_t slot = lru_evict_or_alloc();
                lru_nodes[slot].row_id = row_id;
                std::memcpy(lru_data.data() + (size_t) slot * ROW_DIM,
                            miss_buf.data() + k * ROW_DIM,
                            ROW_DIM * sizeof(float));
                row_to_slot.emplace(row_id, slot);
            }
        }
    }

    stat_hits.fetch_add(batch_hits, std::memory_order_relaxed);
    stat_misses.fetch_add((uint64_t) n_miss, std::memory_order_relaxed);

    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (tok_ok[i]) {
            v_buf[i] = 1.0f;
        } else {
            v_buf[i] = 0.0f;
            if (valid_flags[i]) {
                std::memset(e_buf + (size_t) i * GATHER_DIM, 0, GATHER_DIM * sizeof(float));
            }
        }
    }
}

//
// llama_engram_graft
//

void llama_engram_graft::init_recipient_vocab(const llama_vocab & vocab) {
    recipient_bos_id = vocab.token_bos();
    const uint32_t n_tok = vocab.n_tokens();
    recipient_id2b.assign(n_tok, {});

    std::string piece;
    char stack_buf[512];

    for (uint32_t tid = 0; tid < n_tok; ++tid) {
        if ((llama_token) tid == recipient_bos_id) {
            continue;
        }
        const llama_token_attr attr = vocab.token_get_attr((llama_token) tid);
        // Only normal ByteLevel vocab tokens participate (mirrors load_recipient_id_to_bytes in run_engram_pytorch.py)
        if ((attr & LLAMA_TOKEN_ATTR_NORMAL) == 0) {
            continue;
        }
        int32_t n = vocab.token_to_piece((llama_token) tid, stack_buf, (int32_t) sizeof(stack_buf), 0, /*special=*/false);
        if (n > 0) {
            recipient_id2b[tid].assign(stack_buf, (size_t) n);
        } else if (n < 0) {
            piece.resize((size_t) (-n));
            int32_t n2 = vocab.token_to_piece((llama_token) tid, piece.data(), (int32_t) piece.size(), 0, /*special=*/false);
            if (n2 > 0) {
                recipient_id2b[tid].assign(piece.data(), (size_t) n2);
            }
        }
    }
}

static float bf16_to_f32_scalar(uint16_t u) {
    uint32_t bits = ((uint32_t) u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void llama_engram_graft::load(
        const llama_model * model,
        const std::string & path_graft_gguf,
        const std::string & path_table_or_dir,
        float               alpha_override,
        uint32_t            cache_mb,
        bool                keep_host_weights) {
    std::vector<std::string> splits;
    llama_model_loader ml(
        /*metadata=*/nullptr,
        /*set_tensor_data=*/nullptr,
        /*set_tensor_data_ud=*/nullptr,
        path_graft_gguf,
        splits,
        /*file=*/nullptr,
        LLAMA_LOAD_MODE_NONE,
        /*check_tensors=*/true,
        /*no_alloc=*/false,
        /*load_mtp=*/false,
        /*param_overrides_p=*/nullptr,
        /*param_tensor_buft_overrides_p=*/nullptr);

    const gguf_context * gctx = ml.metadata;

    auto require_str = [&](const char * key) -> std::string {
        const int id = gguf_find_key(gctx, key);
        if (id < 0) {
            throw std::runtime_error(format("engram graft GGUF missing key '%s'", key));
        }
        return std::string(gguf_get_val_str(gctx, id));
    };
    auto get_u32 = [&](const char * key, uint32_t def_val, bool req = true) -> uint32_t {
        const int id = gguf_find_key(gctx, key);
        if (id < 0) {
            if (req) {
                throw std::runtime_error(format("engram graft GGUF missing key '%s'", key));
            }
            return def_val;
        }
        return gguf_get_val_u32(gctx, id);
    };
    auto get_f32 = [&](const char * key, float def_val, bool req = true) -> float {
        const int id = gguf_find_key(gctx, key);
        if (id < 0) {
            if (req) {
                throw std::runtime_error(format("engram graft GGUF missing key '%s'", key));
            }
            return def_val;
        }
        return gguf_get_val_f32(gctx, id);
    };

    const std::string adapter_type = require_str("adapter.type");
    if (adapter_type != "engram_graft") {
        throw std::runtime_error(format("expected adapter.type='engram_graft' (got '%s')", adapter_type.c_str()));
    }

    insertion_layer = get_u32("engram_graft.insertion_layer", 1);
    d_engram        = get_u32("engram_graft.d_engram", 6144);
    d_model         = get_u32("engram_graft.d_model", 6656);
    eps             = get_f32("engram_graft.eps", 1e-5f, false);
    calibrated_tau  = get_f32("engram_graft.calibrated_tau", 0.40f, false);
    max_bytes       = get_u32("engram_graft.max_bytes", 256, false);
    ngram_size      = get_u32("engram_graft.ngram_size", 4, false);
    heads_per_ngram = get_u32("engram_graft.heads_per_ngram", 8, false);
    head_dim        = get_u32("engram_graft.head_dim", 256, false);
    pad_id          = get_u32("engram_graft.pad_id", 2);
    comp_vocab_size = get_u32("engram_graft.compressed_vocab_size", 0, false);
    alpha           = alpha_override;

    if (ngram_size != 4 || heads_per_ngram != 8 || head_dim != 256 || d_engram != 24u * head_dim) {
        throw std::runtime_error(format("unsupported Engram graft geometry: ngram=%u heads=%u head_dim=%u d_engram=%u",
                ngram_size, heads_per_ngram, head_dim, d_engram));
    }

    if (model != nullptr) {
        if (model->arch != LLM_ARCH_MUSE_GLIMMER) {
            throw std::runtime_error("Layer-1 Engram graft is currently supported on muse-glimmer models");
        }
        if (d_model != model->hparams.n_embd) {
            throw std::runtime_error(format("Engram graft d_model (%u) != model n_embd (%u)", d_model, model->hparams.n_embd));
        }
        if (insertion_layer >= model->hparams.n_layer()) {
            throw std::runtime_error(format("Engram graft insertion_layer (%u) >= n_layer (%u)", insertion_layer, model->hparams.n_layer()));
        }
    }

    // Read primes, multipliers, token_map
    {
        const int id_p = gguf_find_key(gctx, "engram_graft.primes");
        const int id_m = gguf_find_key(gctx, "engram_graft.multipliers");
        const int id_t = gguf_find_key(gctx, "engram_graft.token_map");
        if (id_p < 0 || id_m < 0 || id_t < 0) {
            throw std::runtime_error("engram graft GGUF missing primes, multipliers, or token_map");
        }
        const size_t np = gguf_get_arr_n(gctx, id_p);
        const size_t nm = gguf_get_arr_n(gctx, id_m);
        const size_t nt = gguf_get_arr_n(gctx, id_t);
        if (np != 24 || nm != 4 || nt == 0) {
            throw std::runtime_error(format("invalid Engram hash arrays: primes=%zu multipliers=%zu token_map=%zu", np, nm, nt));
        }
        const uint64_t * p_data = static_cast<const uint64_t *>(gguf_get_arr_data(gctx, id_p));
        const uint64_t * m_data = static_cast<const uint64_t *>(gguf_get_arr_data(gctx, id_m));
        const int32_t  * t_data = static_cast<const int32_t  *>(gguf_get_arr_data(gctx, id_t));

        primes.assign(p_data, p_data + np);
        multipliers.assign(m_data, m_data + nm);
        token_map.assign(t_data, t_data + nt);

        offsets.resize(np);
        uint64_t run = 0;
        for (size_t i = 0; i < np; ++i) {
            if (primes[i] < 2) {
                throw std::runtime_error("Engram prime bucket size must be >= 2");
            }
            offsets[i] = run;
            run += primes[i];
        }
        total_table_rows = run;
    }

    // Load donor BPE tokenizer directly via llama_vocab::load
    donor_vocab.load(ml, ml.llm_kv);

    if (model != nullptr) {
        init_recipient_vocab(model->vocab);
    }

    // Load the 7 adapter tensors onto Layer-1's backend buffer (or CPU if model == nullptr)
    ggml_backend_buffer_type_t buft = model != nullptr
        ? model->select_buft((int) insertion_layer)
        : ggml_backend_cpu_buffer_type();

    const char * req_names[] = {
        "engram_graft.norm_e.weight",
        "engram_graft.norm_h.weight",
        "engram_graft.norm_k.weight",
        "engram_graft.w_key.weight",
        "engram_graft.w_val.weight",
        "engram_graft.gate_bias",
        "engram_graft.gamma",
    };

    {
        ggml_init_params gparams = {
            /*.mem_size   =*/ 16 * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx.reset(ggml_init(gparams));
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for Engram graft");
        }
    }

    auto make_dup = [&](const char * name) -> ggml_tensor * {
        const auto & w = ml.require_weight(name);
        ggml_tensor * t = ggml_dup_tensor(ctx.get(), w.tensor);
        ggml_set_name(t, name);
        return t;
    };

    norm_e = make_dup(req_names[0]);
    norm_h = make_dup(req_names[1]);
    norm_k = make_dup(req_names[2]);
    w_key  = make_dup(req_names[3]);
    w_val  = make_dup(req_names[4]);

    if (norm_e->ne[0] != (int64_t) d_engram ||
        norm_h->ne[0] != (int64_t) d_model  ||
        norm_k->ne[0] != (int64_t) d_model  ||
        w_key->ne[0]  != (int64_t) d_engram || w_key->ne[1] != (int64_t) d_model ||
        w_val->ne[0]  != (int64_t) d_engram || w_val->ne[1] != (int64_t) d_model) {
        throw std::runtime_error("Engram graft tensor dimensions do not match metadata");
    }

    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    if (!buf) {
        throw std::runtime_error("failed to allocate backend buffer for Engram graft weights");
    }

    auto read_weight_bytes = [&](const char * name, std::vector<uint8_t> & out) {
        const auto & w = ml.require_weight(name);
        const size_t nbytes = ggml_nbytes(w.tensor);
        out.resize(nbytes);
        auto & file = ml.files.at(w.idx);
        file->seek(w.offs, SEEK_SET);
        file->read_raw(out.data(), nbytes);
    };

    auto upload_tensor = [&](const char * name, ggml_tensor * dst, std::vector<float> * host_f32_out) {
        std::vector<uint8_t> raw;
        read_weight_bytes(name, raw);
        ggml_backend_tensor_set(dst, raw.data(), 0, raw.size());

        if (keep_host_weights && host_f32_out != nullptr) {
            const size_t n = (size_t) ggml_nelements(dst);
            host_f32_out->resize(n);
            if (dst->type == GGML_TYPE_F32) {
                std::memcpy(host_f32_out->data(), raw.data(), n * sizeof(float));
            } else if (dst->type == GGML_TYPE_BF16) {
                const uint16_t * p = reinterpret_cast<const uint16_t *>(raw.data());
                for (size_t i = 0; i < n; ++i) {
                    (*host_f32_out)[i] = bf16_to_f32_scalar(p[i]);
                }
            } else if (dst->type == GGML_TYPE_F16) {
                const ggml_fp16_t * p = reinterpret_cast<const ggml_fp16_t *>(raw.data());
                for (size_t i = 0; i < n; ++i) {
                    (*host_f32_out)[i] = ggml_fp16_to_fp32(p[i]);
                }
            } else {
                throw std::runtime_error(format("unsupported host copy dtype for '%s'", name));
            }
        }
    };

    upload_tensor(req_names[0], norm_e, &host_norm_e);
    upload_tensor(req_names[1], norm_h, &host_norm_h);
    upload_tensor(req_names[2], norm_k, &host_norm_k);
    upload_tensor(req_names[3], w_key,  &host_w_key);
    upload_tensor(req_names[4], w_val,  &host_w_val);

    // Scalar gate_bias & gamma
    {
        std::vector<uint8_t> raw;
        read_weight_bytes(req_names[5], raw);
        if (raw.size() != sizeof(float)) {
            throw std::runtime_error("engram_graft.gate_bias must be a single F32 scalar");
        }
        std::memcpy(&gate_bias_val, raw.data(), sizeof(float));

        read_weight_bytes(req_names[6], raw);
        if (raw.size() != sizeof(float)) {
            throw std::runtime_error("engram_graft.gamma must be a single F32 scalar");
        }
        std::memcpy(&gamma_val, raw.data(), sizeof(float));
    }

    if (!path_table_or_dir.empty()) {
        table.open(path_table_or_dir, total_table_rows, cache_mb);
    }

    const char * env_dbg = std::getenv("LLAMA_ENGRAM_DEBUG");
    debug_level = (env_dbg && env_dbg[0] != '\0') ? std::atoi(env_dbg) : 0;

    LLAMA_LOG_INFO("%s: loaded Engram L%u graft '%s' (d_model=%u, d_engram=%u, tau=%.3f, gamma=%.6f, bias=%.6f, alpha=%.3f, buft=%s, debug=%d)\n",
            __func__, insertion_layer, path_graft_gguf.c_str(), d_model, d_engram,
            calibrated_tau, gamma_val, gate_bias_val, alpha, ggml_backend_buft_name(buft), debug_level);
}

bool llama_engram_graft::hash_window(
        std::string_view           text,
        std::vector<llama_token> * donor_ids_out,
        int32_t                    out_hids[24]) const {
    if (text.empty()) {
        return false;
    }

    std::vector<llama_token> ids = donor_vocab.tokenize(std::string(text), /*add_special=*/false, /*parse_special=*/true);
    if (donor_ids_out != nullptr) {
        *donor_ids_out = ids;
    }
    if (ids.empty()) {
        return false;
    }

    const int64_t pos = (int64_t) ids.size() - 1;
    const auto map_id = [&](int64_t idx) -> int32_t {
        const llama_token t = ids[(size_t) idx];
        if (t < 0 || (size_t) t >= token_map.size()) {
            return -1;
        }
        return token_map[(size_t) t];
    };

    uint64_t tok[4];
    bool blocked = false;
    for (int s = 0; s < 4; ++s) {
        const int32_t src = (pos >= s) ? map_id(pos - s) : map_id(0);
        blocked = blocked || (pos < s) || (src == -1);
        tok[s] = blocked ? (uint64_t) pad_id : (uint64_t) src;
    }

    uint64_t rolling = tok[0] * multipliers[0];
    for (int i = 1; i < 4; ++i) {
        rolling ^= tok[i] * multipliers[i];
        const int64_t sr = (int64_t) rolling;
        const int b0 = (i - 1) * 8;
        for (int h = 0; h < 8; ++h) {
            const int64_t p = (int64_t) primes[(size_t) (b0 + h)];
            int64_t rem = sr % p;
            if (rem < 0) {
                rem += p;
            }
            out_hids[b0 + h] = (int32_t) (rem + (int64_t) offsets[(size_t) (b0 + h)]);
        }
    }

    return true;
}

bool llama_engram_graft::step_and_gather(
        llama_engram_utf8_bridge & bridge,
        llama_token                tid,
        float *                    out_6144,
        std::vector<llama_token> * donor_ids_out,
        int32_t *                  hids_out) {
    if (tid == recipient_bos_id || tid < 0 || (size_t) tid >= recipient_id2b.size()) {
        return false;
    }
    const std::string & raw = recipient_id2b[(size_t) tid];
    if (raw.empty()) {
        return false;
    }

    const std::string_view win = bridge.step(reinterpret_cast<const uint8_t *>(raw.data()), raw.size());
    if (win.empty()) {
        return false;
    }

    int32_t hids[24];
    if (!hash_window(win, donor_ids_out, hids)) {
        return false;
    }

    if (hids_out != nullptr) {
        std::memcpy(hids_out, hids, sizeof(hids));
    }

    if (out_6144 != nullptr && table.is_open()) {
        if (!table.gather_6144(hids, out_6144)) {
            return false;
        }
    }

    return true;
}

void llama_engram_graft::gather_batch(
        const std::vector<std::string> & windows,
        float *                          e_buf,
        float *                          v_buf) {
    const uint32_t nt = (uint32_t) windows.size();
    if (nt == 0 || !table.is_open()) {
        return;
    }

    const int64_t t0 = debug_level > 0 ? ggml_time_us() : 0;

    std::vector<int32_t> all_hids((size_t) nt * llama_engram_table_reader::NUM_HEADS, -1);
    std::vector<uint8_t> valid_flags(nt, 0);

    // Parallel donor BPE tokenization + 24-head hashing across all tokens in the ubatch
    table.parallel_for(nt, [&](size_t i) {
        if (windows[i].empty()) {
            return;
        }
        if (hash_window(windows[i], nullptr, all_hids.data() + i * llama_engram_table_reader::NUM_HEADS)) {
            valid_flags[i] = 1;
        }
    });

    table.gather_batch(all_hids.data(), valid_flags.data(), nt, e_buf, v_buf);

    if (debug_level > 0) {
        last_gather_ms.store((float) (ggml_time_us() - t0) / 1000.0f, std::memory_order_relaxed);
    }
}

ggml_tensor * llama_engram_graft::build_graph(
        ggml_context *  ctx0,
        ggml_tensor  *  h_resid,
        ggml_tensor  *  h_gate,
        ggml_tensor  *  e_t,
        ggml_tensor  *  v_mask,
        ggml_tensor  ** out_g_tilde) const {
    if (out_g_tilde) {
        *out_g_tilde = nullptr;
    }
    if (alpha == 0.0f) {
        return h_resid;
    }

    ggml_tensor * h_for_gate = h_gate ? h_gate : h_resid;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) d_model);

    // e_n = rms_norm(e_t, norm_e, eps)
    ggml_tensor * e_n = ggml_mul(ctx0, ggml_rms_norm(ctx0, e_t, eps), norm_e);

    // v_t = linear(e_n, w_val), k_t = linear(e_n, w_key)
    ggml_tensor * v_t = ggml_mul_mat(ctx0, w_val, e_n);
    ggml_tensor * k_t = ggml_mul_mat(ctx0, w_key, e_n);

    // hn = rms_norm(h_for_gate, norm_h, eps), kn = rms_norm(k_t, norm_k, eps)
    ggml_tensor * hn = ggml_mul(ctx0, ggml_rms_norm(ctx0, h_for_gate, eps), norm_h);
    ggml_tensor * kn = ggml_mul(ctx0, ggml_rms_norm(ctx0, k_t,        eps), norm_k);

    // z_t = sum(hn * kn, dim=-1) / sqrt(d_model) + gate_bias
    ggml_tensor * dot = ggml_sum_rows(ctx0, ggml_mul(ctx0, hn, kn));
    ggml_tensor * z_t = ggml_scale_bias(ctx0, dot, inv_sqrt_d, gate_bias_val);

    // g_tilde = v_mask * max(sigmoid(z_t) - calibrated_tau, 0.0)
    ggml_tensor * sig     = ggml_sigmoid(ctx0, z_t);
    ggml_tensor * shifted = ggml_scale_bias(ctx0, sig, 1.0f, -calibrated_tau);
    ggml_tensor * g_pos   = ggml_clamp(ctx0, shifted, 0.0f, INFINITY);
    ggml_tensor * g_tilde = ggml_mul(ctx0, g_pos, v_mask);

    if (out_g_tilde) {
        *out_g_tilde = g_tilde;
    }

    // h_out = h_resid + (alpha * gamma * g_tilde) * v_t
    ggml_tensor * g_scaled = ggml_scale(ctx0, g_tilde, alpha * gamma_val);
    ggml_tensor * delta    = ggml_mul(ctx0, v_t, g_scaled);

    return ggml_add(ctx0, h_resid, delta);
}

void llama_engram_graft::log_debug_stats(
        const llama_vocab  & vocab,
        const llama_ubatch & ubatch,
        const float        * g_vals,
        uint32_t             n_tokens,
        bool                 clean_l0_gate) const {
    if (debug_level <= 0 || !g_vals || n_tokens == 0) {
        return;
    }

    uint32_t b_active = 0;
    double   b_sum_g  = 0.0;
    float    b_max_g  = 0.0f;

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const float g = g_vals[i];
        if (g > 0.0f) {
            ++b_active;
            b_sum_g += (double) g;
            if (g > b_max_g) {
                b_max_g = g;
            }
            if (debug_level >= 2) {
                std::string piece = "<embd>";
                if (ubatch.token) {
                    char buf[256];
                    int32_t n = vocab.token_to_piece(ubatch.token[i], buf, (int32_t) sizeof(buf), 0, /*special=*/true);
                    if (n > 0) {
                        piece.assign(buf, (size_t) std::min<int32_t>(n, 64));
                    } else {
                        piece = format("<id=%d>", (int) ubatch.token[i]);
                    }
                    for (char & c : piece) {
                        if (c == '\n') c = ' ';
                        if (c == '\r') c = ' ';
                    }
                }
                const int pos = ubatch.pos ? (int) ubatch.pos[i] : -1;
                LLAMA_LOG_INFO("engram_debug: FIRE pos=%d tok=\"%s\" g_tilde=%.4f (sig=%.4f)\n",
                        pos, piece.c_str(), g, g + calibrated_tau);
            }
        }
    }

    uint64_t tot_tok = 0;
    uint64_t tot_act = 0;
    bool should_log = false;
    {
        std::lock_guard<std::mutex> lock(debug_mtx);
        dbg_n_tokens  += n_tokens;
        dbg_n_active  += b_active;
        dbg_sum_g     += b_sum_g;
        if (b_max_g > dbg_max_g) {
            dbg_max_g = b_max_g;
        }
        dbg_since_log += n_tokens;
        tot_tok = dbg_n_tokens;
        tot_act = dbg_n_active;

        // Always log prefill ubatches, early decode steps (so short tests always print), and every 64 decode tokens
        if (n_tokens > 1 || tot_tok <= 32 || dbg_since_log >= 64 || (debug_level >= 2 && b_active > 0)) {
            should_log = true;
            dbg_since_log = 0;
        }
    }

    if (should_log) {
        const double b_pct    = 100.0 * (double) b_active / (double) n_tokens;
        const double b_mean_g = b_sum_g / (double) n_tokens;
        const double t_pct    = tot_tok > 0 ? (100.0 * (double) tot_act / (double) tot_tok) : 0.0;
        const uint64_t hits   = table.cache_hits();
        const uint64_t misses = table.cache_misses();
        const uint64_t tot_io = hits + misses;
        const double hit_pct  = tot_io > 0 ? (100.0 * (double) hits / (double) tot_io) : 0.0;

        LLAMA_LOG_INFO("engram_debug: ubatch n_tok=%u active=%u (%.2f%%) mean_g=%.4f max_g=%.4f gather=%.2fms | total n=%" PRIu64 " active=%" PRIu64 " (%.2f%%) | cache hits=%" PRIu64 " misses=%" PRIu64 " (%.1f%%) | clean_l0_gate=%s scales_ram=%s\n",
                n_tokens, b_active, b_pct, b_mean_g, b_max_g, last_gather_ms.load(std::memory_order_relaxed),
                tot_tok, tot_act, t_pct,
                hits, misses, hit_pct,
                clean_l0_gate ? "ON" : "OFF",
                table.has_preloaded_scales() ? "ON" : "OFF");
    }
}

void llama_engram_graft::compute_layer1_cpu(
        const float * h,
        const float * e_t,
        float         valid,
        float *       out_z,
        float *       out_g,
        float *       out_h) const {
    if (alpha == 0.0f || valid == 0.0f) {
        if (out_z) *out_z = 0.0f;
        if (out_g) *out_g = 0.0f;
        if (out_h) std::memcpy(out_h, h, d_model * sizeof(float));
        return;
    }

    auto rms_norm = [&](const float * x, const float * w, uint32_t n, std::vector<float> & y) {
        double ss = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            ss += (double) x[i] * (double) x[i];
        }
        const float inv = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
        y.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            y[i] = x[i] * inv * w[i];
        }
    };

    std::vector<float> e_n;
    rms_norm(e_t, host_norm_e.data(), d_engram, e_n);

    std::vector<float> v_t(d_model, 0.0f);
    std::vector<float> k_t(d_model, 0.0f);
    for (uint32_t r = 0; r < d_model; ++r) {
        const float * wv_row = host_w_val.data() + (size_t) r * d_engram;
        const float * wk_row = host_w_key.data() + (size_t) r * d_engram;
        double sv = 0.0, sk = 0.0;
        for (uint32_t c = 0; c < d_engram; ++c) {
            sv += (double) wv_row[c] * (double) e_n[c];
            sk += (double) wk_row[c] * (double) e_n[c];
        }
        v_t[r] = (float) sv;
        k_t[r] = (float) sk;
    }

    std::vector<float> hn, kn;
    rms_norm(h,          host_norm_h.data(), d_model, hn);
    rms_norm(k_t.data(), host_norm_k.data(), d_model, kn);

    double dot = 0.0;
    for (uint32_t i = 0; i < d_model; ++i) {
        dot += (double) hn[i] * (double) kn[i];
    }
    const float z_t = (float) dot / std::sqrt((float) d_model) + gate_bias_val;
    const float sig = 1.0f / (1.0f + std::exp(-z_t));
    const float g_tilde = valid * std::max(0.0f, sig - calibrated_tau);

    if (out_z) *out_z = z_t;
    if (out_g) *out_g = g_tilde;
    if (out_h) {
        const float scale = alpha * gamma_val * g_tilde;
        for (uint32_t i = 0; i < d_model; ++i) {
            out_h[i] = h[i] + scale * v_t[i];
        }
    }
}

//
// Exported debug/parity C API
//

struct llama_engram_graft_debug_handle {
    llama_engram_graft       graft;
    llama_engram_utf8_bridge bridge;
};

struct llama_engram_graft_debug_handle * llama_engram_graft_debug_open(
        const struct llama_model * recipient_model,
        const char               * path_graft_gguf,
        const char               * path_table_or_dir,
        float                      alpha,
        uint32_t                   cache_mb) {
    try {
        auto h = std::make_unique<llama_engram_graft_debug_handle>();
        h->graft.load(
            /*model=*/nullptr,
            path_graft_gguf ? path_graft_gguf : "",
            path_table_or_dir ? path_table_or_dir : "",
            alpha,
            cache_mb,
            /*keep_host_weights=*/true);
        if (recipient_model != nullptr) {
            h->graft.init_recipient_vocab(recipient_model->vocab);
        }
        h->bridge = llama_engram_utf8_bridge(h->graft.max_bytes);
        return h.release();
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
        return nullptr;
    }
}

void llama_engram_graft_debug_close(struct llama_engram_graft_debug_handle * h) {
    delete h;
}

void llama_engram_graft_debug_reset_bridge(struct llama_engram_graft_debug_handle * h) {
    if (h) {
        h->bridge.reset();
    }
}

int32_t llama_engram_graft_debug_step_token(
        struct llama_engram_graft_debug_handle * h,
        llama_token                              tid,
        char                                   * win_buf,
        int32_t                                  win_buf_cap,
        int32_t                                * win_len_out,
        llama_token                            * donor_ids_buf,
        int32_t                                  donor_ids_cap,
        int32_t                                * donor_ids_len_out,
        int32_t                                  hids_out[24],
        float                                  * gathered_6144_out) {
    if (win_len_out) *win_len_out = 0;
    if (donor_ids_len_out) *donor_ids_len_out = 0;
    if (!h) {
        return 0;
    }
    if (tid == h->graft.recipient_bos_id || tid < 0 || (size_t) tid >= h->graft.recipient_id2b.size()) {
        return 0;
    }
    const std::string & raw = h->graft.recipient_id2b[(size_t) tid];
    if (raw.empty()) {
        return 0;
    }
    const std::string_view win = h->bridge.step(reinterpret_cast<const uint8_t *>(raw.data()), raw.size());
    if (win.empty()) {
        return 0;
    }
    if (win_len_out) {
        *win_len_out = (int32_t) win.size();
    }
    if (win_buf && win_buf_cap > 0) {
        const size_t ncopy = std::min<size_t>(win.size(), (size_t) win_buf_cap);
        std::memcpy(win_buf, win.data(), ncopy);
    }

    std::vector<llama_token> donor_ids;
    if (!h->graft.hash_window(win, &donor_ids, hids_out)) {
        return 0;
    }
    if (donor_ids_len_out) {
        *donor_ids_len_out = (int32_t) donor_ids.size();
    }
    if (donor_ids_buf && donor_ids_cap > 0) {
        const size_t ncopy = std::min<size_t>(donor_ids.size(), (size_t) donor_ids_cap);
        std::memcpy(donor_ids_buf, donor_ids.data(), ncopy * sizeof(llama_token));
    }
    if (gathered_6144_out && h->graft.table.is_open()) {
        if (!h->graft.table.gather_6144(hids_out, gathered_6144_out)) {
            return 0;
        }
    }
    return 1;
}

int32_t llama_engram_graft_debug_hash_text(
        struct llama_engram_graft_debug_handle * h,
        const char                             * text,
        int32_t                                  text_len,
        llama_token                            * donor_ids_buf,
        int32_t                                  donor_ids_cap,
        int32_t                                * donor_ids_len_out,
        int32_t                                  hids_out[24],
        float                                  * gathered_6144_out) {
    if (donor_ids_len_out) *donor_ids_len_out = 0;
    if (!h || !text || text_len <= 0) {
        return 0;
    }
    std::vector<llama_token> donor_ids;
    if (!h->graft.hash_window(std::string_view(text, (size_t) text_len), &donor_ids, hids_out)) {
        return 0;
    }
    if (donor_ids_len_out) {
        *donor_ids_len_out = (int32_t) donor_ids.size();
    }
    if (donor_ids_buf && donor_ids_cap > 0) {
        const size_t ncopy = std::min<size_t>(donor_ids.size(), (size_t) donor_ids_cap);
        std::memcpy(donor_ids_buf, donor_ids.data(), ncopy * sizeof(llama_token));
    }
    if (gathered_6144_out && h->graft.table.is_open()) {
        if (!h->graft.table.gather_6144(hids_out, gathered_6144_out)) {
            return 0;
        }
    }
    return 1;
}

void llama_engram_graft_debug_compute_layer1(
        struct llama_engram_graft_debug_handle * h,
        const float                            * hidden_6656,
        const float                            * engram_6144,
        float                                    valid,
        float                                    alpha_override,
        float                                  * out_z,
        float                                  * out_g,
        float                                  * out_h_cpu_6656,
        float                                  * out_h_ggml_6656) {
    if (!h) {
        return;
    }
    const float prev_alpha = h->graft.alpha;
    h->graft.alpha = alpha_override;
    h->graft.compute_layer1_cpu(hidden_6656, engram_6144, valid, out_z, out_g, out_h_cpu_6656);

    if (out_h_ggml_6656 != nullptr) {
        if (alpha_override == 0.0f) {
            std::memcpy(out_h_ggml_6656, hidden_6656, h->graft.d_model * sizeof(float));
        } else {
            const size_t mem_sz = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
            std::vector<uint8_t> buf(mem_sz);
            ggml_init_params gp = { mem_sz, buf.data(), /*no_alloc=*/true };
            ggml_context * ctx0 = ggml_init(gp);

            ggml_tensor * t_h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, h->graft.d_model,  1);
            ggml_tensor * t_e = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, h->graft.d_engram, 1);
            ggml_tensor * t_v = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1,                 1);
            ggml_set_input(t_h);
            ggml_set_input(t_e);
            ggml_set_input(t_v);

            ggml_tensor * t_out = h->graft.build_graph(ctx0, t_h, t_h, t_e, t_v);
            ggml_set_output(t_out);

            ggml_cgraph * gf = ggml_new_graph(ctx0);
            ggml_build_forward_expand(gf, t_out);

            ggml_backend_t cpu = ggml_backend_cpu_init();
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
            ggml_gallocr_alloc_graph(allocr, gf);

            if (t_h->buffer) ggml_backend_tensor_set(t_h, hidden_6656, 0, h->graft.d_model * sizeof(float));
            if (t_e->buffer) ggml_backend_tensor_set(t_e, engram_6144, 0, h->graft.d_engram * sizeof(float));
            if (t_v->buffer) ggml_backend_tensor_set(t_v, &valid,      0, sizeof(float));

            ggml_backend_graph_compute(cpu, gf);
            ggml_backend_tensor_get(t_out, out_h_ggml_6656, 0, h->graft.d_model * sizeof(float));

            ggml_gallocr_free(allocr);
            ggml_backend_free(cpu);
            ggml_free(ctx0);
        }
    }

    h->graft.alpha = prev_alpha;
}

//
// Public llama.h C API for Layer-1 Sparse Engram Graft
//

int32_t llama_model_load_engram_graft(
        struct llama_model * model,
        const char         * path_graft_gguf,
        const char         * path_table_or_dir,
        float                alpha,
        uint32_t             cache_mb) {
    if (!model || !path_graft_gguf || path_graft_gguf[0] == '\0') {
        LLAMA_LOG_ERROR("%s: invalid model or graft GGUF path\n", __func__);
        return -1;
    }
    const std::string table_str = (path_table_or_dir && path_table_or_dir[0] != '\0')
        ? std::string(path_table_or_dir)
        : std::string();
    if (alpha != 0.0f && table_str.empty()) {
        LLAMA_LOG_ERROR("%s: --engram-table <path-to-model-00047-of-00048.safetensors-or-dir> is required when alpha != 0.0\n", __func__);
        return -1;
    }
    try {
        auto graft = std::make_unique<llama_engram_graft>();
        graft->load(model, path_graft_gguf, table_str, alpha, cache_mb, /*keep_host_weights=*/false);
        model->engram_graft = std::move(graft);
        return 0;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
        return -1;
    }
}

void llama_model_set_engram_graft_alpha(
        struct llama_model * model,
        float                alpha) {
    if (model && model->engram_graft) {
        model->engram_graft->alpha = alpha;
    }
}

int32_t llama_model_engram_preload_scales(struct llama_model * model) {
    if (!model || !model->engram_graft) {
        return -1;
    }
    return model->engram_graft->table.preload_scales() ? 0 : -1;
}

bool llama_model_has_engram_graft(const struct llama_model * model) {
    return model && model->has_engram_graft();
}
