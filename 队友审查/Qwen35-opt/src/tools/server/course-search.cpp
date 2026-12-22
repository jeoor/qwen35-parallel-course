#include "course-search.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <unordered_map>

#if defined(LLAMA_COURSE_MPI)
#  include <mpi.h>
#  include <omp.h>
#endif

namespace course_search {
namespace {

constexpr int max_suffix = 16;
constexpr int min_suffix = 4;
constexpr int max_draft = 15;
constexpr int branches = max_draft + 1;
constexpr int branch_radix = branches + 1;
constexpr int query_words = 4 + max_suffix + max_draft;
constexpr int result_words = 3 + 2 * branches;
constexpr int tag_command = 201;
constexpr int tag_prompt = 202;
constexpr int tag_result = 203;
constexpr int op_prompt = 1;
constexpr int op_query = 2;
constexpr int op_stop = 3;
using clock_type = std::chrono::steady_clock;
using query = std::array<int, query_words>;
using reply = std::array<int, result_words>;
using matches = std::array<match, branches>;

enum class mode { off, serial, index, omp, mpi, hybrid, all_serial, overlap };

struct search_state {
    mode kind = mode::off;
    int workers = 0;
    int threads = 1;
    int epoch = 0;
    int round = 0;
    bool pending = false;
    bool delayed = false;
    int words = 0;
    int calls = 0;
    int hits = 0;
    int64_t bytes = 0;
    int64_t waited_us = 0;
    int64_t work_us = 0;
    std::vector<llama_token> prompt;
    std::unordered_map<llama_token, std::vector<int>> index;
    query message;
#if defined(LLAMA_COURSE_MPI)
    std::vector<reply> received;
    std::vector<MPI_Request> requests;
#endif
};

search_state state;

// Necessary condition only. Collisions cause extra searches, never lost matches.
static std::array<uint64_t, 1024> suffix_bits;
static int filtered = 0;
static bool filtering = false;
template<class T> static unsigned suffix_key(const T * end) {
    unsigned h = 2166136261u;
    for (int j = -min_suffix; j < 0; ++j) h = (h ^ unsigned(end[j])) * 16777619u;
    return (h ^ (h >> 16)) & 65535u;
}
static bool impossible(const query & q) {
    if (!filtering) return false;
    const int len = q[3] / branch_radix;
    const int n = q[3] % branch_radix;
    for (int i = 0; i < n; ++i) {
        if (len + i < min_suffix) continue;
        const unsigned h = suffix_key(q.data() + 4 + len + i);
        if (suffix_bits[h >> 6] & (uint64_t(1) << (h & 63))) return false;
    }
    ++filtered;
    return true;
}

int64_t elapsed_us(clock_type::time_point since) {
    return std::chrono::duration_cast<std::chrono::microseconds>(clock_type::now() - since).count();
}

void merge(match & current, const match & other) {
    if (other.length > current.length ||
            (other.length == current.length && other.next > current.next)) {
        current = other;
    }
}

query make_query(const std::vector<llama_token> & history, const llama_token * extra, int n_extra,
                 bool all_branches) {
    query q{};
    q[0] = op_query;
    q[1] = state.epoch;
    q[2] = ++state.round;
    const int len = (int) std::min(history.size(), (size_t) max_suffix);
    const int n_branch = all_branches ? n_extra + 1 : 1;
    q[3] = len * branch_radix + n_branch;
    std::copy(history.end() - len, history.end(), q.begin() + 4);
    if (n_extra > 0) {
        std::copy_n(extra, n_extra, q.begin() + 4 + len);
    }
    return q;
}

match compare(const int * suffix, int len, const llama_token * data, int pos, int offset) {
    int n = 0;
    while (n < max_suffix && n < len && n < pos && data[pos - 1 - n] == suffix[len - 1 - n]) {
        ++n;
    }
    return n >= min_suffix ? match{n, offset + pos} : match{};
}

// The indexed baseline removes the linear scan over nonmatching final tokens.
matches scan(const query & q, const std::vector<llama_token> & data, int first, int end,
             int offset, int threads, const std::unordered_map<llama_token, std::vector<int>> * index) {
    const int len = q[3] / branch_radix;
    const int n = q[3] % branch_radix;
    matches result{};
    if (index) {
        for (int i = 0; i < n; ++i) {
            const int size = len + i;
            if (size < min_suffix) {
                continue;
            }
            auto it = index->find(q[3 + size]);
            if (it != index->end()) {
                for (int pos : it->second) {
                    merge(result[i], compare(q.data() + 4, size, data.data(), pos, offset));
                }
            }
        }
        return result;
    }

    std::vector<matches> partial(threads);
#if defined(LLAMA_COURSE_MPI)
#   pragma omp parallel num_threads(threads) if(threads > 1)
#endif
    {
#if defined(LLAMA_COURSE_MPI)
        auto & best = partial[omp_get_thread_num()];
#       pragma omp for schedule(static)
#else
        auto & best = partial.front();
#endif
        for (int pos = first; pos < end; ++pos) {
            for (int i = 0; i < n; ++i) {
                merge(best[i], compare(q.data() + 4, len + i, data.data(), pos, offset));
            }
        }
    }
    for (const auto & local : partial) {
        for (int i = 0; i < n; ++i) {
            merge(result[i], local[i]);
        }
    }
    return result;
}

std::vector<llama_token> continuation(match m, llama_token anchor, int width) {
    if (m.next < 0 || width <= 0 || state.prompt[m.next] != anchor) {
        return {};
    }
    const auto first = state.prompt.begin() + m.next + 1;
    const auto end = first + std::min<ptrdiff_t>(width, state.prompt.end() - first);
    if (first != end) {
        ++state.hits;
    }
    return {first, end};
}

#if defined(LLAMA_COURSE_MPI)
void mpi_check(int rc) {
    if (rc != MPI_SUCCESS) {
        std::fprintf(stderr, "course_search MPI error %d\n", rc);
        MPI_Abort(MPI_COMM_WORLD, rc);
        std::abort();
    }
}

int worker_loop() {
    std::vector<llama_token> data;
    int offset = 0, first = 0, end = 0, epoch = 0;
    while (true) {
        query q{};
        mpi_check(MPI_Recv(q.data(), query_words, MPI_INT, 0, tag_command, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
        if (q[0] == op_stop) {
            return 0;
        }
        if (q[0] == op_prompt) {
            epoch = q[1];
            offset = q[2];
            first = q[3];
            end = q[4];
            data.resize(end);
            mpi_check(MPI_Recv(data.data(), end, MPI_INT32_T, 0, tag_prompt, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            continue;
        }
        if (q[0] != op_query || q[1] != epoch) {
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        const auto start = clock_type::now();
        const auto result = scan(q, data, first, end, offset, state.threads, nullptr);
        reply response{};
        response[0] = q[1];
        response[1] = q[2];
        response[2] = (int) std::min<int64_t>(elapsed_us(start), std::numeric_limits<int>::max());
        for (int i = 0; i < branches; ++i) {
            response[3 + 2*i] = result[i].length;
            response[4 + 2*i] = result[i].next;
        }
        mpi_check(MPI_Send(response.data(), result_words, MPI_INT, 0, tag_result, MPI_COMM_WORLD));
    }
}
#endif

void dispatch(const query & q) {
    state.message = q;
    state.pending = true;
    state.words = q[3] % branch_radix;
    ++state.calls;
#if defined(LLAMA_COURSE_MPI)
    for (int i = 0; i < state.workers; ++i) {
        mpi_check(MPI_Irecv(state.received[i].data(), result_words, MPI_INT, i + 1, tag_result,
                            MPI_COMM_WORLD, &state.requests[2*i]));
        mpi_check(MPI_Isend(state.message.data(), query_words, MPI_INT, i + 1, tag_command,
                            MPI_COMM_WORLD, &state.requests[2*i+1]));
    }
    state.bytes += state.workers * (query_words + result_words) * sizeof(int);
#endif
}

std::vector<match> collect(const query & q) {
    if (state.workers > 0) {
        dispatch(q);
        return finish();
    }
    const auto start = clock_type::now();
    const auto rows = scan(q, state.prompt, min_suffix, (int) state.prompt.size() - 1, 0, state.threads,
                           state.kind == mode::index ? &state.index : nullptr);
    ++state.calls;
    state.work_us += elapsed_us(start);
    return {rows.begin(), rows.begin() + q[3] % branch_radix};
}

#if defined(LLAMA_COURSE_MPI)
bool self_test_requested() {
    const char * flag = std::getenv("LLAMA_COURSE_SEARCH_SELF_TEST");
    return flag && flag[0] == '1';
}

int self_test() {
    int passed = 0;
    for (int count : {1, 5, 17, 32, 79, 1024}) {
        std::vector<llama_token> tokens(count);
        for (int i = 0; i < count; ++i) {
            tokens[i] = (i * i + 3 * i) % 11;
        }
        set_prompt(tokens);
        for (int start = 0; start < count; start += (count < 100 ? 1 : 19)) {
            const int len = std::min(max_suffix, count - start);
            const std::vector<llama_token> tail(tokens.begin() + start, tokens.begin() + start + len);
            const std::array<llama_token, max_draft> draft{5, 2, 1, 2, 5, 10, 6, 4, 4, 6, 10, 5, 2, 1, 2};
            for (int k : {0, 1, 4, max_draft}) {
                const auto q = make_query(tail, draft.data(), k, true);
                const auto expected = scan(q, tokens, min_suffix, count - 1, 0, 1, nullptr);
                const auto actual = collect(q);
                for (int j = 0; j < k + 1; ++j) {
                    if (expected[j].length != actual[j].length || expected[j].next != actual[j].next) {
                        std::fprintf(stderr, "course_search self-test failed size=%d start=%d k=%d branch=%d\n",
                                     count, start, k, j);
                        return 1;
                    }
                    ++passed;
                }
            }
        }
    }
    std::fprintf(stderr, "course_search %d branch results agree with serial reference\n", passed);
    return 0;
}
#endif

} // namespace

bool enabled() { return state.kind != mode::off; }
bool looks_ahead() { return state.kind == mode::overlap || state.kind == mode::all_serial; }

bool accepts_config(int slots, bool text_only, bool has_prompt_drafter) {
    return !enabled() || (slots == 1 && text_only && has_prompt_drafter);
}

bool ready() { return enabled() && state.prompt.size() > min_suffix; }

void set_prompt(const std::vector<llama_token> & tokens) {
    state.prompt = tokens;
    filtered = 0;
    filtering = state.kind == mode::overlap && std::getenv("OPT9_FILTER") != nullptr;
    if (filtering) {
        suffix_bits.fill(0);
        for (size_t end = min_suffix; end <= tokens.size(); ++end) {
            const unsigned h = suffix_key(tokens.data() + end);
            suffix_bits[h >> 6] |= uint64_t(1) << (h & 63);
        }
    }
    state.index.clear();
    state.calls = state.hits = 0;
    state.bytes = state.waited_us = state.work_us = 0;
    ++state.epoch;
    state.round = 0;
    if (state.kind == mode::index) {
        for (int pos = min_suffix; pos + 1 < (int) tokens.size(); ++pos) {
            state.index[tokens[pos - 1]].push_back(pos);
        }
    }
#if defined(LLAMA_COURSE_MPI)
    for (int i = 0; i < state.workers; ++i) {
        const int n = std::max(0, (int) tokens.size() - 1);
        const int first = (int) ((int64_t) n * i / state.workers);
        const int end = (int) ((int64_t) n * (i + 1) / state.workers);
        const int offset = std::max(0, first - max_suffix);
        const int count = end - offset;
        const query q{op_prompt, state.epoch, offset, first - offset, count};
        mpi_check(MPI_Send(q.data(), query_words, MPI_INT, i + 1, tag_command, MPI_COMM_WORLD));
        mpi_check(MPI_Send(count ? tokens.data() + offset : nullptr, count, MPI_INT32_T, i + 1,
                           tag_prompt, MPI_COMM_WORLD));
        state.bytes += sizeof(q) + count * sizeof(llama_token);
    }
#endif
}

void begin(const std::vector<llama_token> & prompt, llama_token anchor, const std::vector<llama_token> & draft) {
    if (!ready() || !looks_ahead() || draft.size() >= branches) {
        return;
    }
    // Keep the anchor and at most 15 candidates. Each branch includes the anchor.
    std::vector<llama_token> base(prompt.end() - std::min<size_t>(prompt.size(), max_suffix - 1), prompt.end());
    base.push_back(anchor);
    const auto q = make_query(base, draft.data(), (int) draft.size(), true);
    if (impossible(q)) {
        // Retain one empty match per branch so the caller consumes the lookup.
        state.words = q[3] % branch_radix;
        state.delayed = true;
        state.message = q;
        state.message[0] = 0;
        return;
    }
    if (state.kind == mode::all_serial) {
        state.message = q;
        state.delayed = true;
    } else {
        dispatch(q);
    }
}

std::vector<match> finish() {
    if (state.delayed) {
        state.delayed = false;
        if (state.message[0] == 0) return std::vector<match>(state.words);
        dispatch(state.message);
    }
    if (!state.pending) {
        return {};
    }
    const auto start = clock_type::now();
    std::vector<match> result(state.words);
#if defined(LLAMA_COURSE_MPI)
    int completed = 0;
    mpi_check(MPI_Testall((int) state.requests.size(), state.requests.data(), &completed, MPI_STATUSES_IGNORE));
    if (!completed) {
        mpi_check(MPI_Waitall((int) state.requests.size(), state.requests.data(), MPI_STATUSES_IGNORE));
    }
    int worker_max = 0;
    for (const auto & reply : state.received) {
        if (reply[0] != state.message[1] || reply[1] != state.message[2]) {
            MPI_Abort(MPI_COMM_WORLD, 2);
            std::abort();
        }
        worker_max = std::max(worker_max, reply[2]);
        for (int i = 0; i < state.words; ++i) {
            merge(result[i], {reply[3 + 2*i], reply[4 + 2*i]});
        }
    }
    state.work_us += worker_max;
#endif
    state.waited_us += elapsed_us(start);
    state.pending = false;
    return result;
}

std::vector<llama_token> propose(const std::vector<llama_token> & history, llama_token anchor, int width) {
    if (!ready()) {
        return {};
    }
    const auto q = make_query(history, nullptr, 0, false);
    if (impossible(q)) return {};
    auto result = collect(q);
    return result.empty() ? std::vector<llama_token>{} : continuation(result[0], anchor, width);
}

std::vector<llama_token> from_branch(const std::vector<match> & results, size_t accepted, llama_token anchor, int width) {
    if (accepted >= results.size()) {
        return {};
    }
    return continuation(results[accepted], anchor, width);
}

void report(int task) {
    if (ready()) {
        std::fprintf(stderr, "course_search task=%d workers=%d threads=%d calls=%d hits=%d "
                             "bytes=%lld exposed_wait_us=%lld worker_max_us=%lld filtered=%d\n",
                     task, state.workers, state.threads, state.calls, state.hits,
                     (long long) state.bytes, (long long) state.waited_us, (long long) state.work_us, filtered);
    }
}

int run(int argc, char ** argv, int (*server)(int, char **)) {
    const char * flag = std::getenv("LLAMA_COURSE_SEARCH");
    if (!flag || !*flag) {
        return server(argc, argv);
    }
#if !defined(LLAMA_COURSE_MPI)
    std::fprintf(stderr, "Build with LLAMA_COURSE_MPI=ON to enable prompt search.\n");
    return 1;
#else
    const std::string_view name(flag);
    if (name == "serial" || name == "index" || name == "omp") {
        state.kind = name == "serial" ? mode::serial : name == "index" ? mode::index : mode::omp;
        state.threads = name == "omp" ? 4 : 1;
        return self_test_requested() ? self_test() : server(argc, argv);
    }
    if (name != "mpi" && name != "hybrid" && name != "all-serial" && name != "overlap") {
        std::fprintf(stderr, "Unknown LLAMA_COURSE_SEARCH mode.\n");
        return 1;
    }
    state.kind = name == "mpi" ? mode::mpi : name == "overlap" ? mode::overlap :
                 name == "all-serial" ? mode::all_serial : mode::hybrid;
    state.threads = name == "mpi" ? 1 : 2;
    int rank = 0, size = 0, provided = 0;
    const int initialized = MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (initialized != MPI_SUCCESS) {
        std::fprintf(stderr, "MPI_Init_thread failed (%d).\n", initialized);
        return 1;
    }
    mpi_check(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    mpi_check(MPI_Comm_size(MPI_COMM_WORLD, &size));
    if (provided < MPI_THREAD_FUNNELED || size < 2) {
        std::fprintf(stderr, "Prompt search requires FUNNELED and at least two MPI ranks.\n");
        MPI_Finalize();
        return 1;
    }
    state.workers = size - 1;
    int rc = 1;
    if (rank == 0) {
        state.received.resize(state.workers);
        state.requests.resize(2 * state.workers);
        std::fprintf(stderr, "course_search MPI ranks=%d worker_threads=%d mode=%s\n", size, state.threads, flag);
        try {
            rc = self_test_requested() ? self_test() : server(argc, argv);
            finish();
        } catch (...) {
            MPI_Abort(MPI_COMM_WORLD, 3);
            return 1;
        }
        const query stop{op_stop};
        for (int i = 1; i < size; ++i) {
            mpi_check(MPI_Send(stop.data(), query_words, MPI_INT, i, tag_command, MPI_COMM_WORLD));
        }
    } else {
        rc = worker_loop();
    }
    mpi_check(MPI_Finalize());
    return rc;
#endif
}

} // namespace course_search
