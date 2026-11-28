// nn_cuda.hpp - opt-in NVIDIA CUDA backend. Include this header in place of nn.hpp.
// On Windows this header defines WIN32_LEAN_AND_MEAN and NOMINMAX before windows.h.
#pragma once

#include "nn.hpp"
#include "nn_cuda_kernels.hpp"

#include <cstdlib>
#include <filesystem>
#include <new>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace nn::backend::cuda { inline void register_backend(); }

namespace nn::cuda
{
    using Device = nn::Device;

    class Error : public std::runtime_error
    {
        int code_;

    public:
        explicit Error(const std::string &message) : Error(0, message) {}
        Error(int code, const std::string &message) : std::runtime_error(message), code_(code) {}
        int code() const noexcept { return code_; }
    };

    class OutOfMemory : public std::bad_alloc
    {
        std::string message_;

    public:
        explicit OutOfMemory(std::string message) : message_(std::move(message)) {}
        const char *what() const noexcept override { return message_.c_str(); }
    };

    struct Properties
    {
        std::string name;
        int major = 0, minor = 0, multiprocessors = 0, warp_size = 0;
        std::size_t total_memory = 0, shared_memory_per_block_optin = 0;
    };

    namespace memory
    {
        struct Stats
        {
            std::size_t in_use = 0, peak_in_use = 0, reserved = 0, allocations = 0;
        };
    }

    namespace detail
    {
        static_assert(sizeof(void *) == 8, "nn_cuda.hpp requires a 64-bit host");
        using CUresult = int;
        using CUdevice = int;
        using CUdeviceptr = unsigned long long;
        using CUcontext = struct CUctx_st *;
        using CUstream = struct CUstream_st *;
        using CUmodule = struct CUmod_st *;
        using CUfunction = struct CUfunc_st *;
        using CUevent = struct CUevent_st *;
        using CUmemoryPool = struct CUmemoryPool_st *;
        using CUgraph = struct CUgraph_st *;
        using CUgraphExec = struct CUgraphExec_st *;

#if defined(_WIN32)
        using Library = HMODULE;
        inline Library open_library(const char *name) { return LoadLibraryA(name); }
        inline auto library_symbol(Library library, const char *name) { return GetProcAddress(library, name); }
#else
        using Library = void *;
        inline Library open_library(const char *name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
        inline auto library_symbol(Library library, const char *name) { return dlsym(library, name); }
#endif

        template <typename Fn>
        Fn load_symbol(Library library, const char *name)
        {
            const auto address = library_symbol(library, name);
            Fn result = nullptr;
            static_assert(sizeof(result) == sizeof(address), "unsupported function pointer representation");
            std::memcpy(&result, &address, sizeof(result));
            return result;
        }

        inline bool env_flag(const char *name)
        {
#if defined(_MSC_VER)
            char value[2]{};
            std::size_t length = 0;
            return getenv_s(&length, value, sizeof(value), name) == 0 && length == 2 && value[0] == '1';
#else
            const char *value = std::getenv(name);
            return value && value[0] == '1' && value[1] == '\0';
#endif
        }

        inline std::string check_requirements(int driver_version, int cc_major, int cc_minor)
        {
            if (driver_version < 12080)
                return "CUDA requires an NVIDIA R570 or newer driver (CUDA 12.8 support)";
            if (cc_major * 10 + cc_minor < 75)
                return "CUDA requires a GPU with compute capability 7.5 or higher";
            return {};
        }

        struct DeviceState
        {
            CUdevice native = 0;
            Properties properties;
            std::once_flag initialize_context;
            CUcontext context = nullptr;
            CUmemoryPool pool = nullptr;
            std::mutex memory_mutex;
            std::size_t limit = 0;
            memory::Stats stats;
        };

        struct Driver
        {
            Library library = nullptr;
            std::once_flag initialize_once;
            std::string failure;
            std::vector<std::unique_ptr<DeviceState>> devices;

            CUresult (*init)(unsigned) = nullptr;
            CUresult (*driver_version)(int *) = nullptr;
            CUresult (*error_name)(CUresult, const char **) = nullptr;
            CUresult (*error_string)(CUresult, const char **) = nullptr;
            CUresult (*device_count)(int *) = nullptr;
            CUresult (*get_device)(CUdevice *, int) = nullptr;
            CUresult (*device_name)(char *, int, CUdevice) = nullptr;
            CUresult (*device_attribute)(int *, int, CUdevice) = nullptr;
            CUresult (*total_memory)(std::size_t *, CUdevice) = nullptr;
            CUresult (*retain_primary)(CUcontext *, CUdevice) = nullptr;
            CUresult (*default_pool)(CUmemoryPool *, CUdevice) = nullptr;
            CUresult (*get_context)(CUcontext *) = nullptr;
            CUresult (*push_context)(CUcontext) = nullptr;
            CUresult (*pop_context)(CUcontext *) = nullptr;
            CUresult (*sync_context)() = nullptr;
            CUresult (*create_stream)(CUstream *, unsigned) = nullptr;
            CUresult (*destroy_stream)(CUstream) = nullptr;
            CUresult (*stream_context)(CUstream, CUcontext *) = nullptr;
            CUresult (*sync_stream)(CUstream) = nullptr;
            CUresult (*query_stream)(CUstream) = nullptr;
            CUresult (*wait_event)(CUstream, CUevent, unsigned) = nullptr;
            CUresult (*create_event)(CUevent *, unsigned) = nullptr;
            CUresult (*destroy_event)(CUevent) = nullptr;
            CUresult (*record_event)(CUevent, CUstream) = nullptr;
            CUresult (*sync_event)(CUevent) = nullptr;
            CUresult (*query_event)(CUevent) = nullptr;
            CUresult (*elapsed_time)(float *, CUevent, CUevent) = nullptr;
            CUresult (*alloc_async)(CUdeviceptr *, std::size_t, CUmemoryPool, CUstream) = nullptr;
            CUresult (*free_async)(CUdeviceptr, CUstream) = nullptr;
            CUresult (*alloc)(CUdeviceptr *, std::size_t) = nullptr;
            CUresult (*free)(CUdeviceptr) = nullptr;
            CUresult (*memory_info)(std::size_t *, std::size_t *) = nullptr;
            CUresult (*pin)(void **, std::size_t, unsigned) = nullptr;
            CUresult (*unpin)(void *) = nullptr;
            CUresult (*copy_h2d)(CUdeviceptr, const void *, std::size_t, CUstream) = nullptr;
            CUresult (*copy_d2h)(void *, CUdeviceptr, std::size_t, CUstream) = nullptr;
            CUresult (*copy_d2d)(CUdeviceptr, CUdeviceptr, std::size_t, CUstream) = nullptr;
            CUresult (*set_pool_attribute)(CUmemoryPool, int, void *) = nullptr;
            CUresult (*get_pool_attribute)(CUmemoryPool, int, void *) = nullptr;
            CUresult (*trim_pool)(CUmemoryPool, std::size_t) = nullptr;
            CUresult (*load_module)(CUmodule *, const void *, unsigned, int *, void **) = nullptr;
            CUresult (*unload_module)(CUmodule) = nullptr;
            CUresult (*get_function)(CUfunction *, CUmodule, const char *) = nullptr;
            CUresult (*set_function_attribute)(CUfunction, int, int) = nullptr;
            CUresult (*launch_kernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                      unsigned, CUstream, void **, void **) = nullptr;
            CUresult (*capture_status)(CUstream, int *) = nullptr;
            CUresult (*begin_capture)(CUstream, int) = nullptr;
            CUresult (*end_capture)(CUstream, CUgraph *) = nullptr;
            CUresult (*create_graph_exec)(CUgraphExec *, CUgraph, unsigned long long) = nullptr;
            CUresult (*destroy_graph)(CUgraph) = nullptr;
            CUresult (*destroy_graph_exec)(CUgraphExec) = nullptr;
            CUresult (*launch_graph)(CUgraphExec, CUstream) = nullptr;

            std::string describe(const char *call, CUresult code) const
            {
                const char *name = nullptr, *message = nullptr;
                if (error_name) error_name(code, &name);
                if (error_string) error_string(code, &message);
                return std::string(call) + ": " + (name ? name : "CUDA error " + std::to_string(code)) +
                       (message ? " (" + std::string(message) + ")" : "");
            }

            void check(CUresult code, const char *call) const
            {
                if (code != 0) throw Error(code, describe(call, code));
            }

            template <typename Fn>
            void bind(Fn &function, const char *name)
            {
                function = load_symbol<Fn>(library, name);
                if (!function) throw Error(std::string("CUDA driver does not export ") + name);
            }

            void initialize();
        };

        inline std::atomic<bool> &exit_flag()
        {
            static std::atomic<bool> flag{false};
            return flag;
        }

        inline bool shutting_down() { return exit_flag().load(std::memory_order_relaxed); }

        inline void Driver::initialize()
        {
#if defined(_WIN32)
            library = LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
            library = open_library("libcuda.so.1");
#endif
            if (!library)
            {
                failure = "NVIDIA CUDA driver library could not be loaded";
                return;
            }
            try
            {
                bind(init, "cuInit");
                bind(driver_version, "cuDriverGetVersion");
                bind(error_name, "cuGetErrorName");
                bind(error_string, "cuGetErrorString");
                int version = 0;
                check(driver_version(&version), "cuDriverGetVersion");
                failure = check_requirements(version, 7, 5);
                if (!failure.empty()) return;
                check(init(0), "cuInit");
                (void)exit_flag();
                std::atexit([] { exit_flag().store(true, std::memory_order_relaxed); });

                bind(device_count, "cuDeviceGetCount");
                bind(get_device, "cuDeviceGet");
                bind(device_name, "cuDeviceGetName");
                bind(device_attribute, "cuDeviceGetAttribute");
                bind(total_memory, "cuDeviceTotalMem_v2");
                bind(retain_primary, "cuDevicePrimaryCtxRetain");
                bind(default_pool, "cuDeviceGetDefaultMemPool");
                bind(get_context, "cuCtxGetCurrent");
                bind(push_context, "cuCtxPushCurrent_v2");
                bind(pop_context, "cuCtxPopCurrent_v2");
                bind(sync_context, "cuCtxSynchronize");
                bind(create_stream, "cuStreamCreate");
                bind(destroy_stream, "cuStreamDestroy_v2");
                bind(stream_context, "cuStreamGetCtx");
                bind(sync_stream, "cuStreamSynchronize");
                bind(query_stream, "cuStreamQuery");
                bind(wait_event, "cuStreamWaitEvent");
                bind(create_event, "cuEventCreate");
                bind(destroy_event, "cuEventDestroy_v2");
                bind(record_event, "cuEventRecord");
                bind(sync_event, "cuEventSynchronize");
                bind(query_event, "cuEventQuery");
                bind(elapsed_time, "cuEventElapsedTime");
                bind(alloc_async, "cuMemAllocFromPoolAsync");
                bind(free_async, "cuMemFreeAsync");
                bind(alloc, "cuMemAlloc_v2");
                bind(free, "cuMemFree_v2");
                bind(memory_info, "cuMemGetInfo_v2");
                bind(pin, "cuMemHostAlloc");
                bind(unpin, "cuMemFreeHost");
                bind(copy_h2d, "cuMemcpyHtoDAsync_v2");
                bind(copy_d2h, "cuMemcpyDtoHAsync_v2");
                bind(copy_d2d, "cuMemcpyDtoDAsync_v2");
                bind(set_pool_attribute, "cuMemPoolSetAttribute");
                bind(get_pool_attribute, "cuMemPoolGetAttribute");
                bind(trim_pool, "cuMemPoolTrimTo");
                bind(load_module, "cuModuleLoadDataEx");
                bind(unload_module, "cuModuleUnload");
                bind(get_function, "cuModuleGetFunction");
                bind(set_function_attribute, "cuFuncSetAttribute");
                bind(launch_kernel, "cuLaunchKernel");
                bind(capture_status, "cuStreamIsCapturing");
                bind(begin_capture, "cuStreamBeginCapture_v2");
                bind(end_capture, "cuStreamEndCapture");
                bind(create_graph_exec, "cuGraphInstantiateWithFlags");
                bind(destroy_graph, "cuGraphDestroy");
                bind(destroy_graph_exec, "cuGraphExecDestroy");
                bind(launch_graph, "cuGraphLaunch");

                int count = 0;
                check(device_count(&count), "cuDeviceGetCount");
                for (int i = 0; i < count; ++i)
                {
                    auto state = std::make_unique<DeviceState>();
                    check(get_device(&state->native, i), "cuDeviceGet");
                    auto &p = state->properties;
                    check(device_attribute(&p.major, 75, state->native), "cuDeviceGetAttribute");
                    check(device_attribute(&p.minor, 76, state->native), "cuDeviceGetAttribute");
                    if (!check_requirements(version, p.major, p.minor).empty()) continue;
                    check(device_attribute(&p.multiprocessors, 16, state->native), "cuDeviceGetAttribute");
                    check(device_attribute(&p.warp_size, 10, state->native), "cuDeviceGetAttribute");
                    int shared = 0;
                    check(device_attribute(&shared, 97, state->native), "cuDeviceGetAttribute");
                    p.shared_memory_per_block_optin = static_cast<std::size_t>(shared);
                    check(total_memory(&p.total_memory, state->native), "cuDeviceTotalMem_v2");
                    char name[256]{};
                    check(device_name(name, static_cast<int>(sizeof(name)), state->native), "cuDeviceGetName");
                    p.name = name;
                    devices.push_back(std::move(state));
                }
                if (devices.empty())
                    failure = count == 0 ? "No NVIDIA CUDA device was found" : check_requirements(version, 0, 0);
            }
            catch (const Error &e)
            {
                devices.clear();
                failure = e.what();
            }
        }

        inline Driver &driver()
        {
            // The loaded driver and retained primary contexts outlive static GPU objects.
            static Driver *const value = new Driver;
            Driver &api = *value;
            std::call_once(api.initialize_once, [&api] { api.initialize(); });
            return api;
        }

        inline std::atomic<bool> &enabled()
        {
            static std::atomic<bool> value{!env_flag("NN_CUDA_DISABLE")};
            return value;
        }

        inline DeviceState &find_device(Device d)
        {
            if (!enabled().load(std::memory_order_relaxed))
                throw Error("CUDA is disabled by NN_CUDA_DISABLE or cuda::set_enabled(false)");
            Driver &api = driver();
            if (!api.failure.empty()) throw Error(api.failure);
            if (d.is_cpu() || d.index < 0 || static_cast<std::size_t>(d.index) >= api.devices.size())
                throw std::out_of_range("Invalid CUDA device " + d.str());
            return *api.devices[static_cast<std::size_t>(d.index)];
        }

        inline DeviceState &get_state(Device d)
        {
            auto &state = find_device(d);
            std::call_once(state.initialize_context, [&state] {
                auto &api = driver();
                int pools = 0;
                api.check(api.device_attribute(&pools, 115, state.native), "cuDeviceGetAttribute");
                if (pools)
                {
                    api.check(api.default_pool(&state.pool, state.native), "cuDeviceGetDefaultMemPool");
                    auto threshold = (std::numeric_limits<std::uint64_t>::max)();
                    api.check(api.set_pool_attribute(state.pool, 4, &threshold), "cuMemPoolSetAttribute");
                }
                api.check(api.retain_primary(&state.context, state.native), "cuDevicePrimaryCtxRetain");
            });
            return state;
        }

        class ContextGuard
        {
            Driver &api_ = driver();
            bool pushed_ = false;

        public:
            explicit ContextGuard(CUcontext context)
            {
                CUcontext previous = nullptr;
                api_.check(api_.get_context(&previous), "cuCtxGetCurrent");
                if (previous != context)
                {
                    api_.check(api_.push_context(context), "cuCtxPushCurrent_v2");
                    pushed_ = true;
                }
            }
            explicit ContextGuard(Device d) : ContextGuard(get_state(d).context) {}
            ContextGuard(const ContextGuard &) = delete;
            ContextGuard &operator=(const ContextGuard &) = delete;
            ~ContextGuard()
            {
                if (pushed_)
                {
                    CUcontext popped = nullptr;
                    api_.pop_context(&popped);
                }
            }
        };

        struct Counters
        {
            std::atomic<std::size_t> synchronizations{0}, transfers{0}, uploads{0}, launches{0};
            std::atomic<bool> sync_after_launch{false};
        };

        inline Counters &counters()
        {
            static Counters value;
            return value;
        }

        inline void increment(std::atomic<std::size_t> &value) { value.fetch_add(1, std::memory_order_relaxed); }

        inline bool query(CUresult result, const char *call)
        {
            if (result == 600) return false; // CUDA_ERROR_NOT_READY
            driver().check(result, call);
            return true;
        }

        inline CUdeviceptr device_address(const void *pointer) { return reinterpret_cast<CUdeviceptr>(pointer); }
        inline CUstream native_stream(void *handle) { return static_cast<CUstream>(handle); }

        inline CUstream &capture_stream()
        {
            thread_local CUstream value = nullptr;
            return value;
        }

        inline void ensure_not_capturing(CUstream stream, const char *call)
        {
            int status = 0;
            if (stream) driver().check(driver().capture_status(stream, &status), "cuStreamIsCapturing");
            if (status != 0 || capture_stream())
                throw Error(std::string("synchronization inside graph capture: ") + call);
        }

        inline void sync_stream(CUstream stream, const char *call)
        {
            ensure_not_capturing(stream, call);
            increment(counters().synchronizations);
            driver().check(driver().sync_stream(stream), call);
        }
    }

    inline bool available()
    {
        return detail::enabled().load(std::memory_order_relaxed) && detail::driver().failure.empty();
    }

    inline std::string unavailable_reason()
    {
        if (!detail::enabled().load(std::memory_order_relaxed))
            return "CUDA is disabled by NN_CUDA_DISABLE or cuda::set_enabled(false)";
        return detail::driver().failure;
    }

    inline void set_enabled(bool value) { detail::enabled().store(value, std::memory_order_relaxed); }

    inline int device_count() { return available() ? static_cast<int>(detail::driver().devices.size()) : 0; }

    inline Device device(int index = 0)
    {
        const auto d = Device::cuda(index);
        (void)detail::find_device(d);
        nn::backend::cuda::register_backend();
        return d;
    }

    inline Properties properties(Device d = device()) { return detail::find_device(d).properties; }

    namespace debug
    {
        inline std::size_t synchronizations() { return detail::counters().synchronizations.load(std::memory_order_relaxed); }
        inline std::size_t transfers() { return detail::counters().transfers.load(std::memory_order_relaxed); }
        inline std::size_t uploads() { return detail::counters().uploads.load(std::memory_order_relaxed); }
        inline std::size_t launches() { return detail::counters().launches.load(std::memory_order_relaxed); }
        inline bool sync_after_launch() { return detail::counters().sync_after_launch.load(std::memory_order_relaxed); }
        inline void reset_counters()
        {
            auto &value = detail::counters();
            value.synchronizations.store(0, std::memory_order_relaxed);
            value.transfers.store(0, std::memory_order_relaxed);
            value.uploads.store(0, std::memory_order_relaxed);
            value.launches.store(0, std::memory_order_relaxed);
        }
        inline void set_sync_after_launch(bool value) { detail::counters().sync_after_launch.store(value, std::memory_order_relaxed); }
    }

    class Stream;
    class Event;

    namespace detail
    {
        struct StreamState
        {
            Device device;
            DeviceState &state;
            CUstream handle = nullptr;

            explicit StreamState(Device d) : device(d), state(get_state(d))
            {
                ContextGuard context(state.context);
                auto &api = driver();
                api.check(api.create_stream(&handle, 1), "cuStreamCreate"); // CU_STREAM_NON_BLOCKING
            }

            ~StreamState()
            {
                if (shutting_down()) return;
                try
                {
                    ContextGuard context(state.context);
                    driver().destroy_stream(handle);
                }
                catch (const Error &) {}
            }
        };

        using StreamLease = std::shared_ptr<StreamState>;
        const StreamLease &retain_stream(const Stream &s);
    }

    class StreamGuard;

    class Stream
    {
        detail::StreamLease state_;

        friend const detail::StreamLease &detail::retain_stream(const Stream &s);

    public:
        explicit Stream(Device d = cuda::device()) : state_(std::make_shared<detail::StreamState>(d)) {}
        Stream(const Stream &) = delete;
        Stream &operator=(const Stream &) = delete;
        Stream(Stream &&) noexcept = default;
        Stream &operator=(Stream &&) noexcept = default;

        static Stream &current();
        static Stream &current(Device d);

        Device device() const { return detail::retain_stream(*this)->device; }
        void *handle() const { return detail::retain_stream(*this)->handle; }

        void synchronize() const
        {
            const auto &s = detail::retain_stream(*this);
            detail::ContextGuard context(s->state.context);
            detail::sync_stream(s->handle, "cuStreamSynchronize");
        }

        bool ready() const
        {
            const auto &s = detail::retain_stream(*this);
            detail::ContextGuard context(s->state.context);
            return detail::query(detail::driver().query_stream(s->handle), "cuStreamQuery");
        }

        void wait(const Event &event) const;
    };

    namespace detail
    {
        inline const StreamLease &retain_stream(const Stream &s)
        {
            if (!enabled().load(std::memory_order_relaxed)) throw Error(unavailable_reason());
            if (!s.state_) throw Error("CUDA stream has been moved from");
            return s.state_;
        }

        inline const StreamLease &require_stream(Device d, const Stream &s)
        {
            const auto &lease = retain_stream(s);
            if (lease->device != d)
                throw std::invalid_argument("CUDA stream for " + lease->device.str() + " with resources on " + d.str());
            return lease;
        }
    }

    class StreamGuard
    {
        Stream &stream_;
        StreamGuard *previous_ = nullptr;

        static StreamGuard *&active()
        {
            thread_local StreamGuard *value = nullptr;
            return value;
        }

        friend class Stream;

    public:
        explicit StreamGuard(Stream &s) : stream_(s), previous_(active())
        {
            (void)s.device();
            active() = this;
        }
        StreamGuard(const StreamGuard &) = delete;
        StreamGuard &operator=(const StreamGuard &) = delete;
        ~StreamGuard() { active() = previous_; }
    };

    inline Stream &Stream::current()
    {
        if (auto *guard = StreamGuard::active())
        {
            (void)guard->stream_.device();
            return guard->stream_;
        }
        return current(cuda::device());
    }

    inline Stream &Stream::current(Device d)
    {
        (void)detail::find_device(d);
        for (auto *guard = StreamGuard::active(); guard; guard = guard->previous_)
            if (guard->stream_.device() == d) return guard->stream_;

        using Streams = std::map<int, Stream>;
        NN_THREAD_LOCAL(Streams, streams);
        return streams.try_emplace(d.index, d).first->second;
    }

    class Event
    {
        Device device_;
        detail::CUcontext context_;
        detail::CUevent handle_ = nullptr;
        detail::StreamLease recorded_stream_;

        friend class Stream;

        void reset() noexcept
        {
            if (handle_ && !detail::shutting_down())
            {
                try
                {
                    detail::ContextGuard context(context_);
                    detail::driver().destroy_event(handle_);
                }
                catch (const Error &) {}
            }
        }

    public:
        explicit Event(Device d = cuda::device(), bool timing = true) : device_(d), context_(detail::get_state(d).context)
        {
            detail::ContextGuard context(context_);
            auto &api = detail::driver();
            api.check(api.create_event(&handle_, timing ? 0u : 2u), "cuEventCreate");
        }

        Event(const Event &) = delete;
        Event &operator=(const Event &) = delete;
        Event(Event &&other) noexcept
            : device_(other.device_), context_(other.context_), handle_(std::exchange(other.handle_, nullptr)),
              recorded_stream_(std::move(other.recorded_stream_)) {}

        Event &operator=(Event &&other) noexcept
        {
            if (this != &other)
            {
                reset();
                device_ = other.device_;
                context_ = other.context_;
                handle_ = std::exchange(other.handle_, nullptr);
                recorded_stream_ = std::move(other.recorded_stream_);
            }
            return *this;
        }

        ~Event() { reset(); }

        void record() { record(Stream::current(device_)); }

        void record(const Stream &s)
        {
            const auto &stream = detail::require_stream(device_, s);
            detail::ContextGuard context(context_);
            auto &api = detail::driver();
            api.check(api.record_event(handle_, stream->handle), "cuEventRecord");
            recorded_stream_ = stream;
        }

        void synchronize() const
        {
            detail::ContextGuard context(device_);
            detail::ensure_not_capturing(recorded_stream_ ? recorded_stream_->handle : nullptr, "cuEventSynchronize");
            auto &api = detail::driver();
            detail::increment(detail::counters().synchronizations);
            api.check(api.sync_event(handle_), "cuEventSynchronize");
        }

        bool ready() const
        {
            detail::ContextGuard context(device_);
            return detail::query(detail::driver().query_event(handle_), "cuEventQuery");
        }

        float elapsed_ms(const Event &end) const
        {
            if (device_ != end.device_) throw std::invalid_argument("CUDA timing events must be on the same device");
            detail::ContextGuard context(device_);
            float milliseconds = 0;
            auto &api = detail::driver();
            api.check(api.elapsed_time(&milliseconds, handle_, end.handle_), "cuEventElapsedTime");
            return milliseconds;
        }
    };

    inline void Stream::wait(const Event &event) const
    {
        const auto &s = detail::retain_stream(*this);
        detail::ContextGuard context(s->state.context);
        auto &api = detail::driver();
        api.check(api.wait_event(s->handle, event.handle_, 0), "cuStreamWaitEvent");
    }

    inline void synchronize(Device d = device())
    {
        detail::ContextGuard context(d);
        detail::ensure_not_capturing(nullptr, "cuCtxSynchronize");
        auto &api = detail::driver();
        detail::increment(detail::counters().synchronizations);
        api.check(api.sync_context(), "cuCtxSynchronize");
    }

    namespace detail
    {
        inline std::size_t free_memory(Device d)
        {
            ContextGuard context(d);
            auto &api = driver();
            std::size_t free = 0, total = 0;
            api.check(api.memory_info(&free, &total), "cuMemGetInfo_v2");
            return free;
        }

        inline std::size_t buffer_bytes(std::size_t count)
        {
            if (count > (std::numeric_limits<std::size_t>::max)() / sizeof(float))
                throw OutOfMemory("CUDA buffer size overflows the address space");
            return count * sizeof(float);
        }

        inline CUdeviceptr allocate(std::size_t bytes, const Stream &s)
        {
            const auto &stream = retain_stream(s);
            if (bytes == 0) return 0;
            DeviceState &state = stream->state;
            ContextGuard context(state.context);
            auto &api = driver();
            std::lock_guard<std::mutex> lock(state.memory_mutex);
            if (bytes > (std::numeric_limits<std::size_t>::max)() - state.stats.in_use ||
                (state.limit && (bytes > state.limit || state.stats.in_use > state.limit - bytes)))
                throw OutOfMemory("CUDA memory limit exceeded on " + stream->device.str());

            CUdeviceptr ptr = 0;
            const char *call = state.pool ? "cuMemAllocFromPoolAsync" : "cuMemAlloc_v2";
            const auto result = state.pool ? api.alloc_async(&ptr, bytes, state.pool, stream->handle) : api.alloc(&ptr, bytes);
            if (result == 2) throw OutOfMemory(api.describe(call, result)); // CUDA_ERROR_OUT_OF_MEMORY
            api.check(result, call);
            state.stats.in_use += bytes;
            state.stats.peak_in_use = (std::max)(state.stats.peak_in_use, state.stats.in_use);
            ++state.stats.allocations;
            return ptr;
        }

        inline void release(CUdeviceptr ptr, std::size_t bytes, DeviceState &state, CUstream stream) noexcept
        {
            if (ptr == 0 || shutting_down()) return;
            try
            {
                ContextGuard context(state.context);
                auto &api = driver();
                const auto result = state.pool ? api.free_async(ptr, stream) : api.free(ptr);
                if (result == 0)
                {
                    std::lock_guard<std::mutex> lock(state.memory_mutex);
                    state.stats.in_use -= bytes;
                }
            }
            catch (const Error &) {}
        }

        inline void release(CUdeviceptr ptr, std::size_t bytes, const StreamLease &stream) noexcept
        {
            if (stream) release(ptr, bytes, stream->state, stream->handle);
        }

        inline void release(CUdeviceptr ptr, std::size_t bytes, Device d, void *stream) noexcept
        {
            if (ptr == 0 || shutting_down()) return;
            auto &api = driver();
            if (!d.is_cpu() && d.index >= 0 && static_cast<std::size_t>(d.index) < api.devices.size())
                release(ptr, bytes, *api.devices[static_cast<std::size_t>(d.index)], native_stream(stream));
        }

        inline void release(CUdeviceptr ptr, std::size_t bytes, void *stream) noexcept
        {
            if (ptr == 0 || shutting_down()) return;
            auto &api = driver();
            CUcontext context = nullptr;
            if (api.stream_context(native_stream(stream), &context) == 0)
                for (auto &state : api.devices)
                    if (state->context == context)
                    {
                        release(ptr, bytes, *state, native_stream(stream));
                        return;
                    }
        }
    }

    namespace memory
    {
        inline Stats stats(Device d = device())
        {
            auto &state = detail::get_state(d);
            std::lock_guard<std::mutex> lock(state.memory_mutex);
            auto result = state.stats;
            result.reserved = result.in_use;
            if (state.pool)
            {
                detail::ContextGuard context(state.context);
                auto &api = detail::driver();
                api.check(api.get_pool_attribute(state.pool, 5, &result.reserved), "cuMemPoolGetAttribute");
            }
            return result;
        }

        inline void reset_peak(Device d = device())
        {
            auto &state = detail::get_state(d);
            std::lock_guard<std::mutex> lock(state.memory_mutex);
            state.stats.peak_in_use = state.stats.in_use;
        }

        inline void set_limit(std::size_t bytes, Device d = device())
        {
            auto &state = detail::get_state(d);
            std::lock_guard<std::mutex> lock(state.memory_mutex);
            state.limit = bytes;
        }

        inline void empty_cache(Device d = device())
        {
            auto &state = detail::get_state(d);
            synchronize(d);
            if (state.pool)
            {
                detail::ContextGuard context(state.context);
                auto &api = detail::driver();
                api.check(api.trim_pool(state.pool, 0), "cuMemPoolTrimTo");
            }
        }
    }

    namespace detail
    {
        struct StagingSlot
        {
            void *data = nullptr;
            std::size_t capacity;
            CUevent ready = nullptr;
            bool busy = false;

            explicit StagingSlot(std::size_t bytes) : capacity(bytes)
            {
                auto &api = driver();
                api.check(api.create_event(&ready, 2), "cuEventCreate");
                const auto result = api.pin(&data, capacity, 1); // CU_MEMHOSTALLOC_PORTABLE
                if (result != 0)
                {
                    api.destroy_event(ready);
                    if (result == 2) throw OutOfMemory(api.describe("cuMemHostAlloc", result));
                    api.check(result, "cuMemHostAlloc");
                }
            }

            bool available() const { return !busy || query(driver().query_event(ready), "cuEventQuery"); }

            void submitted(CUstream stream)
            {
                busy = true;
                auto &api = driver();
                api.check(api.record_event(ready, stream), "cuEventRecord");
            }
        };

        struct StagingRing
        {
            static constexpr std::size_t slot_count = 16;
            static constexpr std::size_t slot_bytes = (1u << 20) / slot_count;
            std::array<std::unique_ptr<StagingSlot>, slot_count> slots;
            std::vector<std::unique_ptr<StagingSlot>> overflow;
            std::size_t cursor = 0;

            StagingSlot &acquire(std::size_t bytes)
            {
                if (bytes <= slot_bytes)
                    for (std::size_t i = 0; i < slot_count; ++i)
                    {
                        const auto index = (cursor + i) % slot_count;
                        auto &entry = slots[index];
                        if (!entry) entry = std::make_unique<StagingSlot>(slot_bytes);
                        if (entry->available())
                        {
                            cursor = (index + 1) % slot_count;
                            return *entry;
                        }
                    }
                for (auto &entry : overflow)
                    if (entry->capacity >= bytes && entry->available()) return *entry;
                overflow.push_back(std::make_unique<StagingSlot>((std::max)(bytes, slot_bytes)));
                return *overflow.back();
            }
        };

        inline StagingRing &staging(Device d)
        {
            // Staging pages can still be in flight at thread exit. Keep them registered for the
            // life of the process, so thread and static destruction never need to synchronize.
            using Rings = std::map<int, std::unique_ptr<StagingRing>>;
            thread_local Rings *const rings = new Rings;
            auto &ring = (*rings)[d.index];
            if (!ring) ring = std::make_unique<StagingRing>();
            return *ring;
        }

        inline void copy_to_device_pinned(CUdeviceptr dst, const void *src, std::size_t bytes, const Stream &s,
                                          bool count_transfer = true)
        {
            const auto &stream = retain_stream(s);
            if (bytes == 0) return;
            ContextGuard context(stream->state.context);
            auto &api = driver();
            api.check(api.copy_h2d(dst, src, bytes, stream->handle), "cuMemcpyHtoDAsync_v2");
            increment(count_transfer ? counters().transfers : counters().uploads);
        }

        inline void copy_to_host_pinned(void *dst, CUdeviceptr src, std::size_t bytes, const Stream &s,
                                        bool count_transfer = true)
        {
            const auto &stream = retain_stream(s);
            if (bytes == 0) return;
            ContextGuard context(stream->state.context);
            auto &api = driver();
            api.check(api.copy_d2h(dst, src, bytes, stream->handle), "cuMemcpyDtoHAsync_v2");
            if (count_transfer) increment(counters().transfers);
        }

        inline void copy_to_device(CUdeviceptr dst, const void *src, std::size_t bytes, const Stream &s,
                                   bool count_transfer = true)
        {
            const auto &stream = retain_stream(s);
            if (bytes == 0) return;
            ContextGuard context(stream->state.context);
            auto &api = driver();
            int status = 0;
            api.check(api.capture_status(stream->handle, &status), "cuStreamIsCapturing");
            if (status != 0) throw Error("staged host upload inside graph capture requires persistent pinned memory");
            auto &slot = staging(stream->device).acquire(bytes);
            std::memcpy(slot.data, src, bytes);
            copy_to_device_pinned(dst, slot.data, bytes, s, count_transfer);
            slot.submitted(stream->handle);
        }

        inline void copy_to_host(void *dst, CUdeviceptr src, std::size_t bytes, const Stream &s, bool count_transfer = true)
        {
            const auto &stream = retain_stream(s);
            if (bytes == 0) return;
            ContextGuard context(stream->state.context);
            ensure_not_capturing(stream->handle, "cuMemcpyDtoHAsync_v2");
            auto &slot = staging(stream->device).acquire(bytes);
            copy_to_host_pinned(slot.data, src, bytes, s, count_transfer);
            slot.submitted(stream->handle);
            sync_stream(stream->handle, "cuStreamSynchronize");
            std::memcpy(dst, slot.data, bytes);
        }

        inline void copy_device(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, const Stream &s)
        {
            const auto &stream = retain_stream(s);
            if (bytes == 0 || dst == src) return;
            ContextGuard context(stream->state.context);
            auto &api = driver();
            api.check(api.copy_d2d(dst, src, bytes, stream->handle), "cuMemcpyDtoDAsync_v2");
        }

        struct SmallUpload
        {
            CUdeviceptr ptr;
            std::size_t bytes;
            StreamLease stream;

            ~SmallUpload() { release(ptr, bytes, stream); }
        };

        inline auto &pending_uploads()
        {
            using Uploads = std::multimap<CUstream, std::unique_ptr<SmallUpload>>;
            NN_THREAD_LOCAL(Uploads, uploads);
            return uploads;
        }

        inline CUdeviceptr upload_small(const void *host, std::size_t bytes, const Stream &s)
        {
            if (bytes == 0) return 0;
            auto upload = std::make_unique<SmallUpload>();
            upload->stream = retain_stream(s);
            upload->bytes = bytes;
            upload->ptr = allocate(bytes, s);
            copy_to_device(upload->ptr, host, bytes, s, false);
            const auto ptr = upload->ptr;
            const auto stream = upload->stream->handle;
            pending_uploads().emplace(stream, std::move(upload));
            return ptr;
        }
    }

    class Buffer
    {
        detail::CUdeviceptr ptr_ = 0;
        std::size_t size_ = 0;
        Device device_ = Device::cuda();
        mutable detail::StreamLease stream_;

        void order_on(const Stream &s) const
        {
            const auto &destination = detail::require_stream(device_, s);
            if (!stream_ || stream_ == destination) return;
            detail::ContextGuard context(stream_->state.context);
            auto &api = detail::driver();
            detail::CUevent barrier = nullptr;
            api.check(api.create_event(&barrier, 2), "cuEventCreate");
            const auto recorded = api.record_event(barrier, stream_->handle);
            const auto waited = recorded == 0 ? api.wait_event(destination->handle, barrier, 0) : 0;
            api.destroy_event(barrier);
            api.check(recorded, "cuEventRecord");
            api.check(waited, "cuStreamWaitEvent");
            stream_ = destination;
        }

    public:
        Buffer() = default;
        explicit Buffer(std::size_t count, Device d = cuda::device()) : Buffer(count, Stream::current(d)) {}
        Buffer(std::size_t count, const Stream &s)
            : size_(count), device_(s.device()), stream_(detail::retain_stream(s))
        {
            ptr_ = detail::allocate(detail::buffer_bytes(count), s);
        }

        Buffer(const Buffer &) = delete;
        Buffer &operator=(const Buffer &) = delete;
        Buffer(Buffer &&other) noexcept
            : ptr_(std::exchange(other.ptr_, 0)), size_(std::exchange(other.size_, 0)),
              device_(other.device_), stream_(std::move(other.stream_)) {}

        Buffer &operator=(Buffer &&other) noexcept
        {
            if (this != &other)
            {
                detail::release(ptr_, size_ * sizeof(float), stream_);
                ptr_ = std::exchange(other.ptr_, 0);
                size_ = std::exchange(other.size_, 0);
                device_ = other.device_;
                stream_ = std::move(other.stream_);
            }
            return *this;
        }

        ~Buffer() { detail::release(ptr_, size_ * sizeof(float), stream_); }

        float *data() const { return reinterpret_cast<float *>(ptr_); }
        std::size_t size() const { return size_; }
        Device device() const { return device_; }

        // Record a raw-pointer use after arranging stream ordering, for example with an Event.
        void record_use(const Stream &s) const { stream_ = detail::require_stream(device_, s); }

        void resize(std::size_t count)
        {
            if (count != size_) *this = Buffer(count, device_);
        }

        void upload(Span<const float> host) { upload(host, Stream::current(device_)); }

        void upload(Span<const float> host, const Stream &s)
        {
            if (host.size() > size_) throw std::out_of_range("CUDA Buffer::upload exceeds buffer size");
            order_on(s);
            detail::copy_to_device(ptr_, host.data(), detail::buffer_bytes(host.size()), s);
        }

        void download(Span<float> host) const { download(host, Stream::current(device_)); }

        void download(Span<float> host, const Stream &s) const
        {
            if (host.size() > size_) throw std::out_of_range("CUDA Buffer::download exceeds buffer size");
            const auto &stream = detail::require_stream(device_, s);
            {
                detail::ContextGuard context(stream->state.context);
                detail::ensure_not_capturing(stream->handle, "Buffer::download");
            }
            order_on(s);
            detail::copy_to_host(host.data(), ptr_, detail::buffer_bytes(host.size()), s);
        }
    };

    class PinnedBuffer
    {
        Device device_;
        void *data_ = nullptr;
        std::size_t size_ = 0;

        void reset() noexcept
        {
            if (!data_ || detail::shutting_down()) return;
            try
            {
                const auto &state = detail::driver().devices[static_cast<std::size_t>(device_.index)];
                detail::ContextGuard context(state->context);
                detail::driver().unpin(data_);
            }
            catch (const Error &) {}
        }

    public:
        explicit PinnedBuffer(std::size_t count, Device d = device()) : device_(d), size_(count)
        {
            detail::ContextGuard context(d);
            if (size_ == 0) return;
            auto &api = detail::driver();
            const auto result = api.pin(&data_, detail::buffer_bytes(count), 1);
            if (result == 2) throw OutOfMemory(api.describe("cuMemHostAlloc", result));
            api.check(result, "cuMemHostAlloc");
        }

        PinnedBuffer(const PinnedBuffer &) = delete;
        PinnedBuffer &operator=(const PinnedBuffer &) = delete;
        PinnedBuffer(PinnedBuffer &&other) noexcept
            : device_(other.device_), data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

        PinnedBuffer &operator=(PinnedBuffer &&other) noexcept
        {
            if (this != &other)
            {
                reset();
                device_ = other.device_;
                data_ = std::exchange(other.data_, nullptr);
                size_ = std::exchange(other.size_, 0);
            }
            return *this;
        }

        ~PinnedBuffer() { reset(); }
        float *data() const { return static_cast<float *>(data_); }
        std::size_t size() const { return size_; }
    };

    struct Dim3 { unsigned x = 1, y = 1, z = 1; };

    namespace detail
    {
        struct ModuleState
        {
            Device device;
            CUcontext context;
            CUmodule handle = nullptr;
            std::mutex mutex;
            std::map<std::string, CUfunction> kernels;

            explicit ModuleState(Device d) : device(d), context(get_state(d).context) {}

            ~ModuleState()
            {
                if (!handle || shutting_down()) return;
                try
                {
                    ContextGuard current(context);
                    driver().unload_module(handle);
                }
                catch (const Error &) {}
            }
        };
    }

    struct Kernel
    {
        void *handle = nullptr;
        const char *name = "";
        Device device;
        std::shared_ptr<detail::ModuleState> module;
    };

    class Module
    {
        std::shared_ptr<detail::ModuleState> state_;

        explicit Module(std::shared_ptr<detail::ModuleState> state) : state_(std::move(state)) {}

    public:
        static Module from_ptx(const std::string &ptx, Device d = cuda::device())
        {
            auto state = std::make_shared<detail::ModuleState>(d);
            detail::ContextGuard context(state->context);
            auto &api = detail::driver();
            std::array<char, 8192> log{};
            int options[] = {5, 6}; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
            void *args[] = {log.data(), reinterpret_cast<void *>(log.size() - 1)};
            const auto result = api.load_module(&state->handle, ptx.c_str(), 2, options, args);
            if (result != 0)
            {
                const auto description = api.describe("cuModuleLoadDataEx", result);
                throw Error(result, log[0] ? description + "\n" + log.data() : description);
            }
            return Module(std::move(state));
        }

        Kernel kernel(const char *name) const
        {
            if (!state_) throw Error("CUDA module has been moved from");
            detail::ContextGuard context(state_->device);
            auto &api = detail::driver();
            std::lock_guard<std::mutex> lock(state_->mutex);
            auto entry = state_->kernels.find(name);
            if (entry == state_->kernels.end())
            {
                detail::CUfunction function = nullptr;
                const auto result = api.get_function(&function, state_->handle, name);
                if (result != 0) throw Error(result, api.describe("cuModuleGetFunction", result) + " for " + name);
                entry = state_->kernels.emplace(name, function).first;
            }
            return {entry->second, entry->first.c_str(), state_->device, state_};
        }
    };

    namespace detail
    {
        struct Modules
        {
            std::mutex mutex;
            std::map<std::pair<int, std::string>, Module> loaded;
        };

        inline Modules &modules()
        {
            static Modules *const cache = new Modules;
            return *cache;
        }

        inline std::string embedded_ptx(const embedded::ModuleImage &image)
        {
            std::string result;
            for (std::size_t i = 0; i < image.part_count; ++i) result += image.parts[i];
            return result;
        }

        inline const Module &module(const char *name, Device d)
        {
            const auto &p = find_device(d).properties;
            auto &cache = modules();
            std::lock_guard<std::mutex> lock(cache.mutex);
            const auto key = std::make_pair(d.index, std::string(name));
            const auto found = cache.loaded.find(key);
            if (found != cache.loaded.end()) return found->second;
            for (const auto &image : embedded::modules)
                if (image.name == key.second)
                {
                    if (p.major * 10 + p.minor < image.min_compute)
                        throw Error(key.second + " needs compute capability " + std::to_string(image.min_compute / 10) +
                                    "." + std::to_string(image.min_compute % 10));
                    return cache.loaded.emplace(key, Module::from_ptx(embedded_ptx(image), d)).first->second;
                }
            throw Error("Unknown embedded CUDA module " + key.second);
        }

        inline const Module &module(const char *name, const Stream &s) { return module(name, s.device()); }

        struct KernelRef
        {
            const char *module;
            const char *name;

            struct Entry
            {
                Kernel kernel;
                Entry *next;
            };
            mutable std::atomic<Entry *> entries{nullptr};
            mutable std::mutex mutex;

            KernelRef(const char *module_name, const char *kernel_name) : module(module_name), name(kernel_name) {}

            const Kernel &get(Device d) const
            {
                if (!enabled().load(std::memory_order_relaxed)) throw Error(unavailable_reason());
                for (const auto *entry = entries.load(std::memory_order_acquire); entry; entry = entry->next)
                    if (entry->kernel.device == d) return entry->kernel;

                std::lock_guard<std::mutex> lock(mutex);
                auto *head = entries.load(std::memory_order_relaxed);
                for (const auto *entry = head; entry; entry = entry->next)
                    if (entry->kernel.device == d) return entry->kernel;
                auto *entry = new Entry{detail::module(module, d).kernel(name), head};
                entries.store(entry, std::memory_order_release);
                return entry->kernel;
            }
        };

        inline std::size_t loaded_module_count(Device d)
        {
            (void)find_device(d);
            auto &cache = modules();
            std::lock_guard<std::mutex> lock(cache.mutex);
            const auto begin = cache.loaded.lower_bound({d.index, {}});
            const auto end = cache.loaded.lower_bound({d.index + 1, {}});
            return static_cast<std::size_t>(std::distance(begin, end));
        }

        inline unsigned grid_for(std::size_t count, unsigned block, Device d)
        {
            if (count == 0 || block == 0) throw std::invalid_argument("CUDA grid size requires nonzero work and block size");
            const auto sms = static_cast<std::size_t>(find_device(d).properties.multiprocessors);
            return static_cast<unsigned>((std::min)(1 + (count - 1) / block, 8 * sms));
        }

        inline unsigned grid_for(std::size_t count, unsigned block = 256) { return grid_for(count, block, Stream::current().device()); }

        inline void set_max_dynamic_shared_memory(const Kernel &kernel, std::size_t bytes)
        {
            if (bytes > static_cast<std::size_t>((std::numeric_limits<int>::max)()))
                throw std::invalid_argument("CUDA dynamic shared memory size is out of range");
            ContextGuard context(kernel.device);
            auto &api = driver();
            const auto result = api.set_function_attribute(static_cast<CUfunction>(kernel.handle), 8, static_cast<int>(bytes));
            if (result != 0) throw Error(result, api.describe("cuFuncSetAttribute", result) + " for " + kernel.name);
        }
    }

    template <typename... Args>
    void launch(const Kernel &kernel, Dim3 grid, Dim3 block, std::size_t shared_bytes, const Stream &s, const Args &...args)
    {
        const auto &stream = detail::require_stream(kernel.device, s);
        if (!kernel.handle || grid.x == 0 || grid.y == 0 || grid.z == 0 || block.x == 0 || block.y == 0 || block.z == 0 ||
            shared_bytes > (std::numeric_limits<unsigned>::max)())
            throw Error(std::string(kernel.name) + ": invalid CUDA launch configuration at launch");
        detail::ContextGuard context(stream->state.context);
        auto &api = detail::driver();
        const bool sync = detail::counters().sync_after_launch.load(std::memory_order_relaxed);
        if (sync) detail::ensure_not_capturing(stream->handle, "debug::set_sync_after_launch");
        std::array<void *, sizeof...(Args)> parameters{const_cast<void *>(static_cast<const void *>(std::addressof(args)))...};
        const auto result = api.launch_kernel(static_cast<detail::CUfunction>(kernel.handle), grid.x, grid.y, grid.z,
                                              block.x, block.y, block.z, static_cast<unsigned>(shared_bytes), stream->handle,
                                              parameters.data(), nullptr);
        detail::pending_uploads().erase(stream->handle);
        if (result != 0) throw Error(result, api.describe(kernel.name, result) + " at launch");
        detail::increment(detail::counters().launches);
        if (sync)
        {
            detail::increment(detail::counters().synchronizations);
            const auto synced = api.sync_stream(stream->handle);
            if (synced != 0) throw Error(synced, api.describe("cuStreamSynchronize", synced) + " after " + kernel.name);
        }
    }

    class Graph
    {
        Device device_;
        detail::CUcontext context_;
        detail::CUgraphExec handle_ = nullptr;

        Graph(Device d, detail::CUcontext context, detail::CUgraphExec handle) : device_(d), context_(context), handle_(handle) {}
        friend Graph capture(const Stream &s, const std::function<void()> &work);

        void reset() noexcept
        {
            if (!handle_ || detail::shutting_down()) return;
            try
            {
                detail::ContextGuard context(context_);
                detail::driver().destroy_graph_exec(handle_);
            }
            catch (const Error &) {}
        }

    public:
        Graph(const Graph &) = delete;
        Graph &operator=(const Graph &) = delete;
        Graph(Graph &&other) noexcept
            : device_(other.device_), context_(other.context_), handle_(std::exchange(other.handle_, nullptr)) {}

        Graph &operator=(Graph &&other) noexcept
        {
            if (this != &other)
            {
                reset();
                device_ = other.device_;
                context_ = other.context_;
                handle_ = std::exchange(other.handle_, nullptr);
            }
            return *this;
        }

        ~Graph() { reset(); }

        void replay() const { replay(Stream::current(device_)); }

        void replay(const Stream &s) const
        {
            const auto &stream = detail::require_stream(device_, s);
            detail::ContextGuard context(context_);
            auto &api = detail::driver();
            const bool sync = detail::counters().sync_after_launch.load(std::memory_order_relaxed);
            if (sync) detail::ensure_not_capturing(stream->handle, "debug::set_sync_after_launch");
            api.check(api.launch_graph(handle_, stream->handle), "cuGraphLaunch");
            detail::increment(detail::counters().launches);
            if (sync) detail::sync_stream(stream->handle, "cuStreamSynchronize after CUDA graph");
        }
    };

    inline Graph capture(const Stream &s, const std::function<void()> &work)
    {
        const auto &stream = detail::retain_stream(s);
        if (detail::capture_stream()) throw Error("nested CUDA graph capture");
        detail::ContextGuard context(stream->state.context);
        StreamGuard current(const_cast<Stream &>(s));
        auto &api = detail::driver();
        api.check(api.begin_capture(stream->handle, 1), "cuStreamBeginCapture_v2"); // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
        detail::capture_stream() = stream->handle;
        struct Scope
        {
            detail::Driver &api;
            detail::CUstream stream;
            detail::CUgraph graph = nullptr;
            bool active = true;

            ~Scope()
            {
                if (active) api.end_capture(stream, &graph);
                if (graph) api.destroy_graph(graph);
                detail::capture_stream() = nullptr;
            }
        } scope{api, stream->handle};

        work();
        const auto end = api.end_capture(stream->handle, &scope.graph);
        scope.active = false;
        api.check(end, "cuStreamEndCapture");
        detail::CUgraphExec executable = nullptr;
        api.check(api.create_graph_exec(&executable, scope.graph, 0), "cuGraphInstantiateWithFlags");
        return Graph(stream->device, stream->state.context, executable);
    }

    namespace detail
    {
        inline Library open_nvrtc()
        {
#if defined(_WIN32)
            wchar_t toolkit[32768];
            const auto length = GetEnvironmentVariableW(L"CUDA_PATH", toolkit, static_cast<DWORD>(std::size(toolkit)));
            if (length > 0 && length < std::size(toolkit))
            {
                const auto bin = std::filesystem::path(toolkit) / L"bin";
                std::vector<std::filesystem::path> paths;
                std::error_code error;
                for (std::filesystem::directory_iterator it(bin, error), end; !error && it != end; it.increment(error))
                {
                    const auto name = it->path().filename().wstring();
                    if (name.compare(0, 8, L"nvrtc64_") == 0 && name.size() >= 6 &&
                        name.compare(name.size() - 6, 6, L"_0.dll") == 0)
                        paths.push_back(it->path());
                }
                std::sort(paths.rbegin(), paths.rend());
                for (const auto &path : paths)
                    if (auto library = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) return library;
            }
            for (const char *name : {"nvrtc64_120_0.dll", "nvrtc64_130_0.dll"})
                if (auto library = open_library(name)) return library;
#else
            for (const char *name : {"libnvrtc.so.12", "libnvrtc.so.13"})
            {
                if (const char *toolkit = std::getenv("CUDA_PATH"))
                    for (const char *dir : {"lib64", "lib"})
                        if (auto library = open_library((std::filesystem::path(toolkit) / dir / name).c_str())) return library;
                if (auto library = open_library(name)) return library;
            }
#endif
            return nullptr;
        }

        struct Nvrtc
        {
            using Program = struct NvrtcProgram *;
            int (*create)(Program *, const char *, const char *, int, const char *const *, const char *const *) = nullptr;
            int (*destroy)(Program *) = nullptr;
            int (*compile)(Program, int, const char *const *) = nullptr;
            int (*log_size)(Program, std::size_t *) = nullptr;
            int (*log)(Program, char *) = nullptr;
            int (*ptx_size)(Program, std::size_t *) = nullptr;
            int (*ptx)(Program, char *) = nullptr;
            const char *(*message)(int) = nullptr;

            Nvrtc()
            {
                if (const auto library = open_nvrtc())
                {
                    create = load_symbol<decltype(create)>(library, "nvrtcCreateProgram");
                    destroy = load_symbol<decltype(destroy)>(library, "nvrtcDestroyProgram");
                    compile = load_symbol<decltype(compile)>(library, "nvrtcCompileProgram");
                    log_size = load_symbol<decltype(log_size)>(library, "nvrtcGetProgramLogSize");
                    log = load_symbol<decltype(log)>(library, "nvrtcGetProgramLog");
                    ptx_size = load_symbol<decltype(ptx_size)>(library, "nvrtcGetPTXSize");
                    ptx = load_symbol<decltype(ptx)>(library, "nvrtcGetPTX");
                    message = load_symbol<decltype(message)>(library, "nvrtcGetErrorString");
                }
            }

            bool ready() const { return create && destroy && compile && log_size && log && ptx_size && ptx && message; }

            void check(int status, const char *call) const
            {
                if (status != 0) throw Error(status, std::string(call) + ": " + message(status));
            }

            std::string text(Program program, int (*count)(Program, std::size_t *), int (*read)(Program, char *), const char *call) const
            {
                std::size_t size = 0;
                check(count(program, &size), call);
                std::string result(size, '\0');
                if (size != 0)
                {
                    check(read(program, result.data()), call);
                    if (result.back() == '\0') result.pop_back();
                }
                return result;
            }
        };

        inline const Nvrtc &nvrtc()
        {
            static const Nvrtc api;
            return api;
        }
    }

    inline bool nvrtc_available() { return detail::nvrtc().ready(); }

    inline Module compile(const std::string &source, const std::vector<std::string> &options = {}, Device d = device())
    {
        (void)detail::find_device(d);
        const auto &api = detail::nvrtc();
        if (!api.ready()) throw Error("NVRTC could not be loaded. Set CUDA_PATH to the CUDA toolkit");
        struct Program
        {
            const detail::Nvrtc &api;
            detail::Nvrtc::Program handle = nullptr;
            ~Program() { if (handle) api.destroy(&handle); }
        } program{api};
        api.check(api.create(&program.handle, source.c_str(), "user_kernel.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
        if (options.size() > static_cast<std::size_t>((std::numeric_limits<int>::max)()) - 2)
            throw std::invalid_argument("Too many NVRTC options");
        std::vector<const char *> flags;
        flags.reserve(options.size() + 2);
        flags.push_back("--gpu-architecture=compute_75");
        flags.push_back("--std=c++17");
        for (const auto &flag : options) flags.push_back(flag.c_str());
        const auto result = api.compile(program.handle, static_cast<int>(flags.size()), flags.data());
        if (result != 0)
            throw Error(result, std::string("nvrtcCompileProgram: ") + api.message(result) + "\n" +
                                api.text(program.handle, api.log_size, api.log, "nvrtcGetProgramLog"));
        return Module::from_ptx(api.text(program.handle, api.ptx_size, api.ptx, "nvrtcGetPTX"), d);
    }
}

namespace nn::backend::cuda
{
    using MatrixView = nn::backend::cpu::MatrixView;
    using nn::cuda::Stream;

    struct Layout
    {
        unsigned rank = 0, reserved = 0;
        long long size[8]{}, stride[8]{};
    };
    static_assert(sizeof(Layout) == 136, "CUDA layout ABI");
    static_assert(sizeof(MatrixView) == 24, "CUDA matrix ABI");

    inline Layout layout_of(const std::vector<std::size_t> &shape, const std::vector<std::ptrdiff_t> &strides)
    {
        if (shape.size() > 8)
            throw std::invalid_argument("CUDA tensors support up to 8 axes");
        if (shape.size() != strides.size())
            throw std::invalid_argument("CUDA tensor shape and strides must have the same rank");
        Layout result;
        result.rank = static_cast<unsigned>(shape.size());
        for (unsigned i = 0; i < result.rank; ++i)
        {
            if (shape[i] > static_cast<std::size_t>(std::numeric_limits<long long>::max()))
                throw std::overflow_error("CUDA tensor extent is too large");
            result.size[i] = static_cast<long long>(shape[i]);
            result.stride[i] = static_cast<long long>(strides[i]);
        }
        return result;
    }

    namespace raw_detail
    {
        using nn::cuda::Buffer;
        using nn::cuda::Error;
        using nn::cuda::detail::KernelRef;
        constexpr unsigned block = 256;

        inline std::size_t numel(const Layout &layout)
        {
            if (layout.rank > 8)
                throw std::invalid_argument("CUDA tensors support up to 8 axes");
            for (unsigned i = 0; i < layout.rank; ++i)
            {
                if (layout.size[i] < 0)
                    throw std::invalid_argument("CUDA tensor extents cannot be negative");
                if (layout.size[i] == 0)
                    return 0;
            }
            std::size_t n = 1;
            for (unsigned i = 0; i < layout.rank; ++i)
            {
                const auto width = static_cast<std::size_t>(layout.size[i]);
                if (n > std::numeric_limits<std::size_t>::max() / width)
                    throw std::overflow_error("CUDA tensor element count overflow");
                n *= width;
            }
            return n;
        }

        inline bool is_contiguous(const Layout &layout)
        {
            std::size_t stride = 1;
            for (unsigned i = layout.rank; i-- > 0;)
            {
                if (layout.size[i] > 1 && (layout.stride[i] < 0 || stride != static_cast<std::size_t>(layout.stride[i])))
                    return false;
                stride *= static_cast<std::size_t>(layout.size[i]);
            }
            return true;
        }

        inline bool is_broadcast(const Layout &layout)
        {
            for (unsigned i = 0; i < layout.rank; ++i)
                if (layout.size[i] > 1 && layout.stride[i] == 0)
                    return true;
            return false;
        }

        inline std::size_t blocks_needed(std::size_t n, unsigned width) { return n / width + (n % width != 0); }

        inline unsigned units(const Stream &s)
        {
            return static_cast<unsigned>(nn::cuda::detail::find_device(s.device()).properties.multiprocessors);
        }

        template <typename... Args>
        void linear(const KernelRef &k, std::size_t n, const Stream &s, const Args &...args)
        {
            if (n != 0)
            {
                const auto grid = static_cast<unsigned>(std::min<std::size_t>(blocks_needed(n, block), 8u * units(s)));
                nn::cuda::launch(k.get(s.device()), {grid}, {block}, 0, s, args...);
            }
        }

        inline void zero_words(void *ptr, std::size_t words, const Stream &s)
        {
            namespace runtime = nn::cuda::detail;
            auto &driver = runtime::driver();
            using Memset = int (*)(runtime::CUdeviceptr, unsigned, std::size_t, runtime::CUstream);
            static const auto memset = runtime::load_symbol<Memset>(driver.library, "cuMemsetD32Async");
            if (!memset)
                throw Error("CUDA driver is missing cuMemsetD32Async");
            runtime::ContextGuard context(s.device());
            driver.check(memset(reinterpret_cast<runtime::CUdeviceptr>(ptr), 0, words,
                                static_cast<runtime::CUstream>(s.handle())), "cuMemsetD32Async");
        }

        inline void sum_partials(const double *input, std::size_t count, double *result, const Stream &s)
        {
            static const KernelRef k{"reduce", "nn_sum_partials_f64"};
            nn::cuda::launch(k.get(s.device()), {1}, {1}, 0, s, input, count, result);
        }
    }

    inline void fill(float *y, float value, std::size_t n, const Stream &s = Stream::current())
    {
        static const raw_detail::KernelRef k{"runtime", "nn_fill_f32"};
        raw_detail::linear(k, n, s, y, value, n);
    }

    inline void axpy(float alpha, const float *x, float *y, std::size_t n, const Stream &s = Stream::current())
    {
        static const raw_detail::KernelRef k{"elementwise", "nn_axpy_f32"};
        raw_detail::linear(k, n, s, alpha, x, y, n);
    }

    inline void scale(float alpha, float *y, std::size_t n, const Stream &s = Stream::current())
    {
        static const raw_detail::KernelRef k{"elementwise", "nn_scale_f32"};
        raw_detail::linear(k, n, s, alpha, y, n);
    }

    inline void copy_strided(const Layout &dl, float *d, const Layout &sl, const float *src, const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(dl);
        if (n != raw_detail::numel(sl))
            throw std::invalid_argument("CUDA copy_strided element counts must match");
        if (n == 0)
            return;
        if (raw_detail::is_contiguous(dl) && raw_detail::is_contiguous(sl))
        {
            static const raw_detail::KernelRef k{"elementwise", "nn_copy_f32"};
            raw_detail::linear(k, n, s, d, src, n);
        }
        else if (raw_detail::is_broadcast(dl))
        {
            static const raw_detail::KernelRef k{"elementwise", "nn_write_broadcast_f32"};
            nn::cuda::launch(k.get(s.device()), {1}, {1}, 0, s, dl, d, sl, src, n, 0u);
        }
        else
        {
            static const raw_detail::KernelRef k{"elementwise", "nn_copy_strided_f32"};
            raw_detail::linear(k, n, s, dl, d, sl, src, n);
        }
    }

    inline void fill_strided(const Layout &layout, float *out, float value, const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(layout);
        if (n == 0)
            return;
        if (raw_detail::is_contiguous(layout))
            return fill(out, value, n, s);
        Layout unique = layout;
        for (unsigned i = 0; i < unique.rank; ++i)
            if (unique.stride[i] == 0)
                unique.size[i] = 1;
        const auto count = raw_detail::numel(unique);
        static const raw_detail::KernelRef k{"elementwise", "nn_fill_strided_f32"};
        raw_detail::linear(k, count, s, unique, out, value, count);
    }

    inline void binary(BinaryOp op, const Layout &al, const float *a, const Layout &bl, const float *b,
                       float *out, const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(al);
        if (n == 0)
            return;
        if (raw_detail::is_contiguous(al) && raw_detail::is_contiguous(bl))
        {
            static const raw_detail::KernelRef k{"elementwise", "nn_binary_contig_f32"};
            raw_detail::linear(k, n, s, static_cast<unsigned>(op), a, b, out, n);
        }
        else
        {
            static const raw_detail::KernelRef k{"elementwise", "nn_binary_f32"};
            raw_detail::linear(k, n, s, static_cast<unsigned>(op), al, a, bl, b, out, n);
        }
    }

    inline void unary(UnaryOp op, const Layout &xl, const float *x, float *out, float p0, float p1,
                      const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(xl);
        static const raw_detail::KernelRef k{"elementwise", "nn_unary_f32"};
        raw_detail::linear(k, n, s, static_cast<unsigned>(op), xl, x, out, p0, p1, n);
    }

    inline void unary_backward(UnaryOp op, const Layout &xl, const float *x, const Layout &yl, const float *y,
                               const Layout &gl, const float *g, float *gx, float p0, float p1,
                               const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(xl);
        static const raw_detail::KernelRef k{"elementwise", "nn_unary_backward_f32"};
        raw_detail::linear(k, n, s, static_cast<unsigned>(op), xl, x, yl, y, gl, g, gx, p0, p1, n);
    }

    inline void sum_to(const Layout &gl, const float *g, const Layout &ol, float *out, const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(ol);
        if (n == 0)
            return;
        const auto source = raw_detail::numel(gl);
        if (source == n)
            return copy_strided(ol, out, gl, g, s);
        if (source == 0)
            return fill_strided(ol, out, 0.0f, s);
        static const raw_detail::KernelRef k{"elementwise", "nn_sum_to_f32"};
        raw_detail::linear(k, n, s, gl, g, ol, out, n);
    }

    inline void add_into(const Layout &dl, float *dst, const Layout &sl, const float *src,
                         const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(dl);
        if (n == 0)
            return;
        if (raw_detail::is_broadcast(dl))
        {
            static const raw_detail::KernelRef k{"elementwise", "nn_write_broadcast_f32"};
            nn::cuda::launch(k.get(s.device()), {1}, {1}, 0, s, dl, dst, sl, src, n, 1u);
        }
        else
        {
            static const raw_detail::KernelRef k{"elementwise", "nn_add_into_f32"};
            raw_detail::linear(k, n, s, dl, dst, sl, src, n);
        }
    }

    inline void masked_fill(const Layout &xl, const float *x, const Layout &ml, const float *mask,
                            float value, float *out, const Stream &s = Stream::current())
    {
        const auto n = raw_detail::numel(xl);
        static const raw_detail::KernelRef k{"elementwise", "nn_masked_fill_f32"};
        raw_detail::linear(k, n, s, xl, x, ml, mask, value, out, n);
    }

    inline void dot_device(const float *a, const float *b, std::size_t n, double *result, const Stream &s = Stream::current())
    {
        if (n == 0)
            return raw_detail::zero_words(result, 2, s);
        const unsigned grid = 2 * raw_detail::units(s);
        raw_detail::Buffer partials(2 * grid, s);
        auto *data = reinterpret_cast<double *>(partials.data());
        static const raw_detail::KernelRef k{"reduce", "nn_dot_partials_f32"};
        nn::cuda::launch(k.get(s.device()), {grid}, {raw_detail::block}, 0, s, a, b, n, data);
        raw_detail::sum_partials(data, grid, result, s);
    }

    inline double dot(const float *a, const float *b, std::size_t n, const Stream &s = Stream::current())
    {
        if (n == 0)
            return 0.0;
        raw_detail::Buffer output(2, s);
        dot_device(a, b, n, reinterpret_cast<double *>(output.data()), s);
        double result = 0.0;
        nn::cuda::detail::copy_to_host(&result, reinterpret_cast<unsigned long long>(output.data()), sizeof(result), s, false);
        return result;
    }

    inline void sum_device(const double *x, std::size_t n, double *result, const Stream &s = Stream::current())
    {
        if (n == 0)
            return raw_detail::zero_words(result, 2, s);
        const unsigned grid = 2 * raw_detail::units(s);
        raw_detail::Buffer partials(2 * grid, s);
        auto *data = reinterpret_cast<double *>(partials.data());
        static const raw_detail::KernelRef k{"reduce", "nn_sum_f64"};
        nn::cuda::launch(k.get(s.device()), {grid}, {raw_detail::block}, 0, s, x, n, data);
        raw_detail::sum_partials(data, grid, result, s);
    }

    enum class Gemm { automatic, builtin, cublas };

    namespace raw_detail
    {
        namespace runtime = nn::cuda::detail;

        inline std::atomic<Gemm> selected_gemm{Gemm::automatic};
        inline std::atomic<bool> tf32_enabled{false};
        inline thread_local Gemm executed_gemm = Gemm::builtin;

        struct Blas
        {
            using Handle = void *;
            int (*create)(Handle *) = nullptr;
            int (*destroy)(Handle) = nullptr;
            int (*set_stream)(Handle, void *) = nullptr;
            int (*set_workspace)(Handle, void *, std::size_t) = nullptr;
            int (*set_math)(Handle, int) = nullptr;
            int (*sgemm)(Handle, int, int, int, int, int, const float *, const float *, int,
                         const float *, int, const float *, float *, int) = nullptr;
            int (*sgemm_batched)(Handle, int, int, int, int, int, const float *, const float *, int, long long,
                                 const float *, int, long long, const float *, float *, int, long long, int) = nullptr;
            const char *(*status_string)(int) = nullptr;

            explicit Blas(runtime::Library library)
            {
                if (!library)
                    return;
                create = runtime::load_symbol<decltype(create)>(library, "cublasCreate_v2");
                destroy = runtime::load_symbol<decltype(destroy)>(library, "cublasDestroy_v2");
                set_stream = runtime::load_symbol<decltype(set_stream)>(library, "cublasSetStream_v2");
                set_workspace = runtime::load_symbol<decltype(set_workspace)>(library, "cublasSetWorkspace_v2");
                set_math = runtime::load_symbol<decltype(set_math)>(library, "cublasSetMathMode");
                sgemm = runtime::load_symbol<decltype(sgemm)>(library, "cublasSgemm_v2");
                sgemm_batched = runtime::load_symbol<decltype(sgemm_batched)>(library, "cublasSgemmStridedBatched");
                status_string = runtime::load_symbol<decltype(status_string)>(library, "cublasGetStatusString");
            }

            bool usable() const { return create && destroy && set_stream && set_workspace && set_math && sgemm && sgemm_batched; }

            void check(int code, const char *operation) const
            {
                if (code == 0)
                    return;
                const char *message = status_string ? status_string(code) : nullptr;
                throw Error(std::string(operation) + ": " + (message ? std::string(message) : std::to_string(code)));
            }
        };

        inline runtime::Library open_blas()
        {
#if defined(_WIN32)
            const char *const names[] = {"cublas64_13.dll", "cublas64_12.dll"};
#else
            const char *const names[] = {"libcublas.so.13", "libcublas.so.12"};
#endif
            for (const char *name : names)
                if (auto library = runtime::open_library(name))
                    return library;
#if defined(_WIN32)
            char path[32768];
            const auto length = GetEnvironmentVariableA("CUDA_PATH", path, static_cast<DWORD>(sizeof(path)));
            if (length == 0 || length >= sizeof(path))
                return nullptr;
#else
            const char *path = std::getenv("CUDA_PATH");
            if (!path || !*path)
                return nullptr;
#endif
            for (const char *name : names)
            {
#if defined(_WIN32)
                const std::string file = std::string(path) + "\\bin\\" + name;
                if (auto library = LoadLibraryExA(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH))
                    return library;
#else
                for (const char *subdir : {"/lib64/", "/bin/"})
                {
                    const std::string file = std::string(path) + subdir + name;
                    if (auto library = runtime::open_library(file.c_str()))
                        return library;
                }
#endif
            }
            return nullptr;
        }

        inline const Blas &blas() { static const Blas api(open_blas()); return api; }

        class BlasDevice
        {
            Device device_;
            Blas::Handle handle_ = nullptr;
            std::map<void *, Buffer> workspaces_;

        public:
            explicit BlasDevice(Device device) : device_(device) { blas().check(blas().create(&handle_), "cublasCreate"); }
            BlasDevice(const BlasDevice &) = delete;
            BlasDevice &operator=(const BlasDevice &) = delete;
            ~BlasDevice()
            {
                if (runtime::shutting_down())
                    return;
                try
                {
                    runtime::ContextGuard guard(device_);
                    blas().destroy(handle_);
                }
                catch (const Error &) {}
            }

            Blas::Handle configure(const Stream &s)
            {
                const Blas &api = blas();
                void *stream = s.handle();
                // A stream switch resets the workspace in cuBLAS. Separate
                // workspaces keep simultaneous streams from sharing scratch data.
                auto slot = workspaces_.find(stream);
                if (slot == workspaces_.end())
                    slot = workspaces_.try_emplace(stream, 1u << 20, s).first;
                api.check(api.set_stream(handle_, stream), "cublasSetStream");
                api.check(api.set_workspace(handle_, slot->second.data(), slot->second.size() * sizeof(float)), "cublasSetWorkspace");
                api.check(api.set_math(handle_, tf32_enabled.load(std::memory_order_relaxed) ? 3 : 0), "cublasSetMathMode");
                return handle_;
            }
        };

        inline BlasDevice &blas_device(Device device)
        {
            using Devices = std::map<int, BlasDevice>;
            NN_THREAD_LOCAL(Devices, devices);
            return devices.try_emplace(device.index, device).first->second;
        }

        struct BlasLayout { int operation; int stride; };

        inline BlasLayout blas_layout(MatrixView view, std::size_t rows, std::size_t cols)
        {
            constexpr int max_size = std::numeric_limits<int>::max();
            if (view.col_stride == 1 && view.row_stride >= static_cast<std::ptrdiff_t>(cols) && view.row_stride <= max_size)
                return {0, static_cast<int>(view.row_stride)};
            if (view.row_stride == 1 && view.col_stride >= static_cast<std::ptrdiff_t>(rows) && view.col_stride <= max_size)
                return {1, static_cast<int>(view.col_stride)};
            return {0, 0};
        }
    }

    inline bool cublas_available() { return raw_detail::blas().usable(); }

    inline void set_gemm(Gemm g)
    {
        if (g == Gemm::cublas && !cublas_available())
            throw nn::cuda::Error("cuBLAS not found under CUDA_PATH");
        raw_detail::selected_gemm.store(g, std::memory_order_relaxed);
    }

    inline Gemm gemm_backend() { return raw_detail::selected_gemm.load(std::memory_order_relaxed); }
    inline void set_tf32(bool on) { raw_detail::tf32_enabled.store(on, std::memory_order_relaxed); }
    inline bool tf32() { return raw_detail::tf32_enabled.load(std::memory_order_relaxed); }

    namespace debug
    {
        inline Gemm last_gemm() { return raw_detail::executed_gemm; }
    }

    namespace raw_detail
    {
        inline void gemm_dispatch(std::size_t batch, std::size_t m, std::size_t n, std::size_t k,
                                  MatrixView a, std::ptrdiff_t stride_a, MatrixView b, std::ptrdiff_t stride_b,
                                  float *c, std::size_t ldc, std::ptrdiff_t stride_c, float beta, const Stream &s, Gemm choice);
    }

    inline void raw_detail::gemm_dispatch(std::size_t batch, std::size_t m, std::size_t n, std::size_t k,
                                          MatrixView a, std::ptrdiff_t stride_a, MatrixView b, std::ptrdiff_t stride_b,
                                          float *c, std::size_t ldc, std::ptrdiff_t stride_c, float beta, const Stream &s, Gemm choice)
    {
        if (batch == 0 || m == 0 || n == 0)
            return;

        constexpr auto max_size = static_cast<std::size_t>(std::numeric_limits<int>::max());
        if (choice != Gemm::builtin && k != 0 && m <= max_size && n <= max_size && k <= max_size &&
            ldc >= n && ldc <= max_size && batch <= max_size &&
            (batch == 1 || (stride_a >= 0 && stride_b >= 0 && stride_c > 0)))
        {
            const auto al = raw_detail::blas_layout(a, m, k), bl = raw_detail::blas_layout(b, k, n);
            if (al.stride && bl.stride && cublas_available())
            {
                nn::cuda::detail::ContextGuard context(s.device());
                const auto native_stream = static_cast<raw_detail::runtime::CUstream>(s.handle());
                const bool sync = raw_detail::runtime::counters().sync_after_launch.load(std::memory_order_relaxed);
                if (sync)
                    raw_detail::runtime::ensure_not_capturing(native_stream, "debug::set_sync_after_launch");
                const auto &api = raw_detail::blas();
                const auto handle = raw_detail::blas_device(s.device()).configure(s);
                const auto rows = static_cast<int>(n), cols = static_cast<int>(m), common = static_cast<int>(k);
                const auto ld = static_cast<int>(ldc);
                constexpr float alpha = 1.0f;
                if (batch == 1)
                    api.check(api.sgemm(handle, bl.operation, al.operation, rows, cols, common, &alpha,
                                        b.data, bl.stride, a.data, al.stride, &beta, c, ld), "cublasSgemm");
                else
                    api.check(api.sgemm_batched(handle, bl.operation, al.operation, rows, cols, common, &alpha,
                                                b.data, bl.stride, stride_b, a.data, al.stride, stride_a,
                                                &beta, c, ld, stride_c, static_cast<int>(batch)), "cublasSgemmStridedBatched");
                raw_detail::runtime::pending_uploads().erase(native_stream);
                raw_detail::runtime::increment(raw_detail::runtime::counters().launches);
                if (sync)
                    raw_detail::runtime::sync_stream(native_stream, "after cublasSgemm");
                raw_detail::executed_gemm = Gemm::cublas;
                return;
            }
        }

        const auto large_x = raw_detail::blocks_needed(n, 128), large_y = raw_detail::blocks_needed(m, 128);
        const auto occupied = 2 * raw_detail::units(s);
        const bool small = large_x < occupied && large_y < occupied && batch < occupied && large_x * large_y * batch < occupied;
        const unsigned tile = small ? 64u : 128u;
        const auto x = static_cast<unsigned>(std::min<std::size_t>(raw_detail::blocks_needed(n, tile), 0x7fffffffu));
        const auto y = static_cast<unsigned>(std::min<std::size_t>(raw_detail::blocks_needed(m, tile), 65535u));
        const auto z = static_cast<unsigned>(std::min<std::size_t>(batch, 65535u));
        const bool packed = k != 0 && m % tile == 0 && n % tile == 0 && k % 8 == 0 &&
                            a.col_stride == 1 && b.col_stride == 1 && a.row_stride > 0 && b.row_stride > 0 &&
                            a.row_stride % 4 == 0 && b.row_stride % 4 == 0 && stride_a % 4 == 0 && stride_b % 4 == 0 &&
                            reinterpret_cast<std::uintptr_t>(a.data) % 16 == 0 && reinterpret_cast<std::uintptr_t>(b.data) % 16 == 0;
        static const raw_detail::KernelRef large{"gemm", "nn_gemm_128_f32"}, compact{"gemm", "nn_gemm_64_f32"};
        static const raw_detail::KernelRef packed_large{"gemm", "nn_gemm_packed_128_f32"}, packed_compact{"gemm", "nn_gemm_packed_64_f32"};
        const auto &kernel = packed ? (small ? packed_compact : packed_large) : (small ? compact : large);
        nn::cuda::launch(kernel.get(s.device()), {x, y, z}, {256}, 0, s, batch, m, n, k,
                         a, stride_a, b, stride_b, c, ldc, stride_c, beta);
        raw_detail::executed_gemm = Gemm::builtin;
    }

    inline void gemm_batched(std::size_t batch, std::size_t m, std::size_t n, std::size_t k,
                             MatrixView a, std::ptrdiff_t stride_a, MatrixView b, std::ptrdiff_t stride_b,
                             float *c, std::size_t ldc, std::ptrdiff_t stride_c, float beta = 0.0f,
                             const Stream &s = Stream::current())
    {
        raw_detail::gemm_dispatch(batch, m, n, k, a, stride_a, b, stride_b, c, ldc, stride_c, beta, s, gemm_backend());
    }

    inline void gemm(std::size_t m, std::size_t n, std::size_t k, MatrixView a, MatrixView b, float *c,
                     std::size_t ldc, float beta = 0.0f, const Stream &s = Stream::current())
    {
        gemm_batched(1, m, n, k, a, 0, b, 0, c, ldc, 0, beta, s);
    }

    inline void gemv(std::size_t rows, std::size_t cols, const float *w, std::size_t ldw, const float *x,
                     float *y, const float *bias = nullptr, std::size_t bias_stride = 1, const Stream &s = Stream::current())
    {
        if (rows == 0)
            return;
        constexpr unsigned rows_per_block = raw_detail::block / 32;
        auto grid = static_cast<unsigned>(std::min<std::size_t>(raw_detail::blocks_needed(rows, rows_per_block), 8u * raw_detail::units(s)));
        static const raw_detail::KernelRef kernel{"gemm", "nn_gemv_f32"};
        nn::cuda::launch(kernel.get(s.device()), {grid}, {raw_detail::block}, 0, s, rows, cols, w, ldw, x, y, bias, bias_stride);
    }

    namespace raw_detail
    {
        struct ActivationParams
        {
            float inline_values[8]{};
            const float *values = nullptr;
            unsigned count = 0, reserved = 0;
        };
        static_assert(sizeof(ActivationParams) == 48, "activation parameter ABI");

        inline ActivationParams activation_params(const float *p, std::size_t np, const Stream &s, bool on_device)
        {
            if (np > activations::unlimited || (np != 0 && !p))
                throw std::invalid_argument("Invalid CUDA activation parameters");
            ActivationParams result;
            result.count = static_cast<unsigned>(np);
            if (on_device)
                result.values = p;
            else if (np > 8)
                result.values = reinterpret_cast<const float *>(runtime::upload_small(p, np * sizeof(float), s));
            else if (np != 0)
                std::copy_n(p, np, result.inline_values);
            return result;
        }

        inline void act_forward(unsigned id, const float *x, float *y, std::size_t n, const float *p,
                                std::size_t np, bool device, const Stream &s)
        {
            if (n == 0)
                return;
            if (activations::info(id).layer)
                throw std::invalid_argument("Activation is not a scalar activation");
            static const KernelRef kernel{"activations", "nn_activation_forward_f32"};
            linear(kernel, n, s, id, x, y, n, activation_params(p, np, s, device));
        }

        inline void act_backward(unsigned id, const float *x, const float *y, const float *gy, float *gx,
                                 std::size_t n, const float *p, std::size_t np, bool device, const Stream &s)
        {
            if (n == 0)
                return;
            if (activations::info(id).layer)
                throw std::invalid_argument("Activation is not a scalar activation");
            static const KernelRef kernel{"activations", "nn_activation_backward_f32"};
            linear(kernel, n, s, id, x, y, gy, gx, n, activation_params(p, np, s, device));
        }
    }

    inline void activation_forward(unsigned id, const float *x, float *y, std::size_t n, const float *p, std::size_t np,
                                   const Stream &s = Stream::current())
    {
        raw_detail::act_forward(id, x, y, n, p, np, false, s);
    }

    inline void activation_forward_device(unsigned id, const float *x, float *y, std::size_t n, const float *p,
                                          std::size_t np, const Stream &s = Stream::current())
    {
        raw_detail::act_forward(id, x, y, n, p, np, true, s);
    }

    inline void activation_backward(unsigned id, const float *x, const float *y, const float *gy, float *gx,
                                    std::size_t n, const float *p, std::size_t np, const Stream &s = Stream::current())
    {
        raw_detail::act_backward(id, x, y, gy, gx, n, p, np, false, s);
    }

    inline void activation_backward_device(unsigned id, const float *x, const float *y, const float *gy, float *gx,
                                           std::size_t n, const float *p, std::size_t np, const Stream &s = Stream::current())
    {
        raw_detail::act_backward(id, x, y, gy, gx, n, p, np, true, s);
    }

    inline void activation_parameter_backward(unsigned id, const float *x, const float *y, const float *gy, std::size_t n,
                                              const float *p, std::size_t np, double *gp, const Stream &s = Stream::current())
    {
        const auto trainable = static_cast<unsigned>(std::min<std::size_t>(activations::info(id).trainable, np));
        if (n == 0 || trainable == 0)
            return;
        static const raw_detail::KernelRef kernel{"activations", "nn_activation_parameter_backward_f64"};
        nn::cuda::launch(kernel.get(s.device()), {trainable}, {raw_detail::block}, 0, s, id, x, y, gy, n,
                         raw_detail::activation_params(p, np, s, false), gp, trainable);
    }

    inline void activation_parameter_backward_device(unsigned id, const float *x, const float *y, const float *gy,
                                                     std::size_t n, const float *p, std::size_t np, float *gp,
                                                     const Stream &s = Stream::current())
    {
        if (np == 0)
            return;
        if (n == 0)
            return raw_detail::zero_words(gp, np, s);
        const auto params = raw_detail::activation_params(p, np, s, true);
        static const raw_detail::KernelRef kernel{"activations", "nn_activation_parameter_backward_f32"};
        nn::cuda::launch(kernel.get(s.device()), {params.count}, {raw_detail::block}, 0, s, id, x, y, gy, n, params, gp);
    }

    inline void step_forward(const float *x, float *y, std::size_t n, float threshold, bool sign,
                             const Stream &s = Stream::current())
    {
        static const raw_detail::KernelRef kernel{"activations", "nn_step_forward_f32"};
        raw_detail::linear(kernel, n, s, x, y, n, threshold, static_cast<unsigned>(sign));
    }

    inline void step_backward(const float *x, const float *g, float *gx, std::size_t n, float threshold,
                              unsigned surrogate, float k, bool sign, const Stream &s = Stream::current())
    {
        static const raw_detail::KernelRef kernel{"activations", "nn_step_backward_f32"};
        raw_detail::linear(kernel, n, s, x, g, gx, n, threshold, surrogate, k, static_cast<unsigned>(sign));
    }

    inline void layer_activation_forward(unsigned id, const float *x, float *y, std::size_t rows, std::size_t n,
                                         const Stream &s = Stream::current())
    {
        if (n == 0 || rows == 0)
            return;
        if (!activations::info(id).layer)
            throw std::invalid_argument("Activation is not a layer activation");
        const auto grid = static_cast<unsigned>(std::min<std::size_t>(rows, 8u * raw_detail::units(s)));
        static const raw_detail::KernelRef kernel{"activations", "nn_layer_activation_forward_f32"};
        nn::cuda::launch(kernel.get(s.device()), {grid}, {raw_detail::block}, 0, s, id, x, y, rows, n);
    }

    inline void layer_activation_backward(unsigned id, const float *y, float *g, std::size_t rows, std::size_t n,
                                          const Stream &s = Stream::current())
    {
        if (n == 0 || rows == 0)
            return;
        if (!activations::info(id).layer)
            throw std::invalid_argument("Activation is not a layer activation");
        const auto grid = static_cast<unsigned>(std::min<std::size_t>(rows, 8u * raw_detail::units(s)));
        static const raw_detail::KernelRef kernel{"activations", "nn_layer_activation_backward_f32"};
        nn::cuda::launch(kernel.get(s.device()), {grid}, {raw_detail::block}, 0, s, id, y, g, rows, n);
    }

    inline void loss_rows(losses::Kind kind, float param, const float *y, const float *t, std::size_t rows, std::size_t n,
                          double *row_loss, float *grad, float grad_scale, const Stream &s = Stream::current())
    {
        if (n == 0 || rows == 0)
            return;
        static const raw_detail::KernelRef kernel{"losses", "nn_loss_rows_f32"};
        raw_detail::linear(kernel, rows, s, static_cast<unsigned>(kind), param, y, t, rows, n, row_loss, grad, grad_scale);
    }

    inline void optimizer_update(const optimizers::Settings &settings, std::uint64_t step, float *w, const float *g,
                                 float *m, float *v, float *extra, std::size_t n, double lr, const Stream &s = Stream::current())
    {
        if (n == 0)
            return;
        struct Optimizer
        {
            unsigned kind, flags;
            double momentum, beta1, beta2, rho, epsilon, weight_decay, c1, c2;
        };
        static_assert(sizeof(Optimizer) == 72, "optimizer ABI");
        const bool bias_correction = settings.kind == optimizers::Kind::adam || settings.kind == optimizers::Kind::adamw;
        const Optimizer parameters{static_cast<unsigned>(settings.kind), (settings.nesterov ? 1u : 0u) | (settings.amsgrad ? 2u : 0u),
                                   settings.momentum, settings.beta1, settings.beta2, settings.rho, settings.epsilon, settings.weight_decay,
                                   bias_correction ? 1.0 - std::pow(settings.beta1, double(step)) : 1.0,
                                   bias_correction ? 1.0 - std::pow(settings.beta2, double(step)) : 1.0};
        static const raw_detail::KernelRef kernel{"optimizers", "nn_optimizer_update_f32"};
        raw_detail::linear(kernel, n, s, parameters, w, g, m, v, extra, n, lr);
    }

    inline void add_penalty(const float *w, float *g, std::size_t n, double l1, double l2, const std::uint8_t *weight_mask,
                            double *penalty, const Stream &s = Stream::current())
    {
        if (n == 0)
        {
            if (penalty)
                raw_detail::zero_words(penalty, 2, s);
            return;
        }
        const unsigned grid = 2 * raw_detail::units(s);
        raw_detail::Buffer scratch(penalty ? 2 * grid : 0, s);
        auto *partials = reinterpret_cast<double *>(scratch.data());
        static const raw_detail::KernelRef kernel{"optimizers", "nn_add_penalty_f32"};
        nn::cuda::launch(kernel.get(s.device()), {grid}, {raw_detail::block}, 0, s, w, g, n, l1, l2, weight_mask, partials);
        if (penalty)
            raw_detail::sum_partials(partials, grid, penalty, s);
    }

    inline void clip_value(float *g, std::size_t n, double limit, const Stream &s = Stream::current())
    {
        static const raw_detail::KernelRef kernel{"optimizers", "nn_clip_value_f32"};
        raw_detail::linear(kernel, n, s, g, n, limit);
    }

    inline void clip_norm(float *g, std::size_t n, double max_norm, const Stream &s = Stream::current())
    {
        if (n == 0)
            return;
        raw_detail::Buffer squared(2, s);
        auto *value = reinterpret_cast<double *>(squared.data());
        dot_device(g, g, n, value, s);
        static const raw_detail::KernelRef kernel{"optimizers", "nn_clip_norm_f32"};
        raw_detail::linear(kernel, n, s, g, n, max_norm, value);
    }

    inline void commit_if_finite(float *dst, const float *src, std::size_t n, int *flag, const Stream &s = Stream::current())
    {
        if (n == 0)
        {
            if (flag)
                raw_detail::zero_words(flag, 1, s);
            return;
        }
        const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(raw_detail::blocks_needed(n, raw_detail::block),
                                                                          2 * raw_detail::units(s)));
        raw_detail::Buffer storage(grid, s);
        auto *partials = reinterpret_cast<unsigned *>(storage.data());
        static const raw_detail::KernelRef scan{"optimizers", "nn_finite_partials_f32"};
        nn::cuda::launch(scan.get(s.device()), {grid}, {raw_detail::block}, 0, s, src, n, partials);
        static const raw_detail::KernelRef commit{"optimizers", "nn_commit_if_finite_f32"};
        raw_detail::linear(commit, n, s, dst, src, n, partials, grid, flag);
    }
}

namespace nn::backend::cuda
{
    namespace tensor_detail
    {
        namespace rt = nn::cuda::detail;
        using Stream = nn::cuda::Stream;
        using Buffer = nn::cuda::Buffer;

        inline Layout layout(const Tensor &t) { return layout_of(t.shape(), t.strides()); }
        inline float *ptr(const Tensor &t) { return t.defined() ? t.device_ptr() : nullptr; }

        template <typename... Args>
        void launch(const rt::KernelRef &kernel, std::size_t n, const Stream &stream, const Args &...args)
        {
            raw_detail::linear(kernel, n, stream, args...);
        }

        struct DeviceIndices final : Indices
        {
            Buffer storage;

            DeviceIndices(std::size_t n, const Stream &stream)
                : storage(n * (sizeof(std::size_t) / sizeof(float)), stream) {}

            std::size_t *data() const { return reinterpret_cast<std::size_t *>(storage.data()); }
        };

        inline void release_storage(float *p, std::size_t count, Device, void *context) noexcept
        {
            std::unique_ptr<rt::StreamLease> stream(static_cast<rt::StreamLease *>(context));
            rt::release(rt::device_address(p), count * sizeof(float), *stream);
        }

        inline void finish_loss(const double *losses, std::size_t rows, double denom, float *out, const Stream &stream)
        {
            static const rt::KernelRef k{"nn_ops", "nn_mean_loss_f32"};
            nn::cuda::launch(k.get(stream.device()), {1}, {256}, 0, stream, losses, out, rows, denom);
        }
    }

    class Kernels final : public nn::backend::Kernels
    {
        using Stream = nn::cuda::Stream;
        using Buffer = nn::cuda::Buffer;
        using KernelRef = nn::cuda::detail::KernelRef;

    public:
        std::shared_ptr<nn::detail::Storage> allocate(Device d, std::size_t count) override
        {
            const auto &stream = Stream::current(d);
            auto token = std::make_unique<tensor_detail::rt::StreamLease>(tensor_detail::rt::retain_stream(stream));
            auto storage = std::make_shared<nn::detail::Storage>(nullptr, count);
            const std::size_t bytes = tensor_detail::rt::buffer_bytes(count);
            storage->data = reinterpret_cast<float *>(tensor_detail::rt::allocate(bytes, stream));
            storage->device = d;
            storage->context = token.release();
            storage->release = tensor_detail::release_storage;
            return storage;
        }

        void copy(const Tensor &dst, const Tensor &src) override
        {
            if (!dst.numel())
                return;
            if (dst.shares_storage(src))
            {
                if (dst.device_ptr() == src.device_ptr() && dst.shape() == src.shape() && dst.strides() == src.strides())
                    return;
                const Tensor temporary = src.detach().clone();
                copy(dst, temporary);
                return;
            }
            copy_strided(tensor_detail::layout(dst), dst.device_ptr(), tensor_detail::layout(src), src.device_ptr(),
                         Stream::current(dst.device()));
        }

        void transfer(const Tensor &dst, const Tensor &src) override
        {
            if (!dst.numel())
                return;
            const std::size_t bytes = tensor_detail::rt::buffer_bytes(dst.numel());
            if (dst.device().is_cpu())
                tensor_detail::rt::copy_to_host(dst.data(), tensor_detail::rt::device_address(src.device_ptr()),
                                                bytes, Stream::current(src.device()));
            else
                tensor_detail::rt::copy_to_device(tensor_detail::rt::device_address(dst.device_ptr()), src.data(),
                                                  bytes, Stream::current(dst.device()));
        }

        void fill(const Tensor &dst, float value) override
        {
            if (!dst.numel())
                return;
            auto layout = tensor_detail::layout(dst);
            for (unsigned axis = 0; axis < layout.rank; ++axis)
                if (!layout.stride[axis])
                    layout.size[axis] = 1;
            fill_strided(layout, dst.device_ptr(), value, Stream::current(dst.device()));
        }

        float item(const Tensor &x) override
        {
            float value;
            tensor_detail::rt::copy_to_host(&value, tensor_detail::rt::device_address(x.device_ptr()),
                                             sizeof(value), Stream::current(x.device()), false);
            return value;
        }

        void upload_small(const Tensor &dst, const float *values) override
        {
            tensor_detail::rt::copy_to_device(tensor_detail::rt::device_address(dst.device_ptr()), values,
                                              tensor_detail::rt::buffer_bytes(dst.numel()), Stream::current(dst.device()), false);
        }

        void binary(BinaryOp op, const Tensor &a, const Tensor &b, const Tensor &out) override
        {
            cuda::binary(op, tensor_detail::layout(a), a.device_ptr(), tensor_detail::layout(b), b.device_ptr(),
                         out.device_ptr(), Stream::current(out.device()));
        }

        void unary(UnaryOp op, const Tensor &x, const Tensor &out, float p0, float p1) override
        {
            cuda::unary(op, tensor_detail::layout(x), x.device_ptr(), out.device_ptr(), p0, p1, Stream::current(x.device()));
        }

        void unary_backward(UnaryOp op, const Tensor &x, const Tensor &y, const Tensor &g,
                            const Tensor &gx, float p0, float p1) override
        {
            cuda::unary_backward(op, tensor_detail::layout(x), x.device_ptr(), tensor_detail::layout(y), y.device_ptr(),
                                 tensor_detail::layout(g), g.device_ptr(), gx.device_ptr(), p0, p1, Stream::current(x.device()));
        }

        void sum_to(const Tensor &g, const Tensor &out) override
        {
            cuda::sum_to(tensor_detail::layout(g), g.device_ptr(), tensor_detail::layout(out), out.device_ptr(),
                         Stream::current(g.device()));
        }

        void add_into(const Tensor &dst, const Tensor &src) override
        {
            cuda::add_into(tensor_detail::layout(dst), dst.device_ptr(), tensor_detail::layout(src), src.device_ptr(),
                           Stream::current(dst.device()));
        }

        void masked_fill(const Tensor &x, const Tensor &mask, float value, const Tensor &out) override
        {
            cuda::masked_fill(tensor_detail::layout(x), x.device_ptr(), tensor_detail::layout(mask), mask.device_ptr(),
                              value, out.device_ptr(), Stream::current(out.device()));
        }

        void activation(unsigned id, const Tensor &x, const Tensor &y, const Tensor &p) override
        {
            activation_forward_device(id, x.device_ptr(), y.device_ptr(), x.numel(), p.device_ptr(), p.numel(),
                                      Stream::current(x.device()));
        }

        void activation_backward(unsigned id, const Tensor &x, const Tensor &y, const Tensor &g, const Tensor &gx,
                                 const Tensor &p, const Tensor &gp) override
        {
            const auto &stream = Stream::current(x.device());
            activation_backward_device(id, x.device_ptr(), y.device_ptr(), g.device_ptr(), gx.device_ptr(),
                                       x.numel(), p.device_ptr(), p.numel(), stream);
            if (gp.defined())
                activation_parameter_backward_device(id, x.device_ptr(), y.device_ptr(), g.device_ptr(), x.numel(),
                                                     p.device_ptr(), p.numel(), gp.device_ptr(), stream);
        }

        void step(const Tensor &x, const Tensor &y, float threshold, bool sign) override
        {
            step_forward(x.device_ptr(), y.device_ptr(), x.numel(), threshold, sign, Stream::current(x.device()));
        }

        void step_backward(const Tensor &x, const Tensor &g, const Tensor &gx, float threshold,
                           unsigned surrogate, float k, bool sign) override
        {
            cuda::step_backward(x.device_ptr(), g.device_ptr(), gx.device_ptr(), x.numel(), threshold,
                                surrogate, k, sign, Stream::current(x.device()));
        }

        void layer_activation(unsigned id, const Tensor &x, const Tensor &y) override
        {
            const auto n = x.size(-1);
            if (n)
                layer_activation_forward(id, x.device_ptr(), y.device_ptr(), x.numel() / n, n, Stream::current(x.device()));
        }

        void layer_activation_backward(unsigned id, const Tensor &y, const Tensor &gx) override
        {
            const auto n = y.size(-1);
            if (n)
                cuda::layer_activation_backward(id, y.device_ptr(), gx.device_ptr(), y.numel() / n, n, Stream::current(y.device()));
        }

        void sum_axis(const Tensor &x, std::size_t outer, std::size_t n, std::size_t inner, const Tensor &out) override
        {
            const auto &stream = Stream::current(x.device());
            if (outer == 1 && inner == 1)
            {
                static const KernelRef k{"nn_ops", "nn_sum_all_f32"};
                nn::cuda::launch(k.get(stream.device()), {1}, {256}, 0, stream, x.device_ptr(), out.device_ptr(), n);
                return;
            }
            static const KernelRef k{"nn_ops", "nn_sum_axis_f32"};
            tensor_detail::launch(k, out.numel(), stream, x.device_ptr(), out.device_ptr(), out.numel(), n, inner);
        }

        std::shared_ptr<Indices> max_axis(const Tensor &x, std::size_t outer, std::size_t n,
                                          std::size_t inner, bool minimum, const Tensor &out) override
        {
            const auto &stream = Stream::current(x.device());
            const auto count = outer * inner;
            auto result = std::make_shared<tensor_detail::DeviceIndices>(count, stream);
            static const KernelRef k{"nn_ops", "nn_extreme_f32"};
            tensor_detail::launch(k, count, stream, x.device_ptr(), out.device_ptr(), result->data(), count, n, inner, minimum);
            return result;
        }

        void max_axis_backward(const Indices &arg, const Tensor &g, std::size_t n, std::size_t inner, const Tensor &gx) override
        {
            const auto &indices = static_cast<const tensor_detail::DeviceIndices &>(arg);
            static const KernelRef k{"nn_ops", "nn_extreme_backward_f32"};
            tensor_detail::launch(k, g.numel(), Stream::current(g.device()), indices.data(), g.device_ptr(),
                                  gx.device_ptr(), g.numel(), n, inner);
        }

        std::vector<std::size_t> argmax_rows(const Tensor &x) override
        {
            const auto width = x.size(-1), rows = x.numel() / width;
            const auto &stream = Stream::current(x.device());
            tensor_detail::DeviceIndices indices(rows, stream);
            static const KernelRef k{"nn_ops", "nn_extreme_f32"};
            tensor_detail::launch(k, rows, stream, x.device_ptr(), static_cast<float *>(nullptr),
                                  indices.data(), rows, width, std::size_t{1}, false);
            std::vector<std::size_t> result(rows);
            tensor_detail::rt::copy_to_host(result.data(), tensor_detail::rt::device_address(indices.data()),
                                             rows * sizeof(std::size_t), stream);
            return result;
        }

        void gemm(std::size_t m, std::size_t n, std::size_t k, cpu::MatrixView a, cpu::MatrixView b,
                  float *c, std::size_t ldc, float beta, Device d) override
        {
            cuda::gemm(m, n, k, a, b, c, ldc, beta, Stream::current(d));
        }

        void gather_rows(const Tensor &x, const std::vector<std::size_t> &indices, std::size_t width, const Tensor &out) override
        {
            if (!out.numel())
                return;
            const auto &stream = Stream::current(x.device());
            const auto index_data = tensor_detail::rt::upload_small(indices.data(), indices.size() * sizeof(std::size_t), stream);
            static const KernelRef k{"nn_ops", "nn_gather_rows_f32"};
            tensor_detail::launch(k, out.numel(), stream, x.device_ptr(), index_data, out.device_ptr(), out.numel(), width);
        }

        void scatter_add_rows(const Tensor &dst, const std::vector<std::size_t> &indices,
                              std::size_t width, const Tensor &x) override
        {
            if (!dst.numel())
                return;
            const auto &stream = Stream::current(dst.device());
            const auto rows = dst.numel() / width;
            std::vector<std::size_t> csr(rows + 1 + indices.size());
            for (auto row : indices)
                ++csr[row + 1];
            std::partial_sum(csr.begin(), csr.begin() + rows + 1, csr.begin());
            auto next = std::vector<std::size_t>(csr.begin(), csr.begin() + rows);
            for (std::size_t i = 0; i < indices.size(); ++i)
                csr[rows + 1 + next[indices[i]]++] = i;
            const auto offsets = tensor_detail::rt::upload_small(csr.data(), csr.size() * sizeof(std::size_t), stream);
            const auto ordered = offsets + (rows + 1) * sizeof(std::size_t);
            static const KernelRef k{"nn_ops", "nn_scatter_add_rows_f32"};
            tensor_detail::launch(k, dst.numel(), stream, x.device_ptr(), offsets, ordered, dst.device_ptr(), dst.numel(), width);
        }

        void dropout_mask(const Tensor &mask, float p, std::mt19937 &rng) override
        {
            const auto high = std::uint64_t(rng()), low = std::uint64_t(rng());
            const auto threshold = std::uint64_t(double(p) * 4294967296.0);
            static const KernelRef k{"nn_ops", "nn_dropout_mask_f32"};
            tensor_detail::launch(k, (mask.numel() + 3) / 4, Stream::current(mask.device()), mask.device_ptr(),
                                  mask.numel(), (high << 32) | low, threshold, 1.0f / (1.0f - p));
        }

        void rope(const Tensor &x, std::size_t start, float base, bool inverse, const Tensor &y) override
        {
            static const KernelRef k{"nn_ops", "nn_rope_f32"};
            const auto pairs = x.numel() / 2;
            tensor_detail::launch(k, pairs, Stream::current(x.device()), x.device_ptr(), y.device_ptr(),
                                  pairs, x.size(-1), x.size(-2), start, base, inverse);
        }

        void fill_causal_mask(const Tensor &mask) override
        {
            static const KernelRef k{"nn_ops", "nn_causal_mask_f32"};
            tensor_detail::launch(k, mask.numel(), Stream::current(mask.device()), mask.device_ptr(), mask.size(0), mask.size(1));
        }

        void loss(losses::Kind kind, float param, const Tensor &x, const Tensor &t, std::size_t width,
                  const Tensor &out, const Tensor &grad) override
        {
            const auto rows = width ? x.numel() / width : 0;
            const auto &stream = Stream::current(x.device());
            Buffer data(rows * (sizeof(double) / sizeof(float)), stream);
            auto *row_losses = reinterpret_cast<double *>(data.data());
            loss_rows(kind, param, x.device_ptr(), t.device_ptr(), rows, width, row_losses,
                      tensor_detail::ptr(grad), rows ? 1.0f / float(rows) : 0.0f, stream);
            tensor_detail::finish_loss(row_losses, rows, double(rows), out.device_ptr(), stream);
        }

        void class_loss(const Tensor &x, const std::vector<std::size_t> &targets, float smoothing, std::size_t ignore_index,
                        bool nll, const Tensor &out, const Tensor &grad) override
        {
            const auto rows = targets.size();
            const auto counted = nll ? rows : rows - std::size_t(std::count(targets.begin(), targets.end(), ignore_index));
            const auto denom = nll ? double(counted) : double(std::max(counted, std::size_t{1}));
            const auto &stream = Stream::current(x.device());
            Buffer data(rows * (sizeof(double) / sizeof(float)), stream);
            auto *row_losses = reinterpret_cast<double *>(data.data());
            const auto indices = tensor_detail::rt::upload_small(targets.data(), rows * sizeof(std::size_t), stream);
            static const KernelRef k{"nn_ops", "nn_class_loss_f32"};
            tensor_detail::launch(k, rows, stream, x.device_ptr(), indices, row_losses, tensor_detail::ptr(grad),
                                  rows, x.size(-1), smoothing, ignore_index, denom, nll);
            tensor_detail::finish_loss(row_losses, rows, denom, out.device_ptr(), stream);
        }

        void optimizer_update(const optimizers::Settings &settings, std::uint64_t step, const Tensor &w,
                              const Tensor &g, const Tensor &m, const Tensor &v, const Tensor &extra, double lr) override
        {
            cuda::optimizer_update(settings, step, w.device_ptr(), g.device_ptr(), tensor_detail::ptr(m),
                                   tensor_detail::ptr(v), tensor_detail::ptr(extra), w.numel(), lr, Stream::current(w.device()));
        }

        void clip_total_norm(const std::vector<Tensor> &grads, double max_norm) override
        {
            if (grads.empty())
                return;
            const auto &stream = Stream::current(grads.front().device());
            Buffer buf(grads.size() * (sizeof(double) / sizeof(float)), stream);
            auto *squared = reinterpret_cast<double *>(buf.data());
            for (std::size_t i = 0; i < grads.size(); ++i)
            {
                const auto &g = grads[i];
                if (!g.is_contiguous())
                    throw std::invalid_argument("Optimizer clipping requires contiguous gradients");
                dot_device(g.device_ptr(), g.device_ptr(), g.numel(), squared + i, stream);
            }
            static const KernelRef k{"nn_ops", "nn_scale_to_norm_f32"};
            for (const auto &g : grads)
                tensor_detail::launch(k, g.numel(), stream, g.device_ptr(), g.numel(), squared, grads.size(), max_norm);
        }

        void normalize(const Tensor &x, const Tensor &gamma, const Tensor &beta, float eps, bool rms,
                       const Tensor &y, const Tensor &normalized, const Tensor &rstd) override
        {
            static const KernelRef k{"nn_ops", "nn_normalize_f32"};
            tensor_detail::launch(k, rstd.numel(), Stream::current(x.device()), x.device_ptr(), tensor_detail::ptr(gamma),
                                  tensor_detail::ptr(beta), y.device_ptr(), normalized.device_ptr(), rstd.device_ptr(),
                                  rstd.numel(), x.size(-1), eps, rms);
        }

        void normalize_backward(const Tensor &x, const Tensor &normalized, const Tensor &rstd, const Tensor &gamma, const Tensor &g,
                                bool rms, const Tensor &gx, const Tensor &ggamma, const Tensor &gbeta) override
        {
            const auto &stream = Stream::current(g.device());
            const auto rows = rstd.numel(), width = g.size(-1);
            static const KernelRef k{"nn_ops", "nn_normalize_backward_f32"};
            tensor_detail::launch(k, rows, stream, x.device_ptr(), normalized.device_ptr(), rstd.device_ptr(), tensor_detail::ptr(gamma),
                                  g.device_ptr(), gx.device_ptr(), rows, width, rms);
            if (ggamma.defined() || gbeta.defined())
            {
                static const KernelRef affine{"nn_ops", "nn_normalize_affine_backward_f32"};
                tensor_detail::launch(affine, width, stream, normalized.device_ptr(), g.device_ptr(),
                                      tensor_detail::ptr(ggamma), tensor_detail::ptr(gbeta), rows, width);
            }
        }

        void im2col(const float *x, const ConvGeometry &shape, float *cols, Device d) override
        {
            static const KernelRef k{"nn_ops", "nn_im2col_f32"};
            const auto n = shape.channels * shape.kh * shape.kw * shape.oh * shape.ow;
            tensor_detail::launch(k, n, Stream::current(d), x, cols, shape);
        }

        void col2im(const float *cols, const ConvGeometry &shape, float *x, Device d) override
        {
            static const KernelRef k{"nn_ops", "nn_col2im_f32"};
            tensor_detail::launch(k, shape.channels * shape.height * shape.width, Stream::current(d), cols, x, shape);
        }

        std::shared_ptr<Indices> pool(const Tensor &x, const ConvGeometry &shape, bool average, const Tensor &out) override
        {
            const auto &stream = Stream::current(x.device());
            auto indices = std::make_shared<tensor_detail::DeviceIndices>(average ? 0 : out.numel(), stream);
            static const KernelRef k{"nn_ops", "nn_pool_f32"};
            tensor_detail::launch(k, out.numel(), stream, x.device_ptr(), out.device_ptr(), indices->data(),
                                  out.numel(), shape, average);
            return indices;
        }

        void pool_backward(const Tensor &g, const ConvGeometry &shape, bool average, const Indices &indices,
                           const Tensor &gx) override
        {
            static const KernelRef k{"nn_ops", "nn_pool_backward_f32"};
            tensor_detail::launch(k, gx.numel(), Stream::current(g.device()), g.device_ptr(),
                                  static_cast<const tensor_detail::DeviceIndices &>(indices).data(),
                                  gx.device_ptr(), gx.numel(), shape, average);
        }
    };

    inline void register_backend()
    {
        static const bool initialized = [] {
            nn::backend::register_kernels(Device::Type::cuda, new Kernels);
            return true;
        }();
        (void)initialized;
    }

    inline const bool registered = (register_backend(), true);
}

namespace nn::cuda
{
    struct NetworkOptions
    {
        Device device = cuda::device();
        bool fused = true;
    };

    struct ForwardGraph
    {
        Graph graph;
        float *input;
        float *output;
        std::size_t batch;
    };

    namespace detail
    {
        struct NetworkLayer
        {
            unsigned long long params_offset, shared_offset, activation_offset;
            unsigned in, out, stride, shared_stride, activation, activation_count, bias, reserved;
        };
        static_assert(sizeof(NetworkLayer) == 56, "CUDA network layer ABI");

        inline std::size_t network_elements(std::size_t rows, std::size_t columns)
        {
            if (columns && rows > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / columns)
                throw std::length_error("CUDA network buffer size overflow");
            return rows * columns;
        }

        inline unsigned network_dimension(std::size_t n)
        {
            if (n > std::numeric_limits<unsigned>::max())
                throw std::length_error("CUDA network dimension overflow");
            return static_cast<unsigned>(n);
        }

        inline bool network_supported(const NeuralNetwork &net, std::string *why)
        {
            const auto &plan = *net.compiled_plan();
            const auto reject = [why](std::size_t index, const char *reason) {
                if (why)
                    *why = "layer " + std::to_string(index + 1) + " " + reason;
                return false;
            };
            for (std::size_t index = 0; index < plan.layers.size(); ++index)
            {
                const auto &layer = plan.layers[index];
                if (!layer.before.empty() || !layer.after.empty())
                    return reject(index, "has layer attributes");
                if (layer.layer_activation && !layer.layer_activation->native)
                    return reject(index, "uses a custom activation");
                for (const auto &neuron : layer.neurons)
                    if (!neuron.activation.native)
                        return reject(index, "uses a custom activation");
                if (!layer.fast)
                    return reject(index, "has neuron attributes or a custom aggregation, or uses nonuniform neuron settings");
            }
            if (why)
                why->clear();
            return true;
        }

        class NetworkCompute
        {
        public:
            NetworkCompute(const NeuralNetwork &prototype, std::size_t count, NetworkOptions options)
                : prototype_(validated(prototype)), device_(options.device), count_(count)
            {
                const auto &stream = Stream::current(device_);
                const auto &p = plan();
                const auto info = properties(device_);
                std::vector<float> activation;
                layers_.reserve(p.layers.size());
                fused_ = options.fused && p.max_width <= 128 && !p.layers.empty();
                max_fused_blocks_ = 4u * static_cast<unsigned>(info.multiprocessors);
                max_shared_bytes_ = info.shared_memory_per_block_optin;
                for (const auto &layer : p.layers)
                {
                    const auto &act = layer.activation.resolved;
                    const auto stride = network_dimension(layer.stride);
                    const auto padded = stride + static_cast<unsigned>(stride % 32 == 0 && fused_);
                    layers_.push_back({layer.param_offset, padded_parameters_, activation.size(), network_dimension(layer.in),
                                       network_dimension(layer.out), stride, padded, act.id, network_dimension(act.params.size()),
                                       layer.bias ? 1u : 0u, 0});
                    if (fused_)
                        padded_parameters_ += network_elements(layer.out, padded);
                    fused_ = fused_ && !layer.layer_activation;
                    activation.insert(activation.end(), act.params.begin(), act.params.end());
                }
                constexpr std::size_t warp_rows = 8 * 2 * 128;
                fused_ = fused_ && padded_parameters_ <= max_shared_bytes_ / sizeof(float) &&
                         max_shared_bytes_ / sizeof(float) - padded_parameters_ >= warp_rows;
                if (fused_)
                {
                    shared_bytes_ = (padded_parameters_ + warp_rows) * sizeof(float);
                    std::vector<float> packed(network_elements(layers_.size(), sizeof(NetworkLayer) / sizeof(float)));
                    std::memcpy(packed.data(), layers_.data(), packed.size() * sizeof(float));
                    layer_device_ = Buffer(packed.size(), stream);
                    layer_device_.upload(packed, stream);
                }
                activation_device_ = Buffer(activation.size(), stream);
                activation_device_.upload(activation, stream);
                parameters_ = Buffer(network_elements(count, prototype_.parameter_count()), stream);
                if (count == 1)
                    parameters_.upload(prototype.parameters(), stream);
                else if (count)
                {
                    const auto source = prototype.parameters();
                    upload_population_rows([source](std::size_t) { return source; });
                }
                last_stream_ = retain_stream(stream);
            }

            const nn::detail::Plan &plan() const { return *prototype_.compiled_plan(); }
            std::size_t size() const { return count_; }
            Device device() const { return device_; }
            std::size_t parameter_count() const { return prototype_.parameter_count(); }
            bool fused() const { return fused_; }
            float *parameters() const { return parameters_.data(); }
            const NeuralNetwork &prototype() const { return prototype_; }
            const std::vector<NetworkLayer> &layers() const { return layers_; }
            const float *activation_parameters() const { return activation_device_.data(); }

            void verify_architecture(const NeuralNetwork &net) const
            {
                if (!prototype_.shares_architecture(net))
                    throw std::invalid_argument("CUDA network architecture does not match the prototype");
            }

            void upload(Span<const float> values, std::size_t offset)
            {
                const auto &stream = Stream::current(device_);
                ordered(stream, [&] {
                    if (!values.empty())
                        detail::copy_to_device(reinterpret_cast<CUdeviceptr>(parameters() + offset),
                                               values.data(), values.size() * sizeof(float), stream);
                });
            }

            template <typename Row>
            void upload_population_rows(const Row &row)
            {
                if (!parameters_.size())
                    return;
                const auto &stream = Stream::current(device_);
                ordered(stream, [&] {
                    const auto &lease = retain_stream(stream);
                    ContextGuard context(lease->state.context);
                    ensure_not_capturing(lease->handle, "NetworkBatch::upload");
                    const auto bytes = parameters_.size() * sizeof(float);
                    auto &slot = staging(device_).acquire(bytes);
                    auto *destination = static_cast<float *>(slot.data);
                    for (std::size_t i = 0; i < count_; ++i)
                    {
                        const auto source = row(i);
                        std::copy(source.begin(), source.end(), destination + i * parameter_count());
                    }
                    copy_to_device_pinned(reinterpret_cast<CUdeviceptr>(parameters()), destination, bytes, stream);
                    slot.submitted(lease->handle);
                });
            }

            void download(Span<float> values) const
            {
                const auto &stream = Stream::current(device_);
                ordered(stream, [&] { parameters_.download(values, stream); });
            }

            void validate_device_normalization() const
            {
                if (plan().input_norm || plan().output_norm)
                    throw std::invalid_argument("device-resident calls need input and output normalization 'none'");
            }

            void forward_device(const float *inputs, std::size_t batch, float *outputs, bool shared_inputs, const Stream &stream)
            {
                validate_device_normalization();
                if (!batch || !count_)
                    return;
                if (!inputs || !outputs)
                    throw std::invalid_argument("CUDA network forward requires input and output device pointers");
                ordered(stream, [&] {
                    prepare_forward(batch, stream);
                    run_forward(inputs, batch, outputs, shared_inputs, stream);
                });
            }

            void forward_host(Span<const float> inputs, std::size_t batch, Span<float> outputs, bool shared_inputs)
            {
                const std::size_t input_rows = network_elements(shared_inputs ? 1 : count_, batch);
                const std::size_t output_rows = network_elements(count_, batch);
                const std::size_t input_count = network_elements(input_rows, plan().inputs);
                const std::size_t output_count = network_elements(output_rows, plan().outputs);
                if (inputs.size() != input_count || outputs.size() != output_count)
                    throw std::invalid_argument("CUDA network batch buffers do not match the network dimensions");
                if (!batch || !count_)
                    return;
                const auto &stream = Stream::current(device_);
                ordered(stream, [&] {
                    grow(input_, input_count, stream);
                    grow(output_, output_count, stream);
                    normalize_input(inputs, input_rows);
                    detail::copy_to_device_pinned(reinterpret_cast<CUdeviceptr>(input_.data()), host_input_->data(),
                                                  input_count * sizeof(float), stream);
                    prepare_forward(batch, stream);
                    run_forward(input_.data(), batch, output_.data(), shared_inputs, stream);
                    if (!host_output_ || host_output_->size() < output_count)
                        host_output_.emplace(output_count, device_);
                    detail::copy_to_host_pinned(host_output_->data(), reinterpret_cast<CUdeviceptr>(output_.data()),
                                                output_count * sizeof(float), stream);
                    stream.synchronize();
                    const auto &p = plan();
                    if (p.output_norm)
                        for (std::size_t row = 0; row < output_rows; ++row)
                            normalizations::forward(p.output_norm, host_output_->data() + row * p.outputs, p.outputs,
                                                    p.output_norm_params.data(), p.output_norm_params.size());
                    std::copy_n(host_output_->data(), output_count, outputs.data());
                });
            }

            const float *normalize_input(Span<const float> inputs, std::size_t rows)
            {
                if (!host_input_ || host_input_->size() < inputs.size())
                    host_input_.emplace(inputs.size(), device_);
                std::copy(inputs.begin(), inputs.end(), host_input_->data());
                const auto &p = plan();
                if (p.input_norm)
                    for (std::size_t row = 0; row < rows; ++row)
                        normalizations::forward(p.input_norm, host_input_->data() + row * p.inputs, p.inputs,
                                                p.input_norm_params.data(), p.input_norm_params.size());
                return host_input_->data();
            }

            static void grow(Buffer &buffer, std::size_t count, const Stream &stream)
            {
                if (buffer.size() < count)
                {
                    if (buffer.size())
                        buffer.record_use(stream);
                    buffer = Buffer(count, stream);
                }
            }

            template <typename Work>
            void ordered(const Stream &stream, const Work &work) const
            {
                const auto &destination = require_stream(device_, stream);
                if (last_stream_ && last_stream_ != destination)
                {
                    ContextGuard context(destination->state.context);
                    auto &api = driver();
                    CUevent event = nullptr;
                    api.check(api.create_event(&event, 2), "cuEventCreate");
                    const auto recorded = api.record_event(event, last_stream_->handle);
                    const auto waited = recorded == 0 ? api.wait_event(destination->handle, event, 0) : 0;
                    api.destroy_event(event);
                    api.check(recorded, "cuEventRecord");
                    api.check(waited, "cuStreamWaitEvent");
                    for (const Buffer *buffer : {&parameters_, &layer_device_, &activation_device_, &input_, &output_, &workspace_})
                        if (buffer->size())
                            buffer->record_use(stream);
                }
                last_stream_ = destination;
                work();
            }

            void layer_forward(const float *inputs, unsigned long long batch, const NetworkLayer &layer,
                               float *z, float *saved_z, float *outputs, bool shared_inputs, const Stream &stream) const
            {
                const auto elements = network_elements(network_elements(count_, batch), layer.out);
                const Dim3 grid{grid_for(elements, 256, device_)};
                const float *w = parameters() + layer.params_offset;
                NetworkLayer epilogue = layer;
                if (count_ == 1 && batch == 1)
                {
                    nn::backend::cuda::gemv(layer.out, layer.in, w, layer.stride, inputs, z,
                                           layer.bias ? w + layer.in : nullptr, layer.stride, stream);
                    epilogue.bias = 0;
                }
                else
                {
                    auto choice = nn::backend::cuda::gemm_backend();
                    // Different FP32 reduction orders can accumulate across layers and miss the
                    // forward tolerance near zero. Keep fixed-order GEMM in automatic FP32 mode.
                    if (choice == nn::backend::cuda::Gemm::automatic && !nn::backend::cuda::tf32())
                        choice = nn::backend::cuda::Gemm::builtin;
                    nn::backend::cuda::raw_detail::gemm_dispatch(count_, batch, layer.out, layer.in, {inputs, layer.in, 1},
                                                                shared_inputs ? 0 : std::ptrdiff_t(batch * layer.in),
                                                                {w, 1, layer.stride}, std::ptrdiff_t(parameter_count()), z, layer.out,
                                                                std::ptrdiff_t(batch * layer.out), 0.0f, stream, choice);
                }
                static const KernelRef kernel{"network", "nn_bias_activation_f32"};
                launch(kernel.get(device_), grid, {256}, 0, stream, parameters(),
                       static_cast<unsigned long long>(parameter_count()), epilogue, activation_parameters(), z, saved_z, outputs,
                       batch, static_cast<unsigned long long>(count_));
            }

            void prepare_forward(std::size_t batch, const Stream &stream)
            {
                if (!fused_)
                    grow(workspace_, workspace_size(batch), stream);
            }

            void run_forward(const float *inputs, std::size_t batch, float *outputs, bool shared_inputs, const Stream &stream) const
            {
                run_forward(inputs, batch, outputs, shared_inputs, workspace_.data(), stream);
            }

            ForwardGraph capture_forward(std::size_t batch, bool shared_inputs)
            {
                validate_device_normalization();
                if (!batch || !count_)
                    throw std::invalid_argument("CUDA network capture requires a nonempty batch and population");
                const auto &stream = Stream::current(device_);
                const auto input_count = network_elements(network_elements(shared_inputs ? 1 : count_, batch), plan().inputs);
                const auto output_count = network_elements(network_elements(count_, batch), plan().outputs);
                CapturedBuffers buffers{Buffer(input_count, stream), Buffer(output_count, stream),
                                        Buffer(fused_ ? 0 : workspace_size(batch), stream)};
                float *const input = buffers.input.data();
                float *const output = buffers.output.data();
                const auto work = [&] { run_forward(input, batch, output, shared_inputs, buffers.workspace.data(), stream); };
                ordered(stream, [&] {
                    // Warm module and library handles outside stream capture using initialized input.
                    static const KernelRef fill{"runtime", "nn_fill_f32"};
                    launch(fill.get(device_), {grid_for(input_count, 256, device_)}, {256}, 0, stream, input, 0.0f,
                           static_cast<long long>(input_count));
                    work();
                });
                auto graph = cuda::capture(stream, work);
                captured_.push_back(std::move(buffers));
                return {std::move(graph), input, output, batch};
            }

        private:
            struct CapturedBuffers { Buffer input, output, workspace; };

            std::size_t workspace_size(std::size_t batch) const
            {
                return network_elements(network_elements(network_elements(count_, batch), plan().max_width), 3);
            }

            void run_forward(const float *inputs, std::size_t batch, float *outputs, bool shared_inputs, float *workspace,
                             const Stream &stream) const
            {
                if (fused_)
                {
                    launch_fused(inputs, batch, outputs, shared_inputs, stream);
                    return;
                }
                const std::size_t rows = network_elements(count_, batch);
                const std::size_t segment = network_elements(rows, plan().max_width);
                float *activation_workspace = workspace + 2 * segment;
                const float *previous = inputs;
                for (std::size_t i = 0; i < layers_.size(); ++i)
                {
                    const auto &lp = plan().layers[i];
                    const auto &layer = layers_[i];
                    float *result = i + 1 == layers_.size() ? outputs : workspace + (i % 2) * segment;
                    float *z = lp.layer_activation ? activation_workspace : result;
                    layer_forward(previous, batch, layer, z, nullptr, z, i == 0 && shared_inputs, stream);
                    if (lp.layer_activation)
                        nn::backend::cuda::layer_activation_forward(lp.layer_activation->resolved.id, z, result, rows, layer.out, stream);
                    previous = result;
                }
            }

            static const NeuralNetwork &validated(const NeuralNetwork &net)
            {
                std::string why;
                if (!network_supported(net, &why))
                    throw std::invalid_argument(why);
                return net;
            }

            void launch_fused(const float *x, std::size_t batch, float *y, bool shared_inputs, const Stream &stream) const
            {
                const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (batch - 1) / 8, max_fused_blocks_));
                const auto rows = static_cast<unsigned long long>(batch);
                const auto *layers = reinterpret_cast<const NetworkLayer *>(layer_device_.data());
                const auto layer_count = network_dimension(layers_.size());
                const auto padded = static_cast<unsigned long long>(padded_parameters_);
                if (count_ == 1)
                {
                    static const KernelRef ref{"network", "nn_fused_mlp_forward_f32"};
                    const auto function = ref.get(device_);
                    if (shared_bytes_ > 48 * 1024)
                        set_max_dynamic_shared_memory(function, max_shared_bytes_);
                    launch(function, {blocks}, {256}, shared_bytes_, stream, layers, layer_count, padded,
                           parameters(), activation_parameters(), x, rows, y);
                    return;
                }
                static const KernelRef ref{"network", "nn_fused_population_forward_f32"};
                const auto function = ref.get(device_);
                if (shared_bytes_ > 48 * 1024)
                    set_max_dynamic_shared_memory(function, max_shared_bytes_);
                const auto width = static_cast<unsigned long long>(parameter_count());
                for (std::size_t start = 0; start < count_;)
                {
                    const auto portion = static_cast<unsigned>(std::min<std::size_t>(65535, count_ - start));
                    const auto *weight = parameters() + start * width;
                    const auto *input = x + (shared_inputs ? 0 : network_elements(network_elements(start, batch), plan().inputs));
                    auto *output = y + network_elements(network_elements(start, batch), plan().outputs);
                    launch(function, {blocks, portion}, {256}, shared_bytes_, stream, layers, layer_count, padded,
                           weight, width, activation_parameters(), input, rows, output, shared_inputs);
                    start += portion;
                }
            }

            NeuralNetwork prototype_;
            Device device_;
            std::size_t count_;
            mutable StreamLease last_stream_;
            std::vector<NetworkLayer> layers_;
            std::size_t padded_parameters_ = 0, shared_bytes_ = 0, max_shared_bytes_ = 0;
            unsigned max_fused_blocks_ = 0;
            bool fused_ = false;
            Buffer parameters_, layer_device_, activation_device_, input_, output_, workspace_;
            std::optional<PinnedBuffer> host_input_, host_output_;
            std::vector<CapturedBuffers> captured_;
        };
    }

    class Network
    {
        detail::NetworkCompute compute_;

        struct Report
        {
            double loss;
            int error, reserved;
        };
        static_assert(sizeof(Report) == 16, "CUDA network report ABI");

        struct SavedLayer
        {
            Buffer z, a, result;
        };

        struct Moments
        {
            std::shared_ptr<optimizers::State> owner;
            Buffer m, v, extra;
            std::uint64_t step = 0;
        };

        std::vector<SavedLayer> saved_;
        std::vector<Moments> states_;
        Buffer training_inputs_, training_targets_, delta_[2], gradients_, row_losses_, candidate_, mask_, results_;
        bool loss_ready_ = false;
        bool reset_loss_ = true;

    public:
        explicit Network(const NeuralNetwork &net, NetworkOptions options = {}) : compute_(net, 1, options) {}

        static bool supports(const NeuralNetwork &net, std::string *why = nullptr) { return detail::network_supported(net, why); }
        std::size_t input_size() const { return compute_.plan().inputs; }
        std::size_t output_size() const { return compute_.plan().outputs; }
        std::size_t parameter_count() const { return compute_.parameter_count(); }
        Device device() const { return compute_.device(); }
        bool fused() const { return compute_.fused(); }
        using ForwardGraph = cuda::ForwardGraph;
        ForwardGraph capture_forward(std::size_t batch) { return compute_.capture_forward(batch, false); }
        const float *parameters_device() const { return compute_.parameters(); }
        float *parameters_device() { return compute_.parameters(); }

        void forward_batch(Span<const float> inputs, std::size_t batch, Span<float> outputs)
        {
            compute_.forward_host(inputs, batch, outputs, false);
        }

        std::vector<float> forward(const std::vector<float> &inputs)
        {
            std::vector<float> result(output_size());
            forward_batch(inputs, 1, result);
            return result;
        }

        void forward_batch_device(const float *inputs, std::size_t batch, float *outputs)
        {
            forward_batch_device(inputs, batch, outputs, Stream::current(device()));
        }

        void forward_batch_device(const float *inputs, std::size_t batch, float *outputs, const Stream &stream)
        {
            compute_.forward_device(inputs, batch, outputs, false, stream);
        }

        void upload(const NeuralNetwork &net)
        {
            compute_.verify_architecture(net);
            compute_.upload(net.parameters(), 0);
        }

        void download(NeuralNetwork &net) const
        {
            compute_.verify_architecture(net);
            compute_.download(net.parameters());
        }

        NeuralNetwork to_network() const
        {
            auto result = compute_.prototype();
            download(result);
            return result;
        }

        double gradient(Span<const float> inputs, Span<const float> targets, std::size_t batch, Span<float> gradient,
                        const LossFunction &loss = mean_squared_error)
        {
            if (gradient.size() != parameter_count())
                throw std::invalid_argument("CUDA gradient buffer does not match the parameter count");
            const auto builtin = loss_kind(loss);
            check_host_batch(inputs, targets, batch);
            const auto &stream = Stream::current(device());
            Report result{};
            compute_.ordered(stream, [&] {
                stage_batch(inputs, targets, batch, stream);
                differentiate(training_inputs_.data(), training_targets_.data(), batch, builtin, stream);
                finish(batch, false, false, false, stream);
                PinnedBuffer download(parameter_count() + sizeof(Report) / sizeof(float), device());
                detail::copy_to_host_pinned(download.data(), address(gradients_.data()), parameter_count() * sizeof(float), stream);
                detail::copy_to_host_pinned(download.data() + parameter_count(), address(report(0)), sizeof(Report), stream);
                stream.synchronize();
                std::memcpy(&result, download.data() + parameter_count(), sizeof(result));
                check_error(result.error);
                std::copy_n(download.data(), gradient.size(), gradient.data());
            });
            return result.loss;
        }

        double train_batch(const std::vector<TrainingSample> &batch, const TrainingOptions &options = {})
        {
            std::vector<float> inputs, targets;
            nn::detail::flatten_batch(batch, input_size(), output_size(), inputs, targets);
            return train_batch(inputs, targets, batch.size(), options);
        }

        double train_batch(Span<const float> inputs, Span<const float> targets, std::size_t batch, const TrainingOptions &options = {})
        {
            const auto loss = loss_kind(options.loss);
            const auto *state = optimizer_state(options);
            check_host_batch(inputs, targets, batch);
            const auto &stream = Stream::current(device());
            compute_.ordered(stream, [&] {
                stage_batch(inputs, targets, batch, stream);
                train(training_inputs_.data(), training_targets_.data(), batch, options, loss, state, false, stream);
            });
            return last_loss();
        }

        void train_batch_async(const float *inputs_device, const float *targets_device, std::size_t batch,
                               const TrainingOptions &options = {})
        {
            const auto loss = loss_kind(options.loss);
            const auto *state = optimizer_state(options);
            compute_.validate_device_normalization();
            if (!batch || !inputs_device || !targets_device)
                throw std::invalid_argument("CUDA training requires a nonempty batch and device pointers");
            const auto &stream = Stream::current(device());
            compute_.ordered(stream, [&] { train(inputs_device, targets_device, batch, options, loss, state, false, stream); });
        }

        double last_loss()
        {
            if (!loss_ready_)
                throw std::logic_error("CUDA network has no recorded training loss");
            const auto &stream = Stream::current(device());
            Report result{};
            compute_.ordered(stream, [&] { detail::copy_to_host(&result, address(report(1)), sizeof(result), stream); });
            reset_loss_ = true;
            check_error(result.error);
            return result.loss;
        }

        double fit(const std::vector<TrainingSample> &data, std::size_t epochs, std::size_t batch_size,
                   const TrainingOptions &options = {}, std::uint32_t seed = 0)
        {
            if (data.empty() || !batch_size)
                throw std::invalid_argument("fit() requires data and a positive batch size");
            if (!epochs)
                return 0.0;
            batch_size = std::min(batch_size, data.size());
            const auto loss = loss_kind(options.loss);
            const auto *state = optimizer_state(options);
            std::vector<float> x, t;
            nn::detail::flatten_batch(data, input_size(), output_size(), x, t);
            check_host_batch(x, t, data.size());
            const auto &plan = compute_.plan();
            if (plan.input_norm)
                for (std::size_t row = 0; row < data.size(); ++row)
                    normalizations::forward(plan.input_norm, x.data() + row * plan.inputs, plan.inputs,
                                            plan.input_norm_params.data(), plan.input_norm_params.size());
            std::vector<unsigned long long> order(data.size());
            std::iota(order.begin(), order.end(), 0ull);
            std::mt19937 rng(seed);
            const auto &stream = Stream::current(device());
            Buffer all_inputs, all_targets, order_device;
            compute_.ordered(stream, [&] {
                prepare_io(batch_size, stream);
                const auto free_elements = detail::free_memory(device()) / (2 * sizeof(float));
                const auto order_elements = detail::network_elements(order.size(), 2);
                if (x.size() <= free_elements && t.size() <= free_elements - x.size() &&
                    order_elements <= free_elements - x.size() - t.size())
                {
                    try
                    {
                        all_inputs = Buffer(x.size(), stream);
                        all_targets = Buffer(t.size(), stream);
                        order_device = Buffer(order_elements, stream);
                        all_inputs.upload(x, stream);
                        all_targets.upload(t, stream);
                    }
                    catch (const OutOfMemory &)
                    {
                        all_inputs = Buffer();
                        all_targets = Buffer();
                        order_device = Buffer();
                    }
                }
            });
            std::vector<float> batch_inputs, batch_targets;
            if (!all_inputs.size())
            {
                batch_inputs.resize(detail::network_elements(batch_size, input_size()));
                batch_targets.resize(detail::network_elements(batch_size, output_size()));
            }
            Report result{};
            for (std::size_t epoch = 0; epoch < epochs; ++epoch)
            {
                std::shuffle(order.begin(), order.end(), rng);
                compute_.ordered(stream, [&] {
                    reset(report(2), stream);
                    if (all_inputs.size())
                        detail::copy_to_device(address(order_device.data()), order.data(), order.size() * sizeof(order[0]), stream, false);
                    for (std::size_t start = 0; start < data.size(); start += batch_size)
                    {
                        const auto rows = std::min(batch_size, data.size() - start);
                        if (all_inputs.size())
                        {
                            static const detail::KernelRef gather{"network", "nn_network_gather"};
                            const auto *indices = reinterpret_cast<const unsigned long long *>(order_device.data()) + start;
                            launch(gather.get(device()), grid(rows * (input_size() + output_size()), stream), {256}, 0, stream,
                                   all_inputs.data(), all_targets.data(), indices, index(rows), index(input_size()), index(output_size()),
                                   training_inputs_.data(), training_targets_.data());
                        }
                        else
                        {
                            for (std::size_t i = 0; i < rows; ++i)
                            {
                                std::copy_n(x.data() + order[start + i] * input_size(), input_size(), batch_inputs.data() + i * input_size());
                                std::copy_n(t.data() + order[start + i] * output_size(), output_size(), batch_targets.data() + i * output_size());
                            }
                            training_inputs_.upload({batch_inputs.data(), rows * input_size()}, stream);
                            training_targets_.upload({batch_targets.data(), rows * output_size()}, stream);
                        }
                        train(training_inputs_.data(), training_targets_.data(), rows, options, loss, state, true, stream);
                    }
                    detail::copy_to_host(&result, address(report(2)), sizeof(result), stream);
                });
                reset_loss_ = true;
                check_error(result.error);
            }
            return result.loss / static_cast<double>(data.size());
        }

    private:
        static unsigned long long index(std::size_t value) { return static_cast<unsigned long long>(value); }
        static detail::CUdeviceptr address(const void *p) { return reinterpret_cast<detail::CUdeviceptr>(p); }
        static Dim3 grid(std::size_t count, const Stream &stream) { return {detail::grid_for(count, 256, stream.device())}; }

        static losses::Builtin loss_kind(const LossFunction &loss)
        {
            if (const auto *builtin = loss.target<losses::Builtin>())
                return *builtin;
            if (const auto *function = loss.target<decltype(&mean_squared_error)>(); function && *function == &mean_squared_error)
                return {losses::Kind::mse, 0.0f};
            throw std::invalid_argument("cuda::Network trains with built-in losses and optimizers; custom loss is unsupported");
        }

        static const optimizers::Stateful *optimizer_state(const TrainingOptions &options)
        {
            if (!std::isfinite(options.learning_rate) || options.learning_rate <= 0)
                throw std::invalid_argument("Training requires an optimizer and a positive finite learning rate");
            if (options.constraint)
                throw std::invalid_argument("cuda::Network training does not support a custom constraint");
            if (const auto *state = options.optimizer.target<optimizers::Stateful>(); state && state->state)
                return state;
            if (const auto *function = options.optimizer.target<decltype(&stochastic_gradient_descent)>();
                function && *function == &stochastic_gradient_descent)
                return nullptr;
            throw std::invalid_argument("cuda::Network trains with built-in losses and optimizers; custom optimizer is unsupported");
        }

        static void check_error(int code)
        {
            switch (code)
            {
            case 6: throw std::overflow_error("Forward pass produced nonfinite training outputs");
            case 5: throw std::invalid_argument("Loss must return a finite value and finite gradient matching the output width");
            case 4: throw std::overflow_error("Nonfinite batch loss or parameter gradient");
            case 3: throw std::overflow_error("Activation backward pass produced a nonfinite gradient");
            case 2: throw std::overflow_error("SGD update exceeds the finite float range");
            case 1: throw std::invalid_argument("Optimizer must preserve the parameter count and return finite values");
            }
        }

        void check_host_batch(Span<const float> inputs, Span<const float> targets, std::size_t rows) const
        {
            if (compute_.plan().output_norm)
                throw std::invalid_argument("cuda::Network training needs output normalization 'none'");
            const auto finite = [](Span<const float> values) {
                return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
            };
            if (!rows || detail::network_elements(rows, input_size()) != inputs.size() ||
                detail::network_elements(rows, output_size()) != targets.size() || !finite(inputs) || !finite(targets))
                throw std::invalid_argument("Training inputs and targets must be finite and match the topology");
        }

        static void reserve(Buffer &buffer, std::size_t count, const Stream &stream)
        {
            detail::NetworkCompute::grow(buffer, count, stream);
            if (buffer.size())
                buffer.record_use(stream);
        }

        void prepare_io(std::size_t rows, const Stream &stream)
        {
            reserve(training_inputs_, detail::network_elements(rows, input_size()), stream);
            reserve(training_targets_, detail::network_elements(rows, output_size()), stream);
            reserve(results_, 3 * sizeof(Report) / sizeof(float) + 2 * sizeof(double) / sizeof(float), stream);
        }

        void stage_batch(Span<const float> inputs, Span<const float> targets, std::size_t rows, const Stream &stream)
        {
            prepare_io(rows, stream);
            const float *normalized = compute_.plan().input_norm ? compute_.normalize_input(inputs, rows) : inputs.data();
            training_inputs_.upload({normalized, inputs.size()}, stream);
            training_targets_.upload(targets, stream);
        }

        Report *report(std::size_t offset) const { return reinterpret_cast<Report *>(results_.data()) + offset; }
        double *sum() const { return reinterpret_cast<double *>(report(3)); }

        void reset(Report *value, const Stream &stream) const
        {
            static const detail::KernelRef kernel{"network", "nn_network_reset_report"};
            launch(kernel.get(device()), {1}, {1}, 0, stream, value);
        }

        void check_finite(const float *values, std::size_t count, const double *losses, std::size_t nloss, int code,
                          const Stream &stream) const
        {
            static const detail::KernelRef kernel{"network", "nn_network_check_finite"};
            launch(kernel.get(device()), grid(std::max(count, nloss), stream), {256}, 0, stream, values, index(count), losses,
                   index(nloss), code, report(0));
        }

        void differentiate(const float *inputs, const float *targets, std::size_t rows, const losses::Builtin &loss,
                           const Stream &stream)
        {
            const auto &plan = compute_.plan();
            const auto delta_size = detail::network_elements(rows, plan.max_width);
            reserve(delta_[0], delta_size, stream);
            reserve(delta_[1], delta_size, stream);
            reserve(gradients_, parameter_count(), stream);
            reserve(row_losses_, detail::network_elements(rows, sizeof(double) / sizeof(float)), stream);
            reserve(results_, 3 * sizeof(Report) / sizeof(float) + 2 * sizeof(double) / sizeof(float), stream);
            reset(report(0), stream);
            saved_.resize(plan.layers.size());

            auto *row_losses = reinterpret_cast<double *>(row_losses_.data());
            const float *previous = inputs;
            for (std::size_t l = 0; l < plan.layers.size(); ++l)
            {
                const auto &layer = compute_.layers()[l];
                auto &saved = saved_[l];
                const auto n = detail::network_elements(rows, layer.out);
                reserve(saved.z, n, stream);
                reserve(saved.a, n, stream);
                compute_.layer_forward(previous, index(rows), layer, saved.z.data(), saved.z.data(), saved.a.data(), false, stream);
                previous = saved.a.data();
                if (const auto &activation = plan.layers[l].layer_activation)
                {
                    reserve(saved.result, n, stream);
                    nn::backend::cuda::layer_activation_forward(activation->resolved.id, previous, saved.result.data(), rows, layer.out, stream);
                    previous = saved.result.data();
                }
            }

            const auto n = detail::network_elements(rows, output_size());
            unsigned active = 0;
            check_finite(previous, n, nullptr, 0, 6, stream);
            nn::backend::cuda::loss_rows(loss.kind, loss.param, previous, targets, rows, output_size(), row_losses, delta_[active].data(),
                                        static_cast<float>(1.0 / static_cast<double>(rows)), stream);
            check_finite(delta_[active].data(), n, row_losses, rows, 5, stream);
            nn::backend::cuda::sum_device(row_losses, rows, sum(), stream);
            for (std::size_t l = plan.layers.size(); l-- > 0;)
            {
                const auto &layer = compute_.layers()[l];
                const auto &saved = saved_[l];
                float *g = delta_[active].data();
                if (const auto &la = plan.layers[l].layer_activation)
                    nn::backend::cuda::layer_activation_backward(la->resolved.id, saved.result.data(), g, rows, layer.out, stream);
                static const detail::KernelRef derivative{"network", "nn_network_activation_backward"};
                const auto elements = detail::network_elements(rows, layer.out);
                launch(derivative.get(device()), grid(elements, stream), {256}, 0, stream, layer, compute_.activation_parameters(),
                       saved.z.data(), saved.a.data(), g, index(elements), report(0));
                float *gw = gradients_.data() + layer.params_offset;
                const float *in = l == 0 ? inputs : (plan.layers[l - 1].layer_activation ? saved_[l - 1].result.data() : saved_[l - 1].a.data());
                nn::backend::cuda::gemm(layer.out, layer.in, rows, {g, 1, layer.out}, {in, layer.in, 1}, gw, layer.stride, 0.0f, stream);
                if (layer.bias)
                {
                    static const detail::KernelRef bias{"network", "nn_network_bias_backward"};
                    launch(bias.get(device()), grid(layer.out, stream), {256}, 0, stream, layer, g, index(rows), gw);
                }
                if (l)
                {
                    active ^= 1;
                    const float *w = parameters_device() + layer.params_offset;
                    nn::backend::cuda::gemm(rows, layer.in, layer.out, {g, layer.out, 1}, {w, layer.stride, 1}, delta_[active].data(),
                                           layer.in, 0.0f, stream);
                }
            }
            check_finite(gradients_.data(), parameter_count(), sum(), 1, 4, stream);
        }

        void finish(std::size_t rows, bool penalized, bool last, bool epoch, const Stream &stream) const
        {
            static const detail::KernelRef kernel{"network", "nn_network_finish_step"};
            launch(kernel.get(device()), {1}, {1}, 0, stream, report(0), sum(), penalized ? sum() + 1 : nullptr, index(rows),
                   last ? report(1) : nullptr, epoch ? report(2) : nullptr);
        }

        static std::array<bool, 3> moments_used(const optimizers::Settings &settings)
        {
            using optimizers::Kind;
            switch (settings.kind)
            {
            case Kind::sgd: return {settings.momentum != 0.0, false, false};
            case Kind::adagrad: return {false, true, false};
            case Kind::rmsprop: return {settings.momentum != 0.0, true, false};
            case Kind::adadelta: return {true, true, false};
            case Kind::adam:
            case Kind::adamw: return {true, true, settings.amsgrad};
            case Kind::lion: return {true, false, false};
            }
            return {};
        }

        static void prepare_moment(Buffer &buffer, const std::vector<float> &initial, std::size_t count, const Stream &stream)
        {
            if (buffer.size())
            {
                buffer.record_use(stream);
                return;
            }
            Buffer prepared(count, stream);
            if (initial.size() == count)
                prepared.upload(initial, stream);
            else
            {
                static const detail::KernelRef fill{"runtime", "nn_fill_f32"};
                launch(fill.get(stream.device()), grid(count, stream), {256}, 0, stream, prepared.data(), 0.0f, static_cast<long long>(count));
            }
            buffer = std::move(prepared);
        }

        void train(const float *inputs, const float *targets, std::size_t rows, const TrainingOptions &options,
                   const losses::Builtin &loss, const optimizers::Stateful *state, bool epoch, const Stream &stream)
        {
            differentiate(inputs, targets, rows, loss, stream);
            const auto count = parameter_count();
            reserve(candidate_, count, stream);
            const bool penalized = options.l1 > 0.0 || options.l2 > 0.0;
            if (!options.regularize_biases && (penalized || options.weight_decay > 0))
            {
                if (mask_.size())
                    mask_.record_use(stream);
                else
                {
                    Buffer prepared((count + sizeof(float) - 1) / sizeof(float), stream);
                    detail::copy_to_device(address(prepared.data()), compute_.plan().is_weight.data(), count, stream, false);
                    mask_ = std::move(prepared);
                }
            }
            const auto *mask = options.regularize_biases ? nullptr : reinterpret_cast<const std::uint8_t *>(mask_.data());
            if (penalized)
                nn::backend::cuda::add_penalty(parameters_device(), gradients_.data(), count, options.l1, options.l2, mask, sum() + 1, stream);
            if (options.clip_value > 0.0)
                nn::backend::cuda::clip_value(gradients_.data(), count, options.clip_value, stream);
            if (options.clip_norm > 0.0)
                nn::backend::cuda::clip_norm(gradients_.data(), count, options.clip_norm, stream);

            if (state)
            {
                auto it = std::find_if(states_.begin(), states_.end(), [state](const Moments &m) { return m.owner == state->state; });
                if (it == states_.end())
                {
                    states_.push_back({state->state, Buffer(), Buffer(), Buffer(), state->state->step});
                    it = std::prev(states_.end());
                }
                const auto needed = moments_used(state->settings);
                if (needed[0]) prepare_moment(it->m, state->state->m, count, stream);
                if (needed[1]) prepare_moment(it->v, state->state->v, count, stream);
                if (needed[2]) prepare_moment(it->extra, state->state->extra, count, stream);
                detail::copy_device(address(candidate_.data()), address(parameters_device()), count * sizeof(float), stream);
                nn::backend::cuda::optimizer_update(state->settings, ++it->step, candidate_.data(), gradients_.data(), it->m.data(),
                                                    it->v.data(), it->extra.data(), count, options.learning_rate, stream);
                check_finite(candidate_.data(), count, nullptr, 0, 1, stream);
            }
            else
            {
                static const detail::KernelRef sgd{"network", "nn_network_sgd_step"};
                launch(sgd.get(device()), grid(count, stream), {256}, 0, stream, parameters_device(), gradients_.data(), candidate_.data(),
                       index(count), options.learning_rate, report(0));
            }
            static const detail::KernelRef commit{"network", "nn_network_commit_step"};
            launch(commit.get(device()), grid(count, stream), {256}, 0, stream, parameters_device(), candidate_.data(), index(count),
                   options.learning_rate * options.weight_decay, mask, report(0));
            if (reset_loss_)
                reset(report(1), stream);
            finish(rows, penalized, true, epoch, stream);
            reset_loss_ = false;
            loss_ready_ = true;
        }
    };

    class NetworkBatch
    {
        detail::NetworkCompute compute_;

    public:
        NetworkBatch(const NeuralNetwork &prototype, std::size_t count, NetworkOptions options = {}) : compute_(prototype, count, options) {}
        std::size_t size() const { return compute_.size(); }
        using ForwardGraph = cuda::ForwardGraph;
        ForwardGraph capture_forward(std::size_t batch, bool shared_inputs = false) { return compute_.capture_forward(batch, shared_inputs); }

        void upload(const std::vector<NeuralNetwork> &networks)
        {
            if (networks.size() != size())
                throw std::invalid_argument("CUDA network population size does not match");
            for (const auto &net : networks)
                compute_.verify_architecture(net);
            compute_.upload_population_rows([&networks](std::size_t i) { return networks[i].parameters(); });
        }

        void upload(std::size_t index, Span<const float> parameters)
        {
            if (index >= size())
                throw std::out_of_range("CUDA network population index is out of range");
            if (parameters.size() != compute_.parameter_count())
                throw std::invalid_argument("CUDA network parameter count does not match");
            compute_.upload(parameters, index * parameters.size());
        }

        void forward(Span<const float> inputs, std::size_t batch, Span<float> outputs, bool shared_inputs = false)
        {
            compute_.forward_host(inputs, batch, outputs, shared_inputs);
        }

        void forward_device(const float *inputs, std::size_t batch, float *outputs, bool shared_inputs)
        {
            forward_device(inputs, batch, outputs, shared_inputs, Stream::current(compute_.device()));
        }

        void forward_device(const float *inputs, std::size_t batch, float *outputs, bool shared_inputs, const Stream &stream)
        {
            compute_.forward_device(inputs, batch, outputs, shared_inputs, stream);
        }
    };
}

namespace nn::cuda
{
    namespace plan_kernels = nn::backend::cuda;

    class ExecutionPlan
    {
        using Kind = nn::Graph::Kind;
        using CpuStep = nn::runtime::ExecutionPlan::Step;

        struct Step
        {
            CpuStep op;
            Buffer weight, bias, parameters;
        };

        struct Batch
        {
            std::vector<Buffer> slots, state;
            Buffer normalized, rstd;
            std::optional<Graph> graph;
            plan_kernels::Gemm gemm = plan_kernels::Gemm::automatic;
            bool tf32 = false;
        };

        Device device_;
        std::vector<Step> steps_;
        std::vector<std::size_t> widths_, input_slots_, output_slots_, input_widths_, output_widths_, state_widths_;
        std::size_t normalization_width_ = 0;
        std::map<std::size_t, Batch> batches_;
        Event ready_;
        detail::StreamLease last_stream_;
        std::mutex mutex_;

        static std::size_t elements(std::size_t rows, std::size_t width)
        {
            if (width && rows > static_cast<std::size_t>((std::numeric_limits<long long>::max)()) / width)
                throw std::length_error("CUDA ExecutionPlan shape is too large");
            return rows * width;
        }

        static plan_kernels::Layout layout(std::size_t batch, std::size_t width, std::size_t stride)
        {
            plan_kernels::Layout value;
            value.rank = 2;
            value.size[0] = static_cast<long long>(batch);
            value.size[1] = static_cast<long long>(width);
            value.stride[0] = static_cast<long long>(stride);
            value.stride[1] = 1;
            return value;
        }

        static void copy(float *dst, const float *src, std::size_t count, const Stream &s)
        {
            detail::copy_device(detail::device_address(dst), detail::device_address(src), detail::buffer_bytes(count), s);
        }

        static Buffer upload(const Tensor &tensor, const Stream &s)
        {
            if (!tensor.defined()) return {};
            Buffer result(tensor.numel(), s);
            if (tensor.device().is_cpu())
                result.upload(tensor.to_vector(), s);
            else if (tensor.device() == s.device())
                copy(result.data(), tensor.contiguous().device_ptr(), tensor.numel(), s);
            else
                throw std::invalid_argument("CUDA ExecutionPlan weights span " + s.device().str() + " and " + tensor.device().str());
            return result;
        }

        void wait_for_previous(const Stream &s) const
        {
            if (last_stream_ && last_stream_ != detail::require_stream(device_, s)) s.wait(ready_);
        }

        void record_use(Batch *workspace, const Stream &s)
        {
            ready_.record(s);
            last_stream_ = detail::retain_stream(s);
            for (auto &step : steps_)
            {
                if (step.weight.data()) step.weight.record_use(s);
                if (step.bias.data()) step.bias.record_use(s);
                if (step.parameters.data()) step.parameters.record_use(s);
            }
            if (!workspace) return;
            for (auto &slot : workspace->slots) slot.record_use(s);
            for (auto &slot : workspace->state) slot.record_use(s);
            if (workspace->normalized.data()) workspace->normalized.record_use(s);
            if (workspace->rstd.data()) workspace->rstd.record_use(s);
        }

        Batch allocate_batch(std::size_t batch, const Stream &s)
        {
            Batch result;
            result.slots.reserve(widths_.size());
            for (auto width : widths_) result.slots.emplace_back(elements(batch, width), s);
            for (auto width : state_widths_)
            {
                result.state.emplace_back(elements(batch, width), s);
                auto &state = result.state.back();
                plan_kernels::fill(state.data(), 0.0f, state.size(), s);
            }
            if (normalization_width_)
            {
                result.normalized = Buffer(elements(batch, normalization_width_), s);
                result.rstd = Buffer(batch, s);
            }
            for (auto index : input_slots_)
            {
                auto &slot = result.slots[index];
                plan_kernels::fill(slot.data(), 0.0f, slot.size(), s);
            }
            return result;
        }

        static void activation(const Step &step, const float *x, float *y, std::size_t count, const Stream &s)
        {
            const auto &a = step.op.node.activation;
            if (step.parameters.data())
                plan_kernels::activation_forward_device(a.id, x, y, count, step.parameters.data(), a.params.size(), s);
            else
                plan_kernels::activation_forward(a.id, x, y, count, a.params.data(), a.params.size(), s);
        }

        static void execute(const Step &step, Batch &workspace, std::size_t batch, const Stream &s)
        {
            const auto &op = step.op;
            const auto &node = op.node;
            const auto width = node.width;
            if (width == 0) return;
            const auto count = elements(batch, width);
            const auto out = workspace.slots[op.output].data();
            const auto input = [&](std::size_t n) { return workspace.slots[op.inputs[n]].data(); };

            switch (node.kind)
            {
            case Kind::linear:
            {
                const auto k = node.weight.size(1);
                if (batch == 1)
                    plan_kernels::gemv(width, k, step.weight.data(), k, input(0), out, step.bias.data(), 1, s);
                else
                {
                    const auto stride = static_cast<std::ptrdiff_t>(k);
                    plan_kernels::gemm(batch, width, k, {input(0), stride, 1}, {step.weight.data(), 1, stride}, out, width, 0.0f, s);
                    if (step.bias.data())
                        plan_kernels::add_into(layout(batch, width, width), out, layout(batch, width, 0), step.bias.data(), s);
                }
                if (op.fused_activation) activation(step, out, out, count, s);
                break;
            }
            case Kind::activation:
                activation(step, input(0), out, count, s);
                break;
            case Kind::layer_activation:
                plan_kernels::layer_activation_forward(node.activation.id, input(0), out, batch, width, s);
                break;
            case Kind::add:
            case Kind::mul:
            {
                const auto l = layout(batch, width, width);
                const auto kind = node.kind == Kind::add ? backend::BinaryOp::add : backend::BinaryOp::mul;
                plan_kernels::binary(kind, l, input(0), l, input(1), out, s);
                break;
            }
            case Kind::scale:
            {
                const auto l = layout(batch, width, width);
                plan_kernels::unary(backend::UnaryOp::mul_scalar, l, input(0), out, node.a, 0.0f, s);
                if (node.b != 0.0f) plan_kernels::unary(backend::UnaryOp::add_scalar, l, out, out, node.b, 0.0f, s);
                break;
            }
            case Kind::concat:
            {
                std::size_t offset = 0;
                for (std::size_t i = 0; i < op.inputs.size(); ++i)
                {
                    const auto part = node.inputs[i];
                    if (part) plan_kernels::copy_strided(layout(batch, part, width), out + offset, layout(batch, part, part), input(i), s);
                    offset += part;
                }
                break;
            }
            case Kind::slice:
                plan_kernels::copy_strided(layout(batch, width, width), out, layout(batch, width, node.inputs[0]), input(0) + node.begin, s);
                break;
            case Kind::layer_norm:
            case Kind::rms_norm:
            {
                static const detail::KernelRef normalize_rows{"nn_ops", "nn_normalize_f32"};
                const auto grid = detail::grid_for(batch, 256, s.device());
                launch(normalize_rows.get(s.device()), {grid}, {256}, 0, s, input(0), step.weight.data(), step.bias.data(), out,
                       workspace.normalized.data(), workspace.rstd.data(), batch, width, node.a, node.kind == Kind::rms_norm);
                break;
            }
            case Kind::input:
            case Kind::state:
            case Kind::custom:
                break;
            }
        }

        void execute(Batch &workspace, std::size_t batch, const Stream &s) const
        {
            for (const auto &step : steps_) execute(step, workspace, batch, s);
        }

        void prepare_graph(Batch &workspace, std::size_t batch, const Stream &s) const
        {
            const auto gemm = plan_kernels::gemm_backend();
            const bool tf32 = plan_kernels::tf32();
            if (workspace.graph && workspace.gemm == gemm && workspace.tf32 == tf32) return;
            // Warm up embedded modules and cuBLAS workspaces before capture.
            execute(workspace, batch, s);
            workspace.graph.emplace(capture(s, [&] { execute(workspace, batch, s); }));
            workspace.gemm = gemm;
            workspace.tf32 = tf32;
        }

    public:
        explicit ExecutionPlan(const nn::runtime::ExecutionPlan &plan, Device d = device())
            : device_(d), widths_(plan.slot_widths()), input_slots_(plan.input_slots()), output_slots_(plan.output_slots()),
              input_widths_(plan.input_widths()), output_widths_(plan.output_widths()), state_widths_(plan.state_widths()), ready_(d, false)
        {
            for (const auto &step : plan.steps())
                if (step.node.kind == Kind::custom)
                    throw std::invalid_argument("CUDA ExecutionPlan does not support custom row functions");

            const auto &s = Stream::current(d);
            steps_.reserve(plan.steps().size());
            for (const auto &op : plan.steps())
            {
                const auto &node = op.node;
                Step step{op, upload(node.weight, s), upload(node.bias, s), {}};
                const auto &params = node.activation.params;
                if (params.size() > 8)
                {
                    step.parameters = Buffer(params.size(), s);
                    step.parameters.upload(params, s);
                }
                if (node.kind == Kind::layer_norm || node.kind == Kind::rms_norm)
                    normalization_width_ = (std::max)(normalization_width_, node.width);
                steps_.push_back(std::move(step));
            }
            record_use(nullptr, s);
        }

        void run(const std::vector<const float *> &inputs_device, std::size_t batch, const std::vector<float *> &outputs_device,
                 const Stream &s = Stream::current())
        {
            const bool external_state = inputs_device.size() == input_slots_.size() && outputs_device.size() == output_slots_.size();
            if (!external_state && (inputs_device.size() != input_widths_.size() || outputs_device.size() != output_widths_.size()))
                throw std::invalid_argument("CUDA ExecutionPlan::run: wrong number of inputs or outputs");
            (void)detail::require_stream(device_, s);
            if (batch == 0) return;
            std::lock_guard<std::mutex> lock(mutex_);
            wait_for_previous(s);
            auto found = batches_.find(batch);
            if (found == batches_.end()) found = batches_.emplace(batch, allocate_batch(batch, s)).first;
            auto &workspace = found->second;
            try
            {
                if (!debug::sync_after_launch()) prepare_graph(workspace, batch, s);
                for (std::size_t i = 0; i < inputs_device.size(); ++i)
                {
                    auto &slot = workspace.slots[input_slots_[i]];
                    copy(slot.data(), inputs_device[i], slot.size(), s);
                }
                if (!external_state)
                    for (std::size_t i = 0; i < state_widths_.size(); ++i)
                    {
                        auto &slot = workspace.slots[input_slots_[input_widths_.size() + i]];
                        copy(slot.data(), workspace.state[i].data(), slot.size(), s);
                    }
                if (debug::sync_after_launch()) execute(workspace, batch, s);
                else workspace.graph->replay(s);

                for (std::size_t i = 0; i < outputs_device.size(); ++i)
                {
                    const auto width = i < output_widths_.size() ? output_widths_[i] : state_widths_[i - output_widths_.size()];
                    copy(outputs_device[i], workspace.slots[output_slots_[i]].data(), elements(batch, width), s);
                }
                if (!external_state)
                    for (std::size_t i = 0; i < state_widths_.size(); ++i)
                    {
                        // State slots are separate from persistent storage, including when feedback
                        // points at another state rather than a computed value.
                        const auto slot = output_slots_[output_widths_.size() + i];
                        copy(workspace.state[i].data(), workspace.slots[slot].data(), workspace.state[i].size(), s);
                    }
            }
            catch (...)
            {
                record_use(&workspace, s);
                throw;
            }
            record_use(&workspace, s);
        }

        void reset_state()
        {
            if (state_widths_.empty()) return;
            const auto &s = Stream::current(device_);
            std::lock_guard<std::mutex> lock(mutex_);
            wait_for_previous(s);
            for (auto &entry : batches_)
            {
                auto &workspace = entry.second;
                for (auto &state : workspace.state) plan_kernels::fill(state.data(), 0.0f, state.size(), s);
                record_use(&workspace, s);
            }
        }
    };
}
