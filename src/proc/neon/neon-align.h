// License: Apache 2.0. See LICENSE file in root directory.
// Copyright(c) 2024 RealSense, Inc. All Rights Reserved.

#pragma once

#if defined(BUILD_WITH_THREADED_ALIGN)
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#endif

#include "proc/align.h"
#include <src/float3.h>

namespace librealsense
{
#ifndef ANDROID
#if defined(__ARM_NEON) && defined(BUILD_WITH_NEON)
    struct short2
    {
        int16_t x, y;
    };

    enum : int
    {
        OUTPUT_INT32_PAIR = 0,
        OUTPUT_INT16_PAIR = 1,
        OUTPUT_INDEX = 2
    };

#if defined(BUILD_WITH_THREADED_ALIGN)
    struct scatter_entry
    {
        int32_t index;
        uint16_t z;
    };

    // Persistent workers: at ~10 ms per frame, spawning four threads per frame is a measurable
    // fraction of the budget. Blocking waits, not spinning, so idle workers cost no CPU.
    class thread_pool
    {
    public:
        explicit thread_pool(unsigned int workers)
        {
            for (unsigned int i = 1; i < workers; ++i)
                _threads.emplace_back([this, i] { loop(i); });
        }

        ~thread_pool()
        {
            {
                std::unique_lock<std::mutex> lock(_mutex);
                _stop = true;
                ++_generation;
            }
            _start.notify_all();
            for (auto &thread : _threads)
                thread.join();
        }

        void dispatch(const std::function<void(unsigned int)> &body, unsigned int workers)
        {
            {
                std::unique_lock<std::mutex> lock(_mutex);
                _body = &body;
                _remaining = workers - 1;
                ++_generation;
            }
            _start.notify_all();

            body(0);

            std::unique_lock<std::mutex> lock(_mutex);
            _done.wait(lock, [this] { return _remaining == 0; });
        }

    private:
        void loop(unsigned int index)
        {
            uint64_t seen = 0;
            for (;;)
            {
                const std::function<void(unsigned int)> *body = nullptr;
                {
                    std::unique_lock<std::mutex> lock(_mutex);
                    _start.wait(lock, [this, seen] { return _generation != seen; });
                    seen = _generation;
                    if (_stop)
                        return;
                    body = _body;
                }

                (*body)(index);

                {
                    std::unique_lock<std::mutex> lock(_mutex);
                    if (--_remaining == 0)
                        _done.notify_one();
                }
            }
        }

        std::vector<std::thread> _threads;
        std::mutex _mutex;
        std::condition_variable _start;
        std::condition_variable _done;
        const std::function<void(unsigned int)> *_body = nullptr;
        uint64_t _generation = 0;
        unsigned int _remaining = 0;
        bool _stop = false;
    };
#endif

    class align_neon_helper
    {
    public:
        align_neon_helper(const rs2_intrinsics& from, float depth_scale);

        inline void align_depth_to_other(const uint16_t* z_pixels,
            uint16_t* dest, int bpp,
            const rs2_intrinsics& depth,
            const rs2_intrinsics& to,
            const rs2_extrinsics& from_to_other);

        inline void align_other_to_depth(const uint16_t* z_pixels,
            const uint8_t * source,
            uint8_t* dest, int bpp, const rs2_intrinsics& to,
            const rs2_extrinsics& from_to_other);

        void pre_compute_x_y_map_corners();

    private:
        const rs2_intrinsics _depth;
        float _depth_scale;

        std::vector<float> _pre_compute_map_x_top_left;
        std::vector<float> _pre_compute_map_y_top_left;
        std::vector<float> _pre_compute_map_x_bottom_right;
        std::vector<float> _pre_compute_map_y_bottom_right;

        std::vector<int2> _pixel_top_left_int;
        std::vector<int2> _pixel_bottom_right_int;
        std::vector<int32_t> _pixel_index;
        std::vector<short2> _pixel_top_left_i16;
        std::vector<short2> _pixel_bottom_right_i16;
#if defined(BUILD_WITH_THREADED_ALIGN)
        unsigned int _workers;
        std::vector<std::vector<scatter_entry>> _overflow;
        std::vector<int32_t> _tile_index;
        std::unique_ptr<thread_pool> _pool;
#endif

        void pre_compute_x_y_map(std::vector<float>& pre_compute_map_x,
            std::vector<float>& pre_compute_map_y,
            float offset = 0);

        template<rs2_distortion dist = RS2_DISTORTION_NONE>
        inline void align_depth_to_other_neon(const uint16_t* z_pixels,
            uint16_t* dest, const rs2_intrinsics& depth,
            const rs2_intrinsics& to,
            const rs2_extrinsics& from_to_other);

        template<rs2_distortion dist = RS2_DISTORTION_NONE>
        inline void align_other_to_depth_neon(const uint16_t* z_pixels,
            const uint8_t * source,
            uint8_t* dest, int bpp, const rs2_intrinsics& to,
            const rs2_extrinsics& from_to_other);

        inline void move_depth_to_other(const uint16_t* z_pixels,
            uint16_t* dest, const rs2_intrinsics& to,
            const std::vector<short2>& pixel_top_left_int,
            const std::vector<short2>& pixel_bottom_right_int);

        inline void move_depth_to_other_indexed(const uint16_t* z_pixels,
            uint16_t* dest, const int32_t* pixel_index);

#if defined(BUILD_WITH_THREADED_ALIGN)
        inline void move_depth_to_other_indexed_band(const uint16_t* z_pixels,
            uint16_t* dest, const int32_t* pixel_index, int begin, int end,
            int band_begin, int band_end, std::vector<scatter_entry>& overflow);
#endif

        template<class T >
        inline void move_other_to_depth(const uint16_t* z_pixels,
            const T* source,
            T* dest, const rs2_intrinsics& to,
            const std::vector<int2>& pixel_top_left_int,
            const std::vector<int2>& pixel_bottom_right_int);
    };

    class align_neon : public align
    {
    public:
        align_neon(rs2_stream align_to) : align(align_to, "Align (NEON)") {}
    protected:
        void reset_cache(rs2_stream from, rs2_stream to) override;

        void align_z_to_other(rs2::video_frame& aligned, const rs2::video_frame& depth, const rs2::video_stream_profile& other_profile, float z_scale) override;

        void align_other_to_z(rs2::video_frame& aligned, const rs2::video_frame& depth, const rs2::video_frame& other, float z_scale) override;
    private:
        std::shared_ptr<align_neon_helper> _neon_helper;
    };
#endif
#endif
} // namespace librealsense
