// License: Apache 2.0. See LICENSE file in root directory.
// Copyright(c) 2024 RealSense, Inc. All Rights Reserved.

#include "neon-align.h"

#if defined(__ARM_NEON) && defined(BUILD_WITH_NEON) && !defined(ANDROID)

#include <arm_neon.h>
namespace librealsense
{
    template <int N>
    struct bytes
    {
        uint8_t b[N];
    };

#if defined(BUILD_WITH_THREADED_ALIGN)
    // The threaded path projects and scatters one tile at a time so the index stays in L1: 1024
    // pixels is 4 KiB. Must be a multiple of 8, the projection's vector width, so that a tile
    // boundary is always a block boundary. Measured flat between 1024 and 2048 on a Cortex-A53;
    // 256 and 16384 are both worse.
    static constexpr int tile_pixels = 1024;
#endif

    static inline bool is_special_resolution(const rs2_intrinsics &depth, const rs2_intrinsics &to)
    {
        if ((depth.width == 640 && depth.height == 240 && to.width == 320 && to.height == 180) ||
            (depth.width == 640 && depth.height == 480 && to.width == 640 && to.height == 360))
            return true;
        return false;
    }

    template <rs2_distortion dist>
    static inline void distorte_x_y(
        const float32x4_t &x, const float32x4_t &y,
        float32x4_t *distorted_x, float32x4_t *distorted_y, const float32x4_t(&c)[5])
    {
        *distorted_x = x;
        *distorted_y = y;
    }

    template <>
    inline void distorte_x_y<RS2_DISTORTION_MODIFIED_BROWN_CONRADY>(
        const float32x4_t &x, const float32x4_t &y,
        float32x4_t *distorted_x, float32x4_t *distorted_y, const float32x4_t(&c)[5])
    {
        const auto one = vdupq_n_f32(1);
        const auto two = vdupq_n_f32(2);

        // r2 = x * x + y * y
        const auto r2 = vaddq_f32(vmulq_f32(x, x), vmulq_f32(y, y));
        // f = 1 + c[0] * r2 + c[1] * r2 ^ 2 + c[4] * r2 ^ 3
        //   = 1 + (c[0] + (c[1] + c[4] * r2) * r2) * r2
        const auto f = vfmaq_f32(one, r2, vfmaq_f32(c[0], r2, vfmaq_f32(c[1], r2, c[4])));

        const auto x_f = vmulq_f32(x, f);
        const auto y_f = vmulq_f32(y, f);

        // dx = x_f + 2 * c[2] * x_f * y_f + c[3] * (r2 + 2 * x_f * x_f)
        //    = x_f * (1 + 2 * c[2] * y_f + c[3] * 2 * x_f) + c[3] * r2
        //    = x_f * (1 + 2 * (c[2] * y_f + c[3] * x_f)) + c[3] * r2
        *distorted_x = vfmaq_f32(vmulq_f32(x_f, vfmaq_f32(one, two, vfmaq_f32(vmulq_f32(c[2], y_f), c[3], x_f))), c[3], r2);

        // dy = y_f + 2 * c[3] * x_f * y_f + c[2] * (r2 + 2 * y_f * y_f)
        //    = y_f * (1 + 2 * c[3] * x_f + c[2] * 2 * y_f) + c[2] * r2
        //    = y_f * (1 + 2 * (c[3] * x_f + c[2] * y_f)) + c[2] * r2
        *distorted_y = vfmaq_f32(vmulq_f32(y_f, vfmaq_f32(one, two, vfmaq_f32(vmulq_f32(c[3], x_f), c[2], y_f))), c[2], r2);
    }

    template <rs2_distortion dist, int output_mode = OUTPUT_INT32_PAIR>
    static inline void get_texture_map_neon(const uint16_t *depth,
                                            float depth_scale,
                                            const unsigned int size,
                                            const float *pre_compute_x, const float *pre_compute_y,
                                            uint8_t *pixels_ptr_int,
                                            const rs2_intrinsics &to,
                                            const rs2_extrinsics &from_to_other,
                                            int32_t clamp_min_x = INT32_MIN,
                                            int32_t clamp_min_y = INT32_MIN,
                                            int32_t clamp_max_x = INT32_MAX,
                                            int32_t clamp_max_y = INT32_MAX)
    {
        auto res = reinterpret_cast<int32_t *>(pixels_ptr_int);

        float32x4_t r[9];
        float32x4_t t[3];
        float32x4_t c[5];
        for (int i = 0; i < 9; ++i)
        {
            r[i] = vdupq_n_f32(from_to_other.rotation[i]);
        }
        for (int i = 0; i < 3; ++i)
        {
            t[i] = vdupq_n_f32(from_to_other.translation[i]);
        }
        for (int i = 0; i < 5; ++i)
        {
            c[i] = vdupq_n_f32(to.coeffs[i]);
        }
        const auto zero = vdupq_n_f32(0.0f);
        const auto half = vdupq_n_f32(0.5f);
        const auto fx = vdupq_n_f32(to.fx);
        const auto fy = vdupq_n_f32(to.fy);
        const auto ppx = vdupq_n_f32(to.ppx);
        const auto ppy = vdupq_n_f32(to.ppy);
        const auto scale = vdupq_n_f32(depth_scale);

        const auto lo_x = vdupq_n_s32(clamp_min_x);
        const auto lo_y = vdupq_n_s32(clamp_min_y);
        const auto hi_x = vdupq_n_s32(clamp_max_x);
        const auto hi_y = vdupq_n_s32(clamp_max_y);
        const auto width_i32 = vdupq_n_s32(to.width);
        const auto width_u32 = vdupq_n_u32(static_cast<uint32_t>(to.width));
        const auto height_u32 = vdupq_n_u32(static_cast<uint32_t>(to.height));
        const auto out_of_image = vdupq_n_s32(-1);

        // Hoisted out of the scatter: either the rectangle corners are clamped to the image (so a
        // fully out-of-image rectangle comes out empty and the scatter needs no bounds test), or,
        // for the degenerate 1x1 geometry, the destination index itself is emitted with -1 marking
        // out of image, which also halves the intermediate buffer traffic.
        const auto emit = [&](const int32x4_t xi, const int32x4_t yi) {
            if constexpr (output_mode == OUTPUT_INDEX)
            {
                const uint32x4_t in_image =
                    vandq_u32(vcltq_u32(vreinterpretq_u32_s32(xi), width_u32),
                              vcltq_u32(vreinterpretq_u32_s32(yi), height_u32));
                vst1q_s32(res, vbslq_s32(in_image, vmlaq_s32(xi, yi, width_i32), out_of_image));
                res += 4;
            }
            else if constexpr (output_mode == OUTPUT_INT16_PAIR)
            {
                // Saturation is safe on clamped corners: a top-left saturating to 32767 stays above
                // any bottom-right (<= to.width - 1) and a bottom-right saturating to -32768 stays
                // below any top-left (>= 0), so an empty rectangle stays empty.
                int16x4x2_t res_int;
                res_int.val[0] = vqmovn_s32(vminq_s32(vmaxq_s32(xi, lo_x), hi_x));
                res_int.val[1] = vqmovn_s32(vminq_s32(vmaxq_s32(yi, lo_y), hi_y));
                vst2_s16(reinterpret_cast<int16_t *>(res), res_int);
                res += 4;
            }
            else
            {
                int32x4x2_t res_int;
                res_int.val[0] = vminq_s32(vmaxq_s32(xi, lo_x), hi_x);
                res_int.val[1] = vminq_s32(vmaxq_s32(yi, lo_y), hi_y);
                vst2q_s32(res, res_int);
                res += 8;
            }
        };

        for (unsigned int i = 0; i < size; i += 8)
        {
            const auto d = vld1q_u16(depth + i);

            // A block with no depth at all projects to all-zero output in every mode, and the
            // scatter skips it anyway, so emit the zeros and skip the arithmetic.
            if (vmaxvq_u16(d) == 0)
            {
                const auto zero_i32 = vdupq_n_s32(0);
                emit(zero_i32, zero_i32);
                emit(zero_i32, zero_i32);
                continue;
            }

            const auto x0 = vld1q_f32(pre_compute_x + i);
            const auto x1 = vld1q_f32(pre_compute_x + i + 4);

            const auto y0 = vld1q_f32(pre_compute_y + i);
            const auto y1 = vld1q_f32(pre_compute_y + i + 4);
            const auto depth0 = vmulq_f32(vcvtq_f32_s32((int32x4_t)vmovl_u16(vget_low_u16(d))), scale);
            const auto depth1 = vmulq_f32(vcvtq_f32_s32((int32x4_t)vmovl_u16(vget_high_u16(d))), scale);

            // calculate 3D point
            // rs2_deproject_pixel_to_point
            const auto p0x = vmulq_f32(depth0, x0);
            const auto p0y = vmulq_f32(depth0, y0);

            const auto p1x = vmulq_f32(depth1, x1);
            const auto p1y = vmulq_f32(depth1, y1);

            // transform to other
            // rs2_transform_point_to_point
            auto p_x0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(t[0], r[6], depth0), r[3], p0y), r[0], p0x);
            auto p_y0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(t[1], r[7], depth0), r[4], p0y), r[1], p0x);
            auto p_z0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(t[2], r[8], depth0), r[5], p0y), r[2], p0x);

            auto p_x1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(t[0], r[6], depth1), r[3], p1y), r[0], p1x);
            auto p_y1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(t[1], r[7], depth1), r[4], p1y), r[1], p1x);
            auto p_z1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(t[2], r[8], depth1), r[5], p1y), r[2], p1x);

            // rs2_project_point_to_pixel
            {
                p_x0 = vdivq_f32(p_x0, p_z0);
                p_y0 = vdivq_f32(p_y0, p_z0);

                p_x1 = vdivq_f32(p_x1, p_z1);
                p_y1 = vdivq_f32(p_y1, p_z1);

                distorte_x_y<dist>(p_x0, p_y0, &p_x0, &p_y0, c);
                distorte_x_y<dist>(p_x1, p_y1, &p_x1, &p_y1, c);

                p_x0 = vfmaq_f32(ppx, p_x0, fx);
                p_y0 = vfmaq_f32(ppy, p_y0, fy);

                p_x1 = vfmaq_f32(ppx, p_x1, fx);
                p_y1 = vfmaq_f32(ppy, p_y1, fy);
            }

            // float to int32
            {
                // zero the x and y if z is zero
                const uint32x4_t gt_zero = vcgtq_f32(depth0, zero);

                const auto u = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vaddq_f32(p_x0, half)), gt_zero));
                const auto v = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vaddq_f32(p_y0, half)), gt_zero));

                emit(vcvtq_s32_f32(u), vcvtq_s32_f32(v));
            }

            {
                // zero the x and y if z is zero
                const uint32x4_t gt_zero = vcgtq_f32(depth1, zero);

                const auto u = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vaddq_f32(p_x1, half)), gt_zero));
                const auto v = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vaddq_f32(p_y1, half)), gt_zero));

                emit(vcvtq_s32_f32(u), vcvtq_s32_f32(v));
            }
        }
    }

    align_neon_helper::align_neon_helper(const rs2_intrinsics &from, float depth_scale)
        : _depth(from),
          _depth_scale(depth_scale),
          _pixel_top_left_int(from.width * from.height),
          _pixel_bottom_right_int(from.width * from.height),
          _pixel_index(from.width * from.height),
          _pixel_top_left_i16(from.width * from.height),
          _pixel_bottom_right_i16(from.width * from.height)
#if defined(BUILD_WITH_THREADED_ALIGN)
          , _workers(std::max(1u, std::min(4u, std::thread::hardware_concurrency())))
#endif
    {
#if defined(BUILD_WITH_THREADED_ALIGN)
        _overflow.resize(_workers);
        for (auto &overflow : _overflow)
            overflow.reserve(1u << 15);
        _pool = std::make_unique<thread_pool>(_workers);
        _tile_index.resize(static_cast<size_t>(tile_pixels) * _workers);
#endif
    }

    void align_neon_helper::pre_compute_x_y_map_corners()
    {
        pre_compute_x_y_map(_pre_compute_map_x_top_left, _pre_compute_map_y_top_left, -0.5f);
        pre_compute_x_y_map(_pre_compute_map_x_bottom_right, _pre_compute_map_y_bottom_right, 0.5f);
    }

    void align_neon_helper::pre_compute_x_y_map(std::vector<float> &pre_compute_map_x,
                                                std::vector<float> &pre_compute_map_y,
                                                float offset)
    {
        pre_compute_map_x.resize(_depth.width * _depth.height);
        pre_compute_map_y.resize(_depth.width * _depth.height);

        for (int h = 0; h < _depth.height; ++h)
        {
            for (int w = 0; w < _depth.width; ++w)
            {
                const float pixel[] = {(float)w + offset, (float)h + offset};

                float x = (pixel[0] - _depth.ppx) / _depth.fx;
                float y = (pixel[1] - _depth.ppy) / _depth.fy;

                if (_depth.model == RS2_DISTORTION_INVERSE_BROWN_CONRADY)
                {
                    const float r2 = x * x + y * y;
                    const float f = 1.0f + (_depth.coeffs[0] + (_depth.coeffs[1] + _depth.coeffs[4] * r2) * r2) * r2;
                    const float ux = x * f + 2.0f * _depth.coeffs[2] * x * y + _depth.coeffs[3] * (r2 + 2.0f * x * x);
                    const float uy = y * f + 2.0f * _depth.coeffs[3] * x * y + _depth.coeffs[2] * (r2 + 2.0f * y * y);
                    x = ux;
                    y = uy;
                }

                pre_compute_map_x[h * _depth.width + w] = x;
                pre_compute_map_y[h * _depth.width + w] = y;
            }
        }
    }

    void align_neon_helper::align_depth_to_other(
        const uint16_t *z_pixels, uint16_t *dest, int bpp, const rs2_intrinsics &depth,
        const rs2_intrinsics &to, const rs2_extrinsics &from_to_other)
    {
        switch (to.model)
        {
        case RS2_DISTORTION_MODIFIED_BROWN_CONRADY:
            align_depth_to_other_neon<RS2_DISTORTION_MODIFIED_BROWN_CONRADY>(z_pixels, dest, depth, to, from_to_other);
            break;
        default:
            align_depth_to_other_neon(z_pixels, dest, depth, to, from_to_other);
            break;
        }
    }

    inline void align_neon_helper::move_depth_to_other(
        const uint16_t *z_pixels, uint16_t *dest, const rs2_intrinsics &to,
        const std::vector<short2> &pixel_top_left_int,
        const std::vector<short2> &pixel_bottom_right_int)
    {
        for (int y = 0; y < _depth.height; ++y)
        {
            for (int x = 0; x < _depth.width; ++x)
            {
                const auto depth_pixel_index = y * _depth.width + x;
                // Skip over depth pixels with the value of zero, we have no depth data so we will not write anything into our aligned images
                const auto z = z_pixels[depth_pixel_index];
                if (z)
                {
                    const auto top_left = pixel_top_left_int[depth_pixel_index];
                    const auto bottom_right = pixel_bottom_right_int[depth_pixel_index];

                    // Production geometry passes the same corner array twice, so every rectangle is
                    // 1x1. Serve that case with one bounds test and one store instead of entering
                    // two loops with four bounds tests.
                    if (top_left.x == bottom_right.x && top_left.y == bottom_right.y)
                    {
                        const auto other_ind = top_left.y * to.width + top_left.x;
                        dest[other_ind] = dest[other_ind] ? std::min(dest[other_ind], z) : z;
                        continue;
                    }

                    for (int other_y = top_left.y; other_y <= bottom_right.y; ++other_y)
                    {
                        const auto y_width = other_y * to.width;
                        for (int other_x = top_left.x; other_x <= bottom_right.x; ++other_x)
                        {
                            const auto other_ind = y_width + other_x;

                            dest[other_ind] = dest[other_ind] ? std::min(dest[other_ind], z) : z;
                        }
                    }
                }
            }
        }
    }

    inline void align_neon_helper::move_depth_to_other_indexed(
        const uint16_t *z_pixels, uint16_t *dest, const int32_t *pixel_index)
    {
        const int count = _depth.width * _depth.height;
        int i = 0;
        for (; i + 8 <= count; i += 8)
        {
            if (vmaxvq_u16(vld1q_u16(z_pixels + i)) == 0)
                continue;

            // The destination stream is sequential apart from a jump at every depth discontinuity,
            // which is what the hardware prefetcher misses. The index is known well ahead here.
            if (i + 64 + 8 <= count)
            {
                    __builtin_prefetch(dest + std::max(pixel_index[i + 64 + 0], 0), 1);
                    __builtin_prefetch(dest + std::max(pixel_index[i + 64 + 4], 0), 1);
            }

            for (int k = 0; k < 8; ++k)
            {
                const auto z = z_pixels[i + k];
                if (z)
                {
                    const auto other_ind = pixel_index[i + k];
                    if (other_ind >= 0)
                        dest[other_ind] = dest[other_ind] ? std::min(dest[other_ind], z) : z;
                }
            }
        }
        for (; i < count; ++i)
        {
            const auto z = z_pixels[i];
            if (z)
            {
                const auto other_ind = pixel_index[i];
                if (other_ind >= 0)
                    dest[other_ind] = dest[other_ind] ? std::min(dest[other_ind], z) : z;
            }
        }
    }

#if defined(BUILD_WITH_THREADED_ALIGN)
    inline void align_neon_helper::move_depth_to_other_indexed_band(
        const uint16_t *z_pixels, uint16_t *dest, const int32_t *pixel_index, int begin, int end,
        int band_begin, int band_end, std::vector<scatter_entry> &overflow)
    {
        const auto place = [&](int i) {
            const auto z = z_pixels[i];
            if (z)
            {
                const auto other_ind = pixel_index[i];
                if (other_ind >= band_begin && other_ind < band_end)
                    dest[other_ind] = dest[other_ind] ? std::min(dest[other_ind], z) : z;
                else if (other_ind >= 0)
                    overflow.push_back({other_ind, z});
            }
        };

        int i = begin;
        for (; i + 8 <= end; i += 8)
        {
            if (vmaxvq_u16(vld1q_u16(z_pixels + i)) == 0)
                continue;

            if (i + 64 + 8 <= end)
            {
                __builtin_prefetch(dest + std::max(pixel_index[i + 64], 0), 1);
                __builtin_prefetch(dest + std::max(pixel_index[i + 68], 0), 1);
            }

            for (int k = 0; k < 8; ++k)
                place(i + k);
        }
        for (; i < end; ++i)
            place(i);
    }
#endif

    void align_neon_helper::align_other_to_depth(
        const uint16_t *z_pixels, const uint8_t *source, uint8_t *dest,
        int bpp, const rs2_intrinsics &to, const rs2_extrinsics &from_to_other)
    {
        switch (to.model)
        {
        case RS2_DISTORTION_MODIFIED_BROWN_CONRADY:
        case RS2_DISTORTION_INVERSE_BROWN_CONRADY:
            align_other_to_depth_neon<RS2_DISTORTION_MODIFIED_BROWN_CONRADY>(z_pixels, source, dest, bpp, to, from_to_other);
            break;
        default:
            align_other_to_depth_neon(z_pixels, source, dest, bpp, to, from_to_other);
            break;
        }
    }

    template <rs2_distortion dist>
    inline void align_neon_helper::align_depth_to_other_neon(
        const uint16_t *z_pixels, uint16_t *dest, const rs2_intrinsics &depth,
        const rs2_intrinsics &to, const rs2_extrinsics &from_to_other)
    {
        float fov[2];
        rs2_fov(&depth, fov);
        float2 pixels_per_angle_depth = {(float)depth.width / fov[0], (float)depth.height / fov[1]};

        rs2_fov(&to, fov);
        float2 pixels_per_angle_target = {(float)to.width / fov[0], (float)to.height / fov[1]};

        if (pixels_per_angle_depth.x < pixels_per_angle_target.x || pixels_per_angle_depth.y < pixels_per_angle_target.y || is_special_resolution(depth, to))
        {
            // Map the top-left corner of the depth pixel onto the other image, clamped up to the
            // image, and the bottom-right corner clamped down to it.
            get_texture_map_neon<dist, OUTPUT_INT16_PAIR>(
                z_pixels, _depth_scale, _depth.height * _depth.width,
                _pre_compute_map_x_top_left.data(), _pre_compute_map_y_top_left.data(),
                (uint8_t *)_pixel_top_left_i16.data(), to, from_to_other,
                0, 0, INT32_MAX, INT32_MAX);

            get_texture_map_neon<dist, OUTPUT_INT16_PAIR>(
                z_pixels, _depth_scale, _depth.height * _depth.width,
                _pre_compute_map_x_bottom_right.data(), _pre_compute_map_y_bottom_right.data(),
                (uint8_t *)_pixel_bottom_right_i16.data(), to, from_to_other,
                INT32_MIN, INT32_MIN, to.width - 1, to.height - 1);

            move_depth_to_other(z_pixels, dest, to, _pixel_top_left_i16, _pixel_bottom_right_i16);
        }
        else
        {
            // Both corners are the same array here, so clamping cannot express "empty rectangle".
            // Emit the destination index directly instead.
#if defined(BUILD_WITH_THREADED_ALIGN)
            //
            // Split by depth rows. Each worker owns the matching band of destination rows and
            // writes it directly; the few pixels that land outside its band go on a per-worker
            // overflow list merged afterwards. min is associative and commutative, so deferring
            // those writes gives bit-identical output.
            const unsigned int workers = _workers;
            const int depth_width = _depth.width;
            const int depth_height = _depth.height;

            for (auto &overflow : _overflow)
                overflow.clear();

            const std::function<void(unsigned int)> body = [&](unsigned int worker) {
                const int row0 = static_cast<int>((static_cast<int64_t>(depth_height) * worker) / workers);
                const int row1 = static_cast<int>((static_cast<int64_t>(depth_height) * (worker + 1)) / workers);
                const int begin = row0 * depth_width;
                const int end = row1 * depth_width;

                const int band0 = static_cast<int>((static_cast<int64_t>(to.height) * worker) / workers);
                const int band1 = static_cast<int>((static_cast<int64_t>(to.height) * (worker + 1)) / workers);

                // Project and scatter a tile at a time, so the index array stays in L1 instead of
                // being written to memory and read back once per frame.
                int32_t *tile_index = _tile_index.data() + static_cast<size_t>(worker) * tile_pixels;

                for (int at = begin; at < end; at += tile_pixels)
                {
                    const int count = std::min(tile_pixels, end - at);

                    get_texture_map_neon<dist, OUTPUT_INDEX>(
                        z_pixels + at, _depth_scale, static_cast<unsigned int>(count),
                        _pre_compute_map_x_top_left.data() + at,
                        _pre_compute_map_y_top_left.data() + at,
                        (uint8_t *)tile_index, to, from_to_other);

                    move_depth_to_other_indexed_band(z_pixels + at, dest, tile_index, 0, count,
                                                     band0 * to.width, band1 * to.width,
                                                     _overflow[worker]);
                }
            };

            _pool->dispatch(body, workers);

            for (const auto &overflow : _overflow)
                for (const auto &entry : overflow)
                    dest[entry.index] =
                        dest[entry.index] ? std::min(dest[entry.index], entry.z) : entry.z;
#else
            get_texture_map_neon<dist, OUTPUT_INDEX>(
                z_pixels, _depth_scale, _depth.height * _depth.width,
                _pre_compute_map_x_top_left.data(), _pre_compute_map_y_top_left.data(),
                (uint8_t *)_pixel_index.data(), to, from_to_other);

            move_depth_to_other_indexed(z_pixels, dest, _pixel_index.data());
#endif
        }
    }

    template <rs2_distortion dist>
    inline void align_neon_helper::align_other_to_depth_neon(
        const uint16_t *z_pixels, const uint8_t *source, uint8_t *dest,
        int bpp, const rs2_intrinsics &to, const rs2_extrinsics &from_to_other)
    {
        // Map the top-left corner of the depth pixel onto the other image
        get_texture_map_neon<dist>(
            z_pixels, _depth_scale, _depth.height * _depth.width,
            _pre_compute_map_x_top_left.data(), _pre_compute_map_y_top_left.data(),
            (uint8_t *)_pixel_top_left_int.data(), to, from_to_other);

        const std::vector<int2> *bottom_right = &_pixel_top_left_int;
        if (to.height < _depth.height && to.width < _depth.width)
        {
            // Map the bottom-right corner of the depth pixel onto the other image
            get_texture_map_neon<dist>(
                z_pixels, _depth_scale, _depth.height * _depth.width,
                _pre_compute_map_x_bottom_right.data(), _pre_compute_map_y_bottom_right.data(),
                (uint8_t *)_pixel_bottom_right_int.data(), to, from_to_other);

            bottom_right = &_pixel_bottom_right_int;
        }

        switch (bpp)
        {
        case 1:
            move_other_to_depth(
                z_pixels,
                reinterpret_cast<const bytes<1> *>(source), reinterpret_cast<bytes<1> *>(dest),
                to, _pixel_top_left_int, *bottom_right);
            break;
        case 2:
            move_other_to_depth(
                z_pixels,
                reinterpret_cast<const bytes<2> *>(source), reinterpret_cast<bytes<2> *>(dest),
                to, _pixel_top_left_int, *bottom_right);
            break;
        case 3:
            move_other_to_depth(
                z_pixels,
                reinterpret_cast<const bytes<3> *>(source), reinterpret_cast<bytes<3> *>(dest),
                to, _pixel_top_left_int, *bottom_right);
            break;
        case 4:
            move_other_to_depth(
                z_pixels,
                reinterpret_cast<const bytes<4> *>(source), reinterpret_cast<bytes<4> *>(dest),
                to, _pixel_top_left_int, *bottom_right);
            break;
        default:
            break;
        }
    }

    template <class T>
    void align_neon_helper::move_other_to_depth(
        const uint16_t *z_pixels, const T *source, T *dest,
        const rs2_intrinsics &to,
        const std::vector<librealsense::int2> &pixel_top_left_int,
        const std::vector<librealsense::int2> &pixel_bottom_right_int)
    {
        // Iterate over the pixels of the depth image
        for (int y = 0; y < _depth.height; ++y)
        {
            for (int x = 0; x < _depth.width; ++x)
            {
                const auto depth_pixel_index = y * _depth.width + x;
                // Skip over depth pixels with the value of zero, we have no depth data so we will not write anything into our aligned images
                if (z_pixels[depth_pixel_index])
                {
                    // Every iteration of the rectangle wrote to the same destination, so only the
                    // last in-bounds one survived. Pick it directly. A coordinate before the
                    // top-left corner or outside the image means no iteration was ever in bounds.
                    const int other_y = std::min(pixel_bottom_right_int[depth_pixel_index].y, to.height - 1);
                    const int other_x = std::min(pixel_bottom_right_int[depth_pixel_index].x, to.width - 1);
                    if (other_y >= pixel_top_left_int[depth_pixel_index].y && other_y >= 0 &&
                        other_x >= pixel_top_left_int[depth_pixel_index].x && other_x >= 0)
                    {
                        dest[depth_pixel_index] = source[other_y * to.width + other_x];
                    }
                }
            }
        }
    }

    void align_neon::reset_cache(rs2_stream from, rs2_stream to)
    {
        _neon_helper = nullptr;
    }

    void align_neon::align_z_to_other(
        rs2::video_frame &aligned, const rs2::video_frame &depth,
        const rs2::video_stream_profile &other_profile, float z_scale)
    {
        uint8_t *aligned_data = reinterpret_cast<uint8_t *>(const_cast<void *>(aligned.get_data()));
        auto aligned_profile = aligned.get_profile().as<rs2::video_stream_profile>();
        memset(aligned_data, 0, aligned_profile.height() * aligned_profile.width() * aligned.get_bytes_per_pixel());

        auto depth_profile = depth.get_profile().as<rs2::video_stream_profile>();

        auto z_intrin = depth_profile.get_intrinsics();
        auto other_intrin = other_profile.get_intrinsics();
        auto z_to_other = depth_profile.get_extrinsics_to(other_profile);

        auto z_pixels = reinterpret_cast<const uint16_t *>(depth.get_data());

        if (_neon_helper == nullptr)
        {
            _neon_helper = std::make_shared<align_neon_helper>(z_intrin, z_scale);
            _neon_helper->pre_compute_x_y_map_corners();
        }
        _neon_helper->align_depth_to_other(
            z_pixels, reinterpret_cast<uint16_t *>(aligned_data), 2,
            z_intrin, other_intrin, z_to_other);
    }

    void align_neon::align_other_to_z(
        rs2::video_frame &aligned, const rs2::video_frame &depth,
        const rs2::video_frame &other, float z_scale)
    {
        uint8_t *aligned_data = reinterpret_cast<uint8_t *>(const_cast<void *>(aligned.get_data()));
        auto aligned_profile = aligned.get_profile().as<rs2::video_stream_profile>();
        memset(aligned_data, 0, aligned_profile.height() * aligned_profile.width() * aligned.get_bytes_per_pixel());

        auto depth_profile = depth.get_profile().as<rs2::video_stream_profile>();
        auto other_profile = other.get_profile().as<rs2::video_stream_profile>();

        auto z_intrin = depth_profile.get_intrinsics();
        auto other_intrin = other_profile.get_intrinsics();
        auto z_to_other = depth_profile.get_extrinsics_to(other_profile);

        auto z_pixels = reinterpret_cast<const uint16_t *>(depth.get_data());
        auto other_pixels = reinterpret_cast<const uint8_t *>(other.get_data());

        if (_neon_helper == nullptr)
        {
            _neon_helper = std::make_shared<align_neon_helper>(z_intrin, z_scale);
            _neon_helper->pre_compute_x_y_map_corners();
        }

        _neon_helper->align_other_to_depth(
            z_pixels, other_pixels, aligned_data, other.get_bytes_per_pixel(),
            other_intrin, z_to_other);
    }
} // namespace librealsense
#endif
