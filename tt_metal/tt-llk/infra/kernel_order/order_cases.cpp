// SPDX-FileCopyrightText: © 2026 EazyHood
//
// SPDX-License-Identifier: Apache-2.0

// Compile-only regression kernels. Never run on a device. The invalid variants deliberately break LLK contracts.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/where.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/transpose.h"
#include "api/compute/welford.h"
#include "experimental/kernel_args.h"

using namespace ckernel;

#if defined(CASE_DEPRECATED)
// The removed spelling is only available as a fixture. Its body must still be followed.
namespace ckernel
{
static void copy_tile_init(std::uint32_t cb)
{
    copy_init(cb);
}
} // namespace ckernel
#endif

#if defined(CASE_CHOICE)
static void copy_from_choice(std::uint32_t cb)
{
    compute_kernel_hw_startup(cb, 16);
    copy_init(BROKEN ? 0 : cb);
    copy_tile(cb, 0, 0);
}
#endif

#if defined(CASE_NAMED)
template <std::uint32_t cb>
TT_KERNEL void named_copy(std::uint32_t tile)
{
    compute_kernel_hw_startup(cb, 16);
    if constexpr (!BROKEN)
    {
        copy_init(cb);
    }
    copy_tile(cb, tile, 0);
}
#else

void kernel_main()
{
#if defined(CASE_STRIDE)
    // #61146. Blackhole, BF16, tile width 32. Reconfiguring the packer resets its tilize stride.
    compute_kernel_hw_startup(0, 17);
    if constexpr (BROKEN)
    {
        tilize_init(0, 1, 17);
        pack_reconfig_data_format(16);
    }
    else
    {
        pack_reconfig_data_format(16);
        tilize_init(0, 1, 16);
    }
    tilize_block(0, 1, 16);
    tilize_uninit(0, 16);
#elif defined(CASE_TRANSPOSE)
    // #59276. Reduced to the historical UNPACK specialization and the matching execute call.
    compute_kernel_hw_startup(0, 16);
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, BROKEN, EltwiseBinaryReuseDestType::NONE>(true, true, 0)));
    UNPACK((llk_unpack_A<BroadcastType::NONE, false>(0, 0)));
#elif defined(CASE_MATMUL)
    // #39199. The RHS is mapped to srcA.
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    if constexpr (BROKEN)
    {
        reconfig_data_format(0, 1);
    }
    else
    {
        reconfig_data_format(1, 0);
    }
    matmul_init(0, 1);
    matmul_tiles(0, 1, 0, 0, 0);
#elif defined(CASE_PACK)
    // #41012. Output CB 17 has a different format from CB 16.
    compute_kernel_hw_startup(0, 17);
    pack_tile(0, 17);
    if constexpr (!BROKEN)
    {
        pack_reconfig_data_format(16);
    }
    pack_tile(0, 16);
#elif defined(CASE_COPY)
    // #41015. Source configuration must be correct at the init, not only at the later copy.
    compute_kernel_hw_startup(1, 16);
    if constexpr (!BROKEN)
    {
        reconfig_data_format_srca(0);
    }
    copy_init(0);
    if constexpr (BROKEN)
    {
        reconfig_data_format_srca(0);
    }
    copy_tile(0, 0, 0);
#elif defined(CASE_CHOICE)
    // Distinct CBs 0 and 2 keep this ternary separate from a bool-to-int conversion.
    copy_from_choice(get_arg_val<std::uint32_t>(0) ? 0u : 2u);
#elif defined(CASE_BRANCH)
    compute_kernel_hw_startup(0, 16);
    if (!BROKEN || get_arg_val<std::uint32_t>(0))
    {
        copy_init(0);
    }
    copy_tile(0, 0, 0);
#elif defined(CASE_INTERVENING)
    compute_kernel_hw_startup(0, 0, 16);
    copy_init(0);
    if constexpr (BROKEN)
    {
        add_init(0, 0);
    }
    copy_tile(0, 0, 0);
#elif defined(CASE_LOOP)
    compute_kernel_hw_startup(0, 0, 16);
    if constexpr (!BROKEN)
    {
        add_init(0, 0);
    }
    for (std::uint32_t i = 0; i < 4; ++i)
    {
        if constexpr (BROKEN)
        {
            add_init(0, 0);
        }
        add_tiles(0, 0, i, i, 0);
    }
#elif defined(CASE_UNTILIZE)
    compute_kernel_hw_startup(0, 16);
    pack_untilize_init<2>(0, 16);
    pack_untilize_block<2>(0, 1, 16);
    if constexpr (!BROKEN)
    {
        pack_untilize_uninit(16);
    }
#elif defined(CASE_TILIZE)
    compute_kernel_hw_startup(0, 16);
    tilize_init(0, 1, 16);
    tilize_block(0, 1, 16);
    if constexpr (!BROKEN)
    {
        tilize_uninit(0, 16);
    }
#elif defined(CASE_FAST)
    compute_kernel_hw_startup(0, 16);
    fast_tilize_init(0, 2, 16);
    fast_tilize_block(0, 2, 16);
    if constexpr (!BROKEN)
    {
        fast_tilize_uninit(0, 16, 2);
    }
#elif defined(CASE_REDUCE)
    compute_kernel_hw_startup(0, 0, 16);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(0, 0, 16);
    if constexpr (BROKEN)
    {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(0, 0, 0, 0, 0);
    }
    else
    {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(0, 0, 0, 0, 0);
    }
    reduce_uninit(0);
#elif defined(CASE_LATE)
#ifdef TRISC_PACK
    if constexpr (BROKEN)
    {
        llk_pack_init(16);
        llk_pack_hw_configure<DST_ACCUM_MODE>(16);
    }
    else
    {
        llk_pack_hw_configure<DST_ACCUM_MODE>(16);
        llk_pack_init(16);
    }
    pack_tile(0, 16);
#endif
#elif defined(CASE_BCAST_ROUTE)
    compute_kernel_hw_startup(0, BROKEN ? 1 : 0, 16);
    unary_bcast_init<BroadcastType::COL>(0);
    unary_bcast<BroadcastType::COL>(0, 0, 0);
    unary_bcast_uninit<BroadcastType::COL>(0);
#elif defined(CASE_WELFORD)
    compute_kernel_hw_startup(0, 16);
    if constexpr (!BROKEN)
    {
        welford_init();
    }
    welford_update<0>(0, 0, std::array<std::uint32_t, 0> {});
#elif defined(CASE_TWO_PASS)
    compute_kernel_hw_startup(0, 16);
    two_pass_stats_init_shifted();
    if constexpr (BROKEN)
    {
        welford_init();
    }
    two_pass_stats_update_rows(0, 0, 1);
#elif defined(CASE_FILL)
    compute_kernel_hw_startup(0, 16);
    if constexpr (!BROKEN)
    {
        where_tile_init();
    }
    fill_tile_init();
    fill_tile(0, 1.0f);
    where_tile<DataFormat::Float16_b>(0, 1, 2, 3);
#elif defined(CASE_BROADCAST)
    compute_kernel_hw_startup(0, 16);
    unary_bcast_init<BroadcastType::COL>(0);
    unary_bcast<BroadcastType::COL>(0, 0, 0);
    if constexpr (!BROKEN)
    {
        unary_bcast_uninit<BroadcastType::COL>(0);
    }
#elif defined(CASE_SFPU)
    compute_kernel_hw_startup(0, 16);
    exp_tile_init();
    exp_tile(0);
    recip_tile_init();
    recip_tile(0);
    sqrt_tile_init();
    if constexpr (BROKEN)
    {
        relu_tile_init();
    }
    sqrt_tile(0);
    relu_tile_init();
    relu_tile(0);
#elif defined(CASE_BINARY)
    compute_kernel_hw_startup(0, 16);
    rsqrt_tile_init();
    rsqrt_tile(0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3F800000);
    if constexpr (!BROKEN)
    {
        mul_binary_tile_init();
    }
    mul_binary_tile(0, 1, 0);
#elif defined(CASE_SFPU_ARGS)
    compute_kernel_hw_startup(0, 16);
    exp_tile_init<false>();
    exp_tile<BROKEN != 0>(0);
#elif defined(CASE_COPY_DEST)
    compute_kernel_hw_startup(0, 16);
    copy_dest_values_init();
#if BROKEN
    copy_dest_values(0, 1);
#else
    copy_dest_values<DataFormat::Float16_b>(0, 1);
#endif
#elif defined(CASE_DIMENSION)
    compute_kernel_hw_startup(0, 16);
    tilize_init(0, 1, 16);
    UNPACK((llk_unpack_tilize_block(0, BROKEN ? 2 : 1, 0)));
    tilize_uninit(0, 16);
#elif defined(CASE_DEPRECATED)
    compute_kernel_hw_startup(0, 16);
#if BROKEN
    copy_tile_init(0);
#else
    copy_init(0);
#endif
    copy_tile(0, 0, 0);
#elif defined(CASE_RUNTIME)
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
    const std::uint32_t cb = BROKEN ? get_arg_val<std::uint32_t>(0) : 0;
    copy_tile(cb, 0, 0);
#else
#error "Choose a compile-only test case"
#endif
}
#endif
