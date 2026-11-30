#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct IngestParams_0
{
    uint row_offset_0;
    uint max_rows_0;
    uint substep_0;
    uint chunk_count_0;
    uint record_count_0;
    uint max_bodies_0;
    float h_0;
    uint gate_0;
};

struct EngineBody_natural_0
{
    packed_float4 pos_inv_mass_0;
    packed_float4 rot_0;
    packed_float4 inv_inertia_flags_0;
    packed_float4 vel_sleep_0;
    packed_float4 ang_vel_gen_0;
    packed_float4 initial_pos_0;
    packed_float4 initial_rot_0;
};

struct Record_natural_0
{
    packed_uint4 ids_0;
    packed_float4 point_0;
    packed_float4 impulse_0;
    packed_float4 other_0;
    packed_uint4 key_0;
};

struct EngineContactRow_natural_0
{
    packed_uint4 ids_1;
    packed_float4 normal_pen_0;
    packed_float4 anchor_a_0;
    packed_float4 anchor_b_0;
    packed_float4 t1_lambda_n_0;
    packed_float4 t2_lambda_t1_0;
    packed_float4 kn_kt_lt2_c0t1_0;
    packed_float4 tail_0;
};

struct EngineCollider_natural_0
{
    packed_uint4 ids_2;
    packed_float4 local_pos_0;
    packed_float4 local_rot_0;
    packed_float4 params_0;
};

struct ColliderInfo_natural_0
{
    packed_uint4 a_0;
    packed_float4 b_0;
};

struct PersistentSolverPoint_natural_0
{
    packed_float4 anchor_a_c0n_0;
    packed_float4 anchor_b_c0t1_0;
    packed_float4 lambda_c0t2_0;
    packed_float4 penalty_tag_0;
};

struct PersistentContactMeta_natural_0
{
    packed_uint4 ids_3;
    packed_float4 normal_f_0;
};

struct KernelContext_0
{
    uint device* counters_0;
    IngestParams_0 constant* params_1;
    uint device* row_counts_0;
    uint device* awake_list_0;
    EngineBody_natural_0 device* start_bodies_0;
    EngineBody_natural_0 device* bodies_0;
    Record_natural_0 device* records_0;
    EngineContactRow_natural_0 device* contacts_0;
    EngineCollider_natural_0 device* colliders_0;
    ColliderInfo_natural_0 device* collider_info_0;
    PersistentSolverPoint_natural_0 device* solver_points_0;
    PersistentContactMeta_natural_0 device* contact_meta_0;
    atomic<uint> device* counts_0;
    uint device* sort_0;
    uint device* scan_blocks_0;
    Record_natural_0 device* manifolds_0;
    uint device* gate_1;
    array<uint, int(1024)> threadgroup* g_scan_0;
};

[[kernel]] void ingest_prep_rows(uint3 id_0 [[thread_position_in_grid]], uint device* counters_1 [[buffer(5)]], IngestParams_0 constant* params_2 [[buffer(0)]], uint device* row_counts_1 [[buffer(11)]], uint device* awake_list_1 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_1 [[buffer(4)]], EngineBody_natural_0 device* bodies_1 [[buffer(3)]], Record_natural_0 device* records_1 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_1 [[buffer(1)]], EngineCollider_natural_0 device* colliders_1 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_1 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_1 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_1 [[buffer(15)]], atomic<uint> device* counts_1 [[buffer(10)]], uint device* sort_1 [[buffer(8)]], uint device* scan_blocks_1 [[buffer(12)]], Record_natural_0 device* manifolds_1 [[buffer(9)]], uint device* gate_2 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_0;
    (&kernelContext_0)->counters_0 = counters_1;
    (&kernelContext_0)->params_1 = params_2;
    (&kernelContext_0)->row_counts_0 = row_counts_1;
    (&kernelContext_0)->awake_list_0 = awake_list_1;
    (&kernelContext_0)->start_bodies_0 = start_bodies_1;
    (&kernelContext_0)->bodies_0 = bodies_1;
    (&kernelContext_0)->records_0 = records_1;
    (&kernelContext_0)->contacts_0 = contacts_1;
    (&kernelContext_0)->colliders_0 = colliders_1;
    (&kernelContext_0)->collider_info_0 = collider_info_1;
    (&kernelContext_0)->solver_points_0 = solver_points_1;
    (&kernelContext_0)->contact_meta_0 = contact_meta_1;
    (&kernelContext_0)->counts_0 = counts_1;
    (&kernelContext_0)->sort_0 = sort_1;
    (&kernelContext_0)->scan_blocks_0 = scan_blocks_1;
    (&kernelContext_0)->manifolds_0 = manifolds_1;
    (&kernelContext_0)->gate_1 = gate_2;
    threadgroup array<uint, int(1024)> g_scan_1;
    (&kernelContext_0)->g_scan_0 = &g_scan_1;
    uint _S1 = min(counters_1[int(2)], params_2->max_rows_0);
    *(row_counts_1+params_2->substep_0) = counters_1[int(2)];
    *(row_counts_1+int(512)) = (_S1 + 63U) / 64U;
    *(row_counts_1+int(513)) = 1U;
    *(row_counts_1+int(514)) = 1U;
    return;
}

[[kernel]] void ingest_prep_merge(uint3 id_1 [[thread_position_in_grid]], uint device* counters_2 [[buffer(5)]], IngestParams_0 constant* params_3 [[buffer(0)]], uint device* row_counts_2 [[buffer(11)]], uint device* awake_list_2 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_2 [[buffer(4)]], EngineBody_natural_0 device* bodies_2 [[buffer(3)]], Record_natural_0 device* records_2 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_2 [[buffer(1)]], EngineCollider_natural_0 device* colliders_2 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_2 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_2 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_2 [[buffer(15)]], atomic<uint> device* counts_2 [[buffer(10)]], uint device* sort_2 [[buffer(8)]], uint device* scan_blocks_2 [[buffer(12)]], Record_natural_0 device* manifolds_2 [[buffer(9)]], uint device* gate_3 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_1;
    (&kernelContext_1)->counters_0 = counters_2;
    (&kernelContext_1)->params_1 = params_3;
    (&kernelContext_1)->row_counts_0 = row_counts_2;
    (&kernelContext_1)->awake_list_0 = awake_list_2;
    (&kernelContext_1)->start_bodies_0 = start_bodies_2;
    (&kernelContext_1)->bodies_0 = bodies_2;
    (&kernelContext_1)->records_0 = records_2;
    (&kernelContext_1)->contacts_0 = contacts_2;
    (&kernelContext_1)->colliders_0 = colliders_2;
    (&kernelContext_1)->collider_info_0 = collider_info_2;
    (&kernelContext_1)->solver_points_0 = solver_points_2;
    (&kernelContext_1)->contact_meta_0 = contact_meta_2;
    (&kernelContext_1)->counts_0 = counts_2;
    (&kernelContext_1)->sort_0 = sort_2;
    (&kernelContext_1)->scan_blocks_0 = scan_blocks_2;
    (&kernelContext_1)->manifolds_0 = manifolds_2;
    (&kernelContext_1)->gate_1 = gate_3;
    threadgroup array<uint, int(1024)> g_scan_2;
    (&kernelContext_1)->g_scan_0 = &g_scan_2;
    uint stride_0 = 2U * params_3->max_rows_0;
    uint _S2;
    if(stride_0 > 0U)
    {
        uint _S3 = ((&kernelContext_1)->params_1->record_count_0 + stride_0 - 1U) / stride_0;
        _S2 = _S3;
    }
    else
    {
        _S2 = 0U;
    }
    uint live_records_0 = 0U;
    uint s_0 = 0U;
    for(;;)
    {
        if(s_0 < _S2)
        {
        }
        else
        {
            break;
        }
        uint _S4 = min(*((&kernelContext_1)->row_counts_0+s_0), params_3->max_rows_0);
        if(_S4 > 0U)
        {
            uint end_rec_0 = s_0 * stride_0 + 2U * _S4;
            uint live_records_1;
            if(end_rec_0 > live_records_0)
            {
                live_records_1 = end_rec_0;
            }
            else
            {
                live_records_1 = live_records_0;
            }
            live_records_0 = live_records_1;
        }
        s_0 = s_0 + 1U;
    }
    uint _S5 = min(live_records_0, (&kernelContext_1)->params_1->record_count_0);
    *((&kernelContext_1)->row_counts_0+int(515)) = _S5;
    *((&kernelContext_1)->row_counts_0+int(516)) = (_S5 + 63U) / 64U;
    *((&kernelContext_1)->row_counts_0+int(517)) = 1U;
    *((&kernelContext_1)->row_counts_0+int(518)) = 1U;
    return;
}

[[kernel]] void ingest_prep_awake(uint3 id_2 [[thread_position_in_grid]], uint device* counters_3 [[buffer(5)]], IngestParams_0 constant* params_4 [[buffer(0)]], uint device* row_counts_3 [[buffer(11)]], uint device* awake_list_3 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_3 [[buffer(4)]], EngineBody_natural_0 device* bodies_3 [[buffer(3)]], Record_natural_0 device* records_3 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_3 [[buffer(1)]], EngineCollider_natural_0 device* colliders_3 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_3 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_3 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_3 [[buffer(15)]], atomic<uint> device* counts_3 [[buffer(10)]], uint device* sort_3 [[buffer(8)]], uint device* scan_blocks_3 [[buffer(12)]], Record_natural_0 device* manifolds_3 [[buffer(9)]], uint device* gate_4 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_2;
    (&kernelContext_2)->counters_0 = counters_3;
    (&kernelContext_2)->params_1 = params_4;
    (&kernelContext_2)->row_counts_0 = row_counts_3;
    (&kernelContext_2)->awake_list_0 = awake_list_3;
    (&kernelContext_2)->start_bodies_0 = start_bodies_3;
    (&kernelContext_2)->bodies_0 = bodies_3;
    (&kernelContext_2)->records_0 = records_3;
    (&kernelContext_2)->contacts_0 = contacts_3;
    (&kernelContext_2)->colliders_0 = colliders_3;
    (&kernelContext_2)->collider_info_0 = collider_info_3;
    (&kernelContext_2)->solver_points_0 = solver_points_3;
    (&kernelContext_2)->contact_meta_0 = contact_meta_3;
    (&kernelContext_2)->counts_0 = counts_3;
    (&kernelContext_2)->sort_0 = sort_3;
    (&kernelContext_2)->scan_blocks_0 = scan_blocks_3;
    (&kernelContext_2)->manifolds_0 = manifolds_3;
    (&kernelContext_2)->gate_1 = gate_4;
    threadgroup array<uint, int(1024)> g_scan_3;
    (&kernelContext_2)->g_scan_0 = &g_scan_3;
    *(row_counts_3+int(520)) = (min(counters_3[int(0)], params_4->max_bodies_0) + 63U) / 64U;
    *(row_counts_3+int(521)) = 1U;
    *(row_counts_3+int(522)) = 1U;
    return;
}

[[kernel]] void ingest_copy_awake(uint3 id_3 [[thread_position_in_grid]], uint device* counters_4 [[buffer(5)]], IngestParams_0 constant* params_5 [[buffer(0)]], uint device* row_counts_4 [[buffer(11)]], uint device* awake_list_4 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_4 [[buffer(4)]], EngineBody_natural_0 device* bodies_4 [[buffer(3)]], Record_natural_0 device* records_4 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_4 [[buffer(1)]], EngineCollider_natural_0 device* colliders_4 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_4 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_4 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_4 [[buffer(15)]], atomic<uint> device* counts_4 [[buffer(10)]], uint device* sort_4 [[buffer(8)]], uint device* scan_blocks_4 [[buffer(12)]], Record_natural_0 device* manifolds_4 [[buffer(9)]], uint device* gate_5 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_3;
    (&kernelContext_3)->counters_0 = counters_4;
    (&kernelContext_3)->params_1 = params_5;
    (&kernelContext_3)->row_counts_0 = row_counts_4;
    (&kernelContext_3)->awake_list_0 = awake_list_4;
    (&kernelContext_3)->start_bodies_0 = start_bodies_4;
    (&kernelContext_3)->bodies_0 = bodies_4;
    (&kernelContext_3)->records_0 = records_4;
    (&kernelContext_3)->contacts_0 = contacts_4;
    (&kernelContext_3)->colliders_0 = colliders_4;
    (&kernelContext_3)->collider_info_0 = collider_info_4;
    (&kernelContext_3)->solver_points_0 = solver_points_4;
    (&kernelContext_3)->contact_meta_0 = contact_meta_4;
    (&kernelContext_3)->counts_0 = counts_4;
    (&kernelContext_3)->sort_0 = sort_4;
    (&kernelContext_3)->scan_blocks_0 = scan_blocks_4;
    (&kernelContext_3)->manifolds_0 = manifolds_4;
    (&kernelContext_3)->gate_1 = gate_5;
    threadgroup array<uint, int(1024)> g_scan_4;
    (&kernelContext_3)->g_scan_0 = &g_scan_4;
    uint _S6 = id_3.x;
    if(_S6 >= (min(counters_4[int(0)], params_5->max_bodies_0)))
    {
        return;
    }
    uint b_1 = (&kernelContext_3)->awake_list_0[_S6];
    if(b_1 < (params_5->max_bodies_0))
    {
        *((&kernelContext_3)->start_bodies_0+b_1) = (&kernelContext_3)->bodies_0[b_1];
    }
    return;
}

float3 rotate_q_0(float4 q_0, float3 v_0)
{
    float3 u_0 = q_0.xyz;
    float3 t_0 = float3(2.0f)  * cross(u_0, v_0);
    return v_0 + float3(q_0.w)  * t_0 + cross(u_0, t_0);
}

struct ColliderInfo_0
{
    uint4 a_0;
    float4 b_0;
};

float3 point_velocity_0(const ColliderInfo_0 thread* info_0, uint body_0, float3 p_0, KernelContext_0 thread* kernelContext_4)
{
    if((info_0->a_0.z) != 2U)
    {
        return float3(0.0f) ;
    }
    EngineBody_natural_0 device* _S7 = kernelContext_4->start_bodies_0+body_0;
    return (float4((*_S7).vel_sleep_0) ).xyz + cross((float4((*_S7).ang_vel_gen_0) ).xyz, p_0 - (float4((*_S7).pos_inv_mass_0) ).xyz);
}

float3 to_zup_0(float3 v_1)
{
    return float3(v_1.x, - v_1.z, v_1.y);
}

struct Record_0
{
    uint4 ids_0;
    float4 point_0;
    float4 impulse_0;
    float4 other_0;
    uint4 key_0;
};

[[kernel]] void ingest_rows(uint3 id_4 [[thread_position_in_grid]], uint device* counters_5 [[buffer(5)]], IngestParams_0 constant* params_6 [[buffer(0)]], uint device* row_counts_5 [[buffer(11)]], uint device* awake_list_5 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_5 [[buffer(4)]], EngineBody_natural_0 device* bodies_5 [[buffer(3)]], Record_natural_0 device* records_5 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_5 [[buffer(1)]], EngineCollider_natural_0 device* colliders_5 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_5 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_5 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_5 [[buffer(15)]], atomic<uint> device* counts_5 [[buffer(10)]], uint device* sort_5 [[buffer(8)]], uint device* scan_blocks_5 [[buffer(12)]], Record_natural_0 device* manifolds_5 [[buffer(9)]], uint device* gate_6 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_5;
    (&kernelContext_5)->counters_0 = counters_5;
    (&kernelContext_5)->params_1 = params_6;
    (&kernelContext_5)->row_counts_0 = row_counts_5;
    (&kernelContext_5)->awake_list_0 = awake_list_5;
    (&kernelContext_5)->start_bodies_0 = start_bodies_5;
    (&kernelContext_5)->bodies_0 = bodies_5;
    (&kernelContext_5)->records_0 = records_5;
    (&kernelContext_5)->contacts_0 = contacts_5;
    (&kernelContext_5)->colliders_0 = colliders_5;
    (&kernelContext_5)->collider_info_0 = collider_info_5;
    (&kernelContext_5)->solver_points_0 = solver_points_5;
    (&kernelContext_5)->contact_meta_0 = contact_meta_5;
    (&kernelContext_5)->counts_0 = counts_5;
    (&kernelContext_5)->sort_0 = sort_5;
    (&kernelContext_5)->scan_blocks_0 = scan_blocks_5;
    (&kernelContext_5)->manifolds_0 = manifolds_5;
    (&kernelContext_5)->gate_1 = gate_6;
    threadgroup array<uint, int(1024)> g_scan_5;
    (&kernelContext_5)->g_scan_0 = &g_scan_5;
    uint i_0 = id_4.x;
    if(i_0 >= (params_6->max_rows_0))
    {
        return;
    }
    uint base_0 = 2U * ((&kernelContext_5)->params_1->substep_0 * params_6->max_rows_0 + i_0);
    if(i_0 == 0U)
    {
        *((&kernelContext_5)->row_counts_0+(&kernelContext_5)->params_1->substep_0) = (&kernelContext_5)->counters_0[int(2)];
    }
    if(i_0 >= ((&kernelContext_5)->counters_0)[int(2)])
    {
        return;
    }
    thread Record_0 none_0;
    (&none_0)->ids_0 = uint4(4294967295U, 4294967295U, base_0, 0U);
    float4 _S8 = float4(0.0f) ;
    (&none_0)->point_0 = _S8;
    (&none_0)->impulse_0 = _S8;
    (&none_0)->other_0 = _S8;
    (&none_0)->key_0 = uint4(int4(int(0)) );
    Record_natural_0 device* _S9 = (&kernelContext_5)->records_0+base_0;
    _S9->ids_0 = packed_uint4(none_0.ids_0) ;
    _S9->point_0 = packed_float4(none_0.point_0) ;
    _S9->impulse_0 = packed_float4(none_0.impulse_0) ;
    _S9->other_0 = packed_float4(none_0.other_0) ;
    _S9->key_0 = packed_uint4(none_0.key_0) ;
    uint _S10 = base_0 + 1U;
    (&none_0)->ids_0.z = _S10;
    Record_natural_0 device* _S11 = (&kernelContext_5)->records_0+_S10;
    _S11->ids_0 = packed_uint4(none_0.ids_0) ;
    _S11->point_0 = packed_float4(none_0.point_0) ;
    _S11->impulse_0 = packed_float4(none_0.impulse_0) ;
    _S11->other_0 = packed_float4(none_0.other_0) ;
    _S11->key_0 = packed_uint4(none_0.key_0) ;
    EngineContactRow_natural_0 c_0 = (&kernelContext_5)->contacts_0[(&kernelContext_5)->params_1->row_offset_0 + i_0];
    uint4 _S12 = uint4(c_0.ids_1) ;
    if((_S12.w) == 0U)
    {
        return;
    }
    float3 n_0 = (float4(c_0.normal_pen_0) ).xyz;
    float4 _S13 = float4(c_0.t1_lambda_n_0) ;
    float4 _S14 = float4(c_0.t2_lambda_t1_0) ;
    float3 jb_0 = - (n_0 * float3(_S13.w)  + _S13.xyz * float3(_S14.w)  + _S14.xyz * float3((float4(c_0.kn_kt_lt2_c0t1_0) ).z) ) * float3((&kernelContext_5)->params_1->h_0) ;
    bool _S15;
    if(all(jb_0 == (float3(0.0f) )))
    {
        _S15 = true;
    }
    else
    {
        _S15 = any(isnan(jb_0));
    }
    if(_S15)
    {
        _S15 = true;
    }
    else
    {
        _S15 = any(isinf(jb_0));
    }
    if(_S15)
    {
        return;
    }
    uint _S16 = _S12.x;
    uint _S17 = _S12.y;
    uint _S18 = (uint4((&kernelContext_5)->colliders_0[_S16].ids_2) ).x;
    EngineBody_natural_0 ba_0 = (&kernelContext_5)->bodies_0[_S18];
    uint _S19 = (uint4((&kernelContext_5)->colliders_0[_S17].ids_2) ).x;
    EngineBody_natural_0 bb_0 = (&kernelContext_5)->bodies_0[_S19];
    float3 _S20 = ((float4(ba_0.pos_inv_mass_0) ).xyz + rotate_q_0(float4(ba_0.rot_0) , (float4(c_0.anchor_a_0) ).xyz) + ((float4(bb_0.pos_inv_mass_0) ).xyz + rotate_q_0(float4(bb_0.rot_0) , (float4(c_0.anchor_b_0) ).xyz))) * float3(0.5f) ;
    ColliderInfo_natural_0 _S21 = (&kernelContext_5)->collider_info_0[_S16];
    uint4 _S22 = uint4(_S21.a_0) ;
    float4 _S23 = float4(_S21.b_0) ;
    ColliderInfo_natural_0 _S24 = (&kernelContext_5)->collider_info_0[_S17];
    uint4 _S25 = uint4(_S24.a_0) ;
    float4 _S26 = float4(_S24.b_0) ;
    uint side_0 = 0U;
    for(;;)
    {
        if(side_0 < 2U)
        {
        }
        else
        {
            break;
        }
        bool _S27 = side_0 == 0U;
        ColliderInfo_0 mine_0;
        if(_S27)
        {
            (&mine_0)->a_0 = _S22;
            (&mine_0)->b_0 = _S23;
        }
        else
        {
            (&mine_0)->a_0 = _S25;
            (&mine_0)->b_0 = _S26;
        }
        ColliderInfo_0 other_1;
        if(_S27)
        {
            (&other_1)->a_0 = _S25;
            (&other_1)->b_0 = _S26;
        }
        else
        {
            (&other_1)->a_0 = _S22;
            (&other_1)->b_0 = _S23;
        }
        uint mine_body_0;
        if(_S27)
        {
            mine_body_0 = _S18;
        }
        else
        {
            mine_body_0 = _S19;
        }
        uint other_body_0;
        if(_S27)
        {
            other_body_0 = _S19;
        }
        else
        {
            other_body_0 = _S18;
        }
        ColliderInfo_0 _S28 = mine_0;
        uint _S29 = mine_0.a_0.x;
        if(_S29 == 4294967295U)
        {
            _S15 = true;
        }
        else
        {
            _S15 = (_S28.a_0.w) == 0U;
        }
        bool _S30;
        if(_S15)
        {
            _S30 = true;
        }
        else
        {
            _S30 = (other_1.a_0.z) == 0U;
        }
        if(_S30)
        {
            side_0 = side_0 + 1U;
            continue;
        }
        float3 j_0;
        if(_S27)
        {
            j_0 = - jb_0;
        }
        else
        {
            j_0 = jb_0;
        }
        float3 push_0;
        if(_S27)
        {
            push_0 = - n_0;
        }
        else
        {
            push_0 = n_0;
        }
        thread ColliderInfo_0 _S31 = other_1;
        float3 _S32 = point_velocity_0(&_S31, other_body_0, _S20, &kernelContext_5);
        thread ColliderInfo_0 _S33 = mine_0;
        float3 _S34 = point_velocity_0(&_S33, mine_body_0, _S20, &kernelContext_5);
        float _S35 = max(dot(_S32 - _S34, push_0), 0.0f);
        thread Record_0 r_0;
        ColliderInfo_0 _S36 = other_1;
        uint _S37;
        if((other_1.a_0.z) == 2U)
        {
            _S37 = _S36.a_0.y;
        }
        else
        {
            _S37 = 4294967295U;
        }
        uint _S38 = base_0 + side_0;
        (&r_0)->ids_0 = uint4(_S29, _S37, _S38, 1U);
        float3 jz_0 = to_zup_0(j_0);
        (&r_0)->point_0 = float4(to_zup_0(_S20), length(jz_0));
        (&r_0)->impulse_0 = float4(jz_0, _S35);
        (&r_0)->other_0 = other_1.b_0;
        uint _S39 = (&kernelContext_5)->params_1->substep_0;
        uint _S40;
        if(_S27)
        {
            _S40 = _S16;
        }
        else
        {
            _S40 = _S17;
        }
        uint _S41;
        if(_S27)
        {
            _S41 = _S17;
        }
        else
        {
            _S41 = _S16;
        }
        (&r_0)->key_0 = uint4(_S39, _S40, _S41, 2U * _S12.z + side_0);
        Record_natural_0 device* _S42 = (&kernelContext_5)->records_0+_S38;
        _S42->ids_0 = packed_uint4(r_0.ids_0) ;
        _S42->point_0 = packed_float4(r_0.point_0) ;
        _S42->impulse_0 = packed_float4(r_0.impulse_0) ;
        _S42->other_0 = packed_float4(r_0.other_0) ;
        _S42->key_0 = packed_uint4(r_0.key_0) ;
        side_0 = side_0 + 1U;
    }
    return;
}

[[kernel]] void ingest_rows_persistent(uint3 id_5 [[thread_position_in_grid]], uint device* counters_6 [[buffer(5)]], IngestParams_0 constant* params_7 [[buffer(0)]], uint device* row_counts_6 [[buffer(11)]], uint device* awake_list_6 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_6 [[buffer(4)]], EngineBody_natural_0 device* bodies_6 [[buffer(3)]], Record_natural_0 device* records_6 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_6 [[buffer(1)]], EngineCollider_natural_0 device* colliders_6 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_6 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_6 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_6 [[buffer(15)]], atomic<uint> device* counts_6 [[buffer(10)]], uint device* sort_6 [[buffer(8)]], uint device* scan_blocks_6 [[buffer(12)]], Record_natural_0 device* manifolds_6 [[buffer(9)]], uint device* gate_7 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_6;
    (&kernelContext_6)->counters_0 = counters_6;
    (&kernelContext_6)->params_1 = params_7;
    (&kernelContext_6)->row_counts_0 = row_counts_6;
    (&kernelContext_6)->awake_list_0 = awake_list_6;
    (&kernelContext_6)->start_bodies_0 = start_bodies_6;
    (&kernelContext_6)->bodies_0 = bodies_6;
    (&kernelContext_6)->records_0 = records_6;
    (&kernelContext_6)->contacts_0 = contacts_6;
    (&kernelContext_6)->colliders_0 = colliders_6;
    (&kernelContext_6)->collider_info_0 = collider_info_6;
    (&kernelContext_6)->solver_points_0 = solver_points_6;
    (&kernelContext_6)->contact_meta_0 = contact_meta_6;
    (&kernelContext_6)->counts_0 = counts_6;
    (&kernelContext_6)->sort_0 = sort_6;
    (&kernelContext_6)->scan_blocks_0 = scan_blocks_6;
    (&kernelContext_6)->manifolds_0 = manifolds_6;
    (&kernelContext_6)->gate_1 = gate_7;
    threadgroup array<uint, int(1024)> g_scan_6;
    (&kernelContext_6)->g_scan_0 = &g_scan_6;
    uint i_1 = id_5.x;
    if(i_1 >= (params_7->max_rows_0))
    {
        return;
    }
    uint base_1 = 2U * ((&kernelContext_6)->params_1->substep_0 * params_7->max_rows_0 + i_1);
    if(i_1 == 0U)
    {
        *((&kernelContext_6)->row_counts_0+(&kernelContext_6)->params_1->substep_0) = (&kernelContext_6)->counters_0[int(2)];
    }
    if(i_1 >= ((&kernelContext_6)->counters_0)[int(2)])
    {
        return;
    }
    thread Record_0 none_1;
    (&none_1)->ids_0 = uint4(4294967295U, 4294967295U, base_1, 0U);
    float4 _S43 = float4(0.0f) ;
    (&none_1)->point_0 = _S43;
    (&none_1)->impulse_0 = _S43;
    (&none_1)->other_0 = _S43;
    (&none_1)->key_0 = uint4(int4(int(0)) );
    Record_natural_0 device* _S44 = (&kernelContext_6)->records_0+base_1;
    _S44->ids_0 = packed_uint4(none_1.ids_0) ;
    _S44->point_0 = packed_float4(none_1.point_0) ;
    _S44->impulse_0 = packed_float4(none_1.impulse_0) ;
    _S44->other_0 = packed_float4(none_1.other_0) ;
    _S44->key_0 = packed_uint4(none_1.key_0) ;
    uint _S45 = base_1 + 1U;
    (&none_1)->ids_0.z = _S45;
    Record_natural_0 device* _S46 = (&kernelContext_6)->records_0+_S45;
    _S46->ids_0 = packed_uint4(none_1.ids_0) ;
    _S46->point_0 = packed_float4(none_1.point_0) ;
    _S46->impulse_0 = packed_float4(none_1.impulse_0) ;
    _S46->other_0 = packed_float4(none_1.other_0) ;
    _S46->key_0 = packed_uint4(none_1.key_0) ;
    uint row_0 = (&kernelContext_6)->params_1->row_offset_0 + i_1;
    PersistentSolverPoint_natural_0 pt_0 = (&kernelContext_6)->solver_points_0[row_0];
    if(((as_type<uint>(((float4(pt_0.penalty_tag_0) ).w))) & 536870911U) == 0U)
    {
        return;
    }
    PersistentContactMeta_natural_0 meta_0 = (&kernelContext_6)->contact_meta_0[row_0];
    float3 n_1 = (float4(meta_0.normal_f_0) ).xyz;
    float3 ref_a_0;
    if((abs(n_1.x)) < 0.89999997615814209f)
    {
        ref_a_0 = float3(1.0f, 0.0f, 0.0f);
    }
    else
    {
        ref_a_0 = float3(0.0f, 1.0f, 0.0f);
    }
    float3 t1_0 = normalize(cross(n_1, ref_a_0));
    float4 _S47 = float4(pt_0.lambda_c0t2_0) ;
    float3 jb_1 = - (n_1 * float3(_S47.x)  + t1_0 * float3(_S47.y)  + cross(n_1, t1_0) * float3(_S47.z) ) * float3((&kernelContext_6)->params_1->h_0) ;
    bool _S48;
    if(all(jb_1 == (float3(0.0f) )))
    {
        _S48 = true;
    }
    else
    {
        _S48 = any(isnan(jb_1));
    }
    if(_S48)
    {
        _S48 = true;
    }
    else
    {
        _S48 = any(isinf(jb_1));
    }
    if(_S48)
    {
        return;
    }
    uint4 _S49 = uint4(meta_0.ids_3) ;
    uint _S50 = _S49.x;
    uint _S51 = _S49.y;
    uint _S52 = (uint4((&kernelContext_6)->colliders_0[_S50].ids_2) ).x;
    EngineBody_natural_0 ba_1 = (&kernelContext_6)->bodies_0[_S52];
    uint _S53 = (uint4((&kernelContext_6)->colliders_0[_S51].ids_2) ).x;
    EngineBody_natural_0 bb_1 = (&kernelContext_6)->bodies_0[_S53];
    float3 _S54 = ((float4(ba_1.pos_inv_mass_0) ).xyz + rotate_q_0(float4(ba_1.rot_0) , (float4(pt_0.anchor_a_c0n_0) ).xyz) + ((float4(bb_1.pos_inv_mass_0) ).xyz + rotate_q_0(float4(bb_1.rot_0) , (float4(pt_0.anchor_b_c0t1_0) ).xyz))) * float3(0.5f) ;
    ColliderInfo_natural_0 _S55 = (&kernelContext_6)->collider_info_0[_S50];
    uint4 _S56 = uint4(_S55.a_0) ;
    float4 _S57 = float4(_S55.b_0) ;
    ColliderInfo_natural_0 _S58 = (&kernelContext_6)->collider_info_0[_S51];
    uint4 _S59 = uint4(_S58.a_0) ;
    float4 _S60 = float4(_S58.b_0) ;
    uint side_1 = 0U;
    for(;;)
    {
        if(side_1 < 2U)
        {
        }
        else
        {
            break;
        }
        bool _S61 = side_1 == 0U;
        ColliderInfo_0 mine_1;
        if(_S61)
        {
            (&mine_1)->a_0 = _S56;
            (&mine_1)->b_0 = _S57;
        }
        else
        {
            (&mine_1)->a_0 = _S59;
            (&mine_1)->b_0 = _S60;
        }
        ColliderInfo_0 other_2;
        if(_S61)
        {
            (&other_2)->a_0 = _S59;
            (&other_2)->b_0 = _S60;
        }
        else
        {
            (&other_2)->a_0 = _S56;
            (&other_2)->b_0 = _S57;
        }
        uint mine_body_1;
        if(_S61)
        {
            mine_body_1 = _S52;
        }
        else
        {
            mine_body_1 = _S53;
        }
        uint other_body_1;
        if(_S61)
        {
            other_body_1 = _S53;
        }
        else
        {
            other_body_1 = _S52;
        }
        ColliderInfo_0 _S62 = mine_1;
        uint _S63 = mine_1.a_0.x;
        if(_S63 == 4294967295U)
        {
            _S48 = true;
        }
        else
        {
            _S48 = (_S62.a_0.w) == 0U;
        }
        bool _S64;
        if(_S48)
        {
            _S64 = true;
        }
        else
        {
            _S64 = (other_2.a_0.z) == 0U;
        }
        if(_S64)
        {
            side_1 = side_1 + 1U;
            continue;
        }
        float3 j_1;
        if(_S61)
        {
            j_1 = - jb_1;
        }
        else
        {
            j_1 = jb_1;
        }
        float3 push_1;
        if(_S61)
        {
            push_1 = - n_1;
        }
        else
        {
            push_1 = n_1;
        }
        thread ColliderInfo_0 _S65 = other_2;
        float3 _S66 = point_velocity_0(&_S65, other_body_1, _S54, &kernelContext_6);
        thread ColliderInfo_0 _S67 = mine_1;
        float3 _S68 = point_velocity_0(&_S67, mine_body_1, _S54, &kernelContext_6);
        float _S69 = max(dot(_S66 - _S68, push_1), 0.0f);
        thread Record_0 r_1;
        ColliderInfo_0 _S70 = other_2;
        uint _S71;
        if((other_2.a_0.z) == 2U)
        {
            _S71 = _S70.a_0.y;
        }
        else
        {
            _S71 = 4294967295U;
        }
        uint _S72 = base_1 + side_1;
        (&r_1)->ids_0 = uint4(_S63, _S71, _S72, 1U);
        float3 jz_1 = to_zup_0(j_1);
        (&r_1)->point_0 = float4(to_zup_0(_S54), length(jz_1));
        (&r_1)->impulse_0 = float4(jz_1, _S69);
        (&r_1)->other_0 = other_2.b_0;
        uint _S73 = (&kernelContext_6)->params_1->substep_0;
        uint _S74;
        if(_S61)
        {
            _S74 = _S50;
        }
        else
        {
            _S74 = _S51;
        }
        uint _S75;
        if(_S61)
        {
            _S75 = _S51;
        }
        else
        {
            _S75 = _S50;
        }
        (&r_1)->key_0 = uint4(_S73, _S74, _S75, 2U * _S49.z + side_1);
        Record_natural_0 device* _S76 = (&kernelContext_6)->records_0+_S72;
        _S76->ids_0 = packed_uint4(r_1.ids_0) ;
        _S76->point_0 = packed_float4(r_1.point_0) ;
        _S76->impulse_0 = packed_float4(r_1.impulse_0) ;
        _S76->other_0 = packed_float4(r_1.other_0) ;
        _S76->key_0 = packed_uint4(r_1.key_0) ;
        side_1 = side_1 + 1U;
    }
    return;
}

[[kernel]] void ingest_clear(uint3 id_6 [[thread_position_in_grid]], uint device* counters_7 [[buffer(5)]], IngestParams_0 constant* params_8 [[buffer(0)]], uint device* row_counts_7 [[buffer(11)]], uint device* awake_list_7 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_7 [[buffer(4)]], EngineBody_natural_0 device* bodies_7 [[buffer(3)]], Record_natural_0 device* records_7 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_7 [[buffer(1)]], EngineCollider_natural_0 device* colliders_7 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_7 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_7 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_7 [[buffer(15)]], atomic<uint> device* counts_7 [[buffer(10)]], uint device* sort_7 [[buffer(8)]], uint device* scan_blocks_7 [[buffer(12)]], Record_natural_0 device* manifolds_7 [[buffer(9)]], uint device* gate_8 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_7;
    (&kernelContext_7)->counters_0 = counters_7;
    (&kernelContext_7)->params_1 = params_8;
    (&kernelContext_7)->row_counts_0 = row_counts_7;
    (&kernelContext_7)->awake_list_0 = awake_list_7;
    (&kernelContext_7)->start_bodies_0 = start_bodies_7;
    (&kernelContext_7)->bodies_0 = bodies_7;
    (&kernelContext_7)->records_0 = records_7;
    (&kernelContext_7)->contacts_0 = contacts_7;
    (&kernelContext_7)->colliders_0 = colliders_7;
    (&kernelContext_7)->collider_info_0 = collider_info_7;
    (&kernelContext_7)->solver_points_0 = solver_points_7;
    (&kernelContext_7)->contact_meta_0 = contact_meta_7;
    (&kernelContext_7)->counts_0 = counts_7;
    (&kernelContext_7)->sort_0 = sort_7;
    (&kernelContext_7)->scan_blocks_0 = scan_blocks_7;
    (&kernelContext_7)->manifolds_0 = manifolds_7;
    (&kernelContext_7)->gate_1 = gate_8;
    threadgroup array<uint, int(1024)> g_scan_7;
    (&kernelContext_7)->g_scan_0 = &g_scan_7;
    uint _S77 = id_6.x;
    if(_S77 < (2U * params_8->chunk_count_0))
    {
        atomic_store_explicit((&kernelContext_7)->counts_0+_S77, 0U, memory_order_relaxed);
    }
    return;
}

bool record_live_0(uint slot_0, KernelContext_0 thread* kernelContext_8)
{
    uint per_0 = 2U * kernelContext_8->params_1->max_rows_0;
    uint _S78 = slot_0 % per_0;
    uint _S79 = _S78 / 2U;
    uint _S80 = slot_0 / per_0;
    return _S79 < (*(kernelContext_8->row_counts_0+_S80));
}

[[kernel]] void ingest_count(uint3 id_7 [[thread_position_in_grid]], uint device* counters_8 [[buffer(5)]], IngestParams_0 constant* params_9 [[buffer(0)]], uint device* row_counts_8 [[buffer(11)]], uint device* awake_list_8 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_8 [[buffer(4)]], EngineBody_natural_0 device* bodies_8 [[buffer(3)]], Record_natural_0 device* records_8 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_8 [[buffer(1)]], EngineCollider_natural_0 device* colliders_8 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_8 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_8 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_8 [[buffer(15)]], atomic<uint> device* counts_8 [[buffer(10)]], uint device* sort_8 [[buffer(8)]], uint device* scan_blocks_8 [[buffer(12)]], Record_natural_0 device* manifolds_8 [[buffer(9)]], uint device* gate_9 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_9;
    (&kernelContext_9)->counters_0 = counters_8;
    (&kernelContext_9)->params_1 = params_9;
    (&kernelContext_9)->row_counts_0 = row_counts_8;
    (&kernelContext_9)->awake_list_0 = awake_list_8;
    (&kernelContext_9)->start_bodies_0 = start_bodies_8;
    (&kernelContext_9)->bodies_0 = bodies_8;
    (&kernelContext_9)->records_0 = records_8;
    (&kernelContext_9)->contacts_0 = contacts_8;
    (&kernelContext_9)->colliders_0 = colliders_8;
    (&kernelContext_9)->collider_info_0 = collider_info_8;
    (&kernelContext_9)->solver_points_0 = solver_points_8;
    (&kernelContext_9)->contact_meta_0 = contact_meta_8;
    (&kernelContext_9)->counts_0 = counts_8;
    (&kernelContext_9)->sort_0 = sort_8;
    (&kernelContext_9)->scan_blocks_0 = scan_blocks_8;
    (&kernelContext_9)->manifolds_0 = manifolds_8;
    (&kernelContext_9)->gate_1 = gate_9;
    threadgroup array<uint, int(1024)> g_scan_8;
    (&kernelContext_9)->g_scan_0 = &g_scan_8;
    uint _S81 = id_7.x;
    bool _S82;
    if(_S81 >= (params_9->record_count_0))
    {
        _S82 = true;
    }
    else
    {
        bool _S83 = record_live_0(_S81, &kernelContext_9);
        _S82 = !_S83;
    }
    if(_S82)
    {
        return;
    }
    uint4 _S84 = uint4((*((&kernelContext_9)->records_0+_S81)).ids_0) ;
    if((_S84.w) != 0U)
    {
        uint _S85 = atomic_fetch_add_explicit((&kernelContext_9)->counts_0+_S84.x, 1U, memory_order_relaxed);
    }
    return;
}

void group_scan_0(uint tid_0, KernelContext_0 thread* kernelContext_10)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step_0 = 1U;
    for(;;)
    {
        if(step_0 < 1024U)
        {
        }
        else
        {
            break;
        }
        uint add_0;
        if(tid_0 >= step_0)
        {
            add_0 = (*kernelContext_10->g_scan_0)[tid_0 - step_0];
        }
        else
        {
            add_0 = 0U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        (*kernelContext_10->g_scan_0)[tid_0] = (*kernelContext_10->g_scan_0)[tid_0] + add_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step_0 = step_0 << 1U;
    }
    return;
}

[[kernel]] void ingest_scan(uint3 thread_0 [[thread_position_in_threadgroup]], uint3 group_0 [[threadgroup_position_in_grid]], uint device* counters_9 [[buffer(5)]], IngestParams_0 constant* params_10 [[buffer(0)]], uint device* row_counts_9 [[buffer(11)]], uint device* awake_list_9 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_9 [[buffer(4)]], EngineBody_natural_0 device* bodies_9 [[buffer(3)]], Record_natural_0 device* records_9 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_9 [[buffer(1)]], EngineCollider_natural_0 device* colliders_9 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_9 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_9 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_9 [[buffer(15)]], atomic<uint> device* counts_9 [[buffer(10)]], uint device* sort_9 [[buffer(8)]], uint device* scan_blocks_9 [[buffer(12)]], Record_natural_0 device* manifolds_9 [[buffer(9)]], uint device* gate_10 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_11;
    (&kernelContext_11)->counters_0 = counters_9;
    (&kernelContext_11)->params_1 = params_10;
    (&kernelContext_11)->row_counts_0 = row_counts_9;
    (&kernelContext_11)->awake_list_0 = awake_list_9;
    (&kernelContext_11)->start_bodies_0 = start_bodies_9;
    (&kernelContext_11)->bodies_0 = bodies_9;
    (&kernelContext_11)->records_0 = records_9;
    (&kernelContext_11)->contacts_0 = contacts_9;
    (&kernelContext_11)->colliders_0 = colliders_9;
    (&kernelContext_11)->collider_info_0 = collider_info_9;
    (&kernelContext_11)->solver_points_0 = solver_points_9;
    (&kernelContext_11)->contact_meta_0 = contact_meta_9;
    (&kernelContext_11)->counts_0 = counts_9;
    (&kernelContext_11)->sort_0 = sort_9;
    (&kernelContext_11)->scan_blocks_0 = scan_blocks_9;
    (&kernelContext_11)->manifolds_0 = manifolds_9;
    (&kernelContext_11)->gate_1 = gate_10;
    threadgroup array<uint, int(1024)> g_scan_9;
    (&kernelContext_11)->g_scan_0 = &g_scan_9;
    uint tid_1 = thread_0.x;
    uint _S86 = group_0.x;
    uint k_0 = _S86 * 1024U + tid_1;
    bool _S87 = k_0 < (params_10->chunk_count_0);
    uint v_2;
    if(_S87)
    {
        uint _S88 = atomic_load_explicit((&kernelContext_11)->counts_0+k_0, memory_order_relaxed);
        v_2 = _S88;
    }
    else
    {
        v_2 = 0U;
    }
    (*(&kernelContext_11)->g_scan_0)[tid_1] = v_2;
    group_scan_0(tid_1, &kernelContext_11);
    if(_S87)
    {
        *((&kernelContext_11)->sort_0+k_0) = (*(&kernelContext_11)->g_scan_0)[tid_1] - v_2;
    }
    if(tid_1 == 1023U)
    {
        *((&kernelContext_11)->scan_blocks_0+_S86) = (*(&kernelContext_11)->g_scan_0)[int(1023)];
    }
    return;
}

[[kernel]] void ingest_scan_blocks(uint3 thread_1 [[thread_position_in_threadgroup]], uint device* counters_10 [[buffer(5)]], IngestParams_0 constant* params_11 [[buffer(0)]], uint device* row_counts_10 [[buffer(11)]], uint device* awake_list_10 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_10 [[buffer(4)]], EngineBody_natural_0 device* bodies_10 [[buffer(3)]], Record_natural_0 device* records_10 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_10 [[buffer(1)]], EngineCollider_natural_0 device* colliders_10 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_10 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_10 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_10 [[buffer(15)]], atomic<uint> device* counts_10 [[buffer(10)]], uint device* sort_10 [[buffer(8)]], uint device* scan_blocks_10 [[buffer(12)]], Record_natural_0 device* manifolds_10 [[buffer(9)]], uint device* gate_11 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_12;
    (&kernelContext_12)->counters_0 = counters_10;
    (&kernelContext_12)->params_1 = params_11;
    (&kernelContext_12)->row_counts_0 = row_counts_10;
    (&kernelContext_12)->awake_list_0 = awake_list_10;
    (&kernelContext_12)->start_bodies_0 = start_bodies_10;
    (&kernelContext_12)->bodies_0 = bodies_10;
    (&kernelContext_12)->records_0 = records_10;
    (&kernelContext_12)->contacts_0 = contacts_10;
    (&kernelContext_12)->colliders_0 = colliders_10;
    (&kernelContext_12)->collider_info_0 = collider_info_10;
    (&kernelContext_12)->solver_points_0 = solver_points_10;
    (&kernelContext_12)->contact_meta_0 = contact_meta_10;
    (&kernelContext_12)->counts_0 = counts_10;
    (&kernelContext_12)->sort_0 = sort_10;
    (&kernelContext_12)->scan_blocks_0 = scan_blocks_10;
    (&kernelContext_12)->manifolds_0 = manifolds_10;
    (&kernelContext_12)->gate_1 = gate_11;
    threadgroup array<uint, int(1024)> g_scan_10;
    (&kernelContext_12)->g_scan_0 = &g_scan_10;
    uint tid_2 = thread_1.x;
    uint _S89 = (params_11->chunk_count_0 + 1023U) / 1024U;
    uint base_2 = 0U;
    uint carry_0 = 0U;
    for(;;)
    {
        if(base_2 < _S89)
        {
        }
        else
        {
            break;
        }
        uint b_2 = base_2 + tid_2;
        bool _S90 = b_2 < _S89;
        uint v_3;
        if(_S90)
        {
            v_3 = *((&kernelContext_12)->scan_blocks_0+b_2);
        }
        else
        {
            v_3 = 0U;
        }
        (*(&kernelContext_12)->g_scan_0)[tid_2] = v_3;
        group_scan_0(tid_2, &kernelContext_12);
        if(_S90)
        {
            *((&kernelContext_12)->scan_blocks_0+b_2) = carry_0 + (*(&kernelContext_12)->g_scan_0)[tid_2] - v_3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry_1 = carry_0 + (*(&kernelContext_12)->g_scan_0)[int(1023)];
        base_2 = base_2 + 1024U;
        carry_0 = carry_1;
    }
    if(tid_2 == 0U)
    {
        *((&kernelContext_12)->sort_0+params_11->chunk_count_0) = carry_0;
    }
    return;
}

[[kernel]] void ingest_scan_add(uint3 id_8 [[thread_position_in_grid]], uint device* counters_11 [[buffer(5)]], IngestParams_0 constant* params_12 [[buffer(0)]], uint device* row_counts_11 [[buffer(11)]], uint device* awake_list_11 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_11 [[buffer(4)]], EngineBody_natural_0 device* bodies_11 [[buffer(3)]], Record_natural_0 device* records_11 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_11 [[buffer(1)]], EngineCollider_natural_0 device* colliders_11 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_11 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_11 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_11 [[buffer(15)]], atomic<uint> device* counts_11 [[buffer(10)]], uint device* sort_11 [[buffer(8)]], uint device* scan_blocks_11 [[buffer(12)]], Record_natural_0 device* manifolds_11 [[buffer(9)]], uint device* gate_12 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_13;
    (&kernelContext_13)->counters_0 = counters_11;
    (&kernelContext_13)->params_1 = params_12;
    (&kernelContext_13)->row_counts_0 = row_counts_11;
    (&kernelContext_13)->awake_list_0 = awake_list_11;
    (&kernelContext_13)->start_bodies_0 = start_bodies_11;
    (&kernelContext_13)->bodies_0 = bodies_11;
    (&kernelContext_13)->records_0 = records_11;
    (&kernelContext_13)->contacts_0 = contacts_11;
    (&kernelContext_13)->colliders_0 = colliders_11;
    (&kernelContext_13)->collider_info_0 = collider_info_11;
    (&kernelContext_13)->solver_points_0 = solver_points_11;
    (&kernelContext_13)->contact_meta_0 = contact_meta_11;
    (&kernelContext_13)->counts_0 = counts_11;
    (&kernelContext_13)->sort_0 = sort_11;
    (&kernelContext_13)->scan_blocks_0 = scan_blocks_11;
    (&kernelContext_13)->manifolds_0 = manifolds_11;
    (&kernelContext_13)->gate_1 = gate_12;
    threadgroup array<uint, int(1024)> g_scan_11;
    (&kernelContext_13)->g_scan_0 = &g_scan_11;
    uint k_1 = id_8.x;
    if(k_1 < (params_12->chunk_count_0))
    {
        uint device* _S91 = (&kernelContext_13)->sort_0+k_1;
        *_S91 = *_S91 + *((&kernelContext_13)->scan_blocks_0+k_1 / 1024U);
    }
    return;
}

[[kernel]] void ingest_scatter(uint3 id_9 [[thread_position_in_grid]], uint device* counters_12 [[buffer(5)]], IngestParams_0 constant* params_13 [[buffer(0)]], uint device* row_counts_12 [[buffer(11)]], uint device* awake_list_12 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_12 [[buffer(4)]], EngineBody_natural_0 device* bodies_12 [[buffer(3)]], Record_natural_0 device* records_12 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_12 [[buffer(1)]], EngineCollider_natural_0 device* colliders_12 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_12 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_12 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_12 [[buffer(15)]], atomic<uint> device* counts_12 [[buffer(10)]], uint device* sort_12 [[buffer(8)]], uint device* scan_blocks_12 [[buffer(12)]], Record_natural_0 device* manifolds_12 [[buffer(9)]], uint device* gate_13 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_14;
    (&kernelContext_14)->counters_0 = counters_12;
    (&kernelContext_14)->params_1 = params_13;
    (&kernelContext_14)->row_counts_0 = row_counts_12;
    (&kernelContext_14)->awake_list_0 = awake_list_12;
    (&kernelContext_14)->start_bodies_0 = start_bodies_12;
    (&kernelContext_14)->bodies_0 = bodies_12;
    (&kernelContext_14)->records_0 = records_12;
    (&kernelContext_14)->contacts_0 = contacts_12;
    (&kernelContext_14)->colliders_0 = colliders_12;
    (&kernelContext_14)->collider_info_0 = collider_info_12;
    (&kernelContext_14)->solver_points_0 = solver_points_12;
    (&kernelContext_14)->contact_meta_0 = contact_meta_12;
    (&kernelContext_14)->counts_0 = counts_12;
    (&kernelContext_14)->sort_0 = sort_12;
    (&kernelContext_14)->scan_blocks_0 = scan_blocks_12;
    (&kernelContext_14)->manifolds_0 = manifolds_12;
    (&kernelContext_14)->gate_1 = gate_13;
    threadgroup array<uint, int(1024)> g_scan_12;
    (&kernelContext_14)->g_scan_0 = &g_scan_12;
    uint _S92 = id_9.x;
    bool _S93;
    if(_S92 >= (params_13->record_count_0))
    {
        _S93 = true;
    }
    else
    {
        bool _S94 = record_live_0(_S92, &kernelContext_14);
        _S93 = !_S94;
    }
    if(_S93)
    {
        return;
    }
    uint4 _S95 = uint4((*((&kernelContext_14)->records_0+_S92)).ids_0) ;
    if((_S95.w) == 0U)
    {
        return;
    }
    uint n_2 = (&kernelContext_14)->params_1->chunk_count_0;
    uint _S96 = _S95.x;
    uint at_0 = atomic_fetch_add_explicit((&kernelContext_14)->counts_0+((&kernelContext_14)->params_1->chunk_count_0 + _S96), 1U, memory_order_relaxed);
    *((&kernelContext_14)->sort_0+(2U * n_2 + 1U + *((&kernelContext_14)->sort_0+_S96) + at_0)) = _S92;
    return;
}

bool record_before_0(uint a_1, uint b_3, KernelContext_0 thread* kernelContext_15)
{
    uint4 _S97 = uint4((kernelContext_15->records_0+a_1)->key_0) ;
    uint4 _S98 = uint4((kernelContext_15->records_0+b_3)->key_0) ;
    uint q_1 = 0U;
    for(;;)
    {
        if(q_1 < 4U)
        {
        }
        else
        {
            break;
        }
        uint _S99 = q_1;
        uint _S100 = q_1;
        if((_S97[q_1]) != (_S98[q_1]))
        {
            return (_S97[_S99]) < (_S98[_S100]);
        }
        q_1 = q_1 + 1U;
    }
    return a_1 < b_3;
}

[[kernel]] void ingest_merge(uint3 id_10 [[thread_position_in_grid]], uint device* counters_13 [[buffer(5)]], IngestParams_0 constant* params_14 [[buffer(0)]], uint device* row_counts_13 [[buffer(11)]], uint device* awake_list_13 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_13 [[buffer(4)]], EngineBody_natural_0 device* bodies_13 [[buffer(3)]], Record_natural_0 device* records_13 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_13 [[buffer(1)]], EngineCollider_natural_0 device* colliders_13 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_13 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_13 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_13 [[buffer(15)]], atomic<uint> device* counts_13 [[buffer(10)]], uint device* sort_13 [[buffer(8)]], uint device* scan_blocks_13 [[buffer(12)]], Record_natural_0 device* manifolds_13 [[buffer(9)]], uint device* gate_14 [[buffer(13)]])
{
    uint b_4;
    uint m_0;
    thread KernelContext_0 kernelContext_16;
    (&kernelContext_16)->counters_0 = counters_13;
    (&kernelContext_16)->params_1 = params_14;
    (&kernelContext_16)->row_counts_0 = row_counts_13;
    (&kernelContext_16)->awake_list_0 = awake_list_13;
    (&kernelContext_16)->start_bodies_0 = start_bodies_13;
    (&kernelContext_16)->bodies_0 = bodies_13;
    (&kernelContext_16)->records_0 = records_13;
    (&kernelContext_16)->contacts_0 = contacts_13;
    (&kernelContext_16)->colliders_0 = colliders_13;
    (&kernelContext_16)->collider_info_0 = collider_info_13;
    (&kernelContext_16)->solver_points_0 = solver_points_13;
    (&kernelContext_16)->contact_meta_0 = contact_meta_13;
    (&kernelContext_16)->counts_0 = counts_13;
    (&kernelContext_16)->sort_0 = sort_13;
    (&kernelContext_16)->scan_blocks_0 = scan_blocks_13;
    (&kernelContext_16)->manifolds_0 = manifolds_13;
    (&kernelContext_16)->gate_1 = gate_14;
    threadgroup array<uint, int(1024)> g_scan_13;
    (&kernelContext_16)->g_scan_0 = &g_scan_13;
    uint k_2 = id_10.x;
    uint n_3 = params_14->chunk_count_0;
    if(k_2 >= (params_14->chunk_count_0))
    {
        return;
    }
    uint device* _S101 = (&kernelContext_16)->sort_0+k_2;
    uint begin_0 = *_S101;
    uint device* _S102 = (&kernelContext_16)->sort_0+(k_2 + 1U);
    uint end_0 = *_S102;
    if((*_S101) == (*_S102))
    {
        uint _S103 = n_3 + 1U + k_2;
        if((*((&kernelContext_16)->sort_0+_S103)) != 0U)
        {
            *((&kernelContext_16)->sort_0+_S103) = 0U;
        }
        return;
    }
    uint _S104 = 2U * n_3 + 1U;
    uint a_2 = begin_0 + 1U;
    for(;;)
    {
        if(a_2 < end_0)
        {
        }
        else
        {
            break;
        }
        uint v_4 = *((&kernelContext_16)->sort_0+(_S104 + a_2));
        b_4 = a_2;
        for(;;)
        {
            bool _S105;
            if(b_4 > begin_0)
            {
                bool _S106 = record_before_0(v_4, *((&kernelContext_16)->sort_0+(_S104 + b_4 - 1U)), &kernelContext_16);
                _S105 = _S106;
            }
            else
            {
                _S105 = false;
            }
            if(_S105)
            {
            }
            else
            {
                break;
            }
            uint _S107 = _S104 + b_4;
            *((&kernelContext_16)->sort_0+_S107) = *((&kernelContext_16)->sort_0+(_S107 - 1U));
            b_4 = b_4 - 1U;
        }
        *((&kernelContext_16)->sort_0+(_S104 + b_4)) = v_4;
        a_2 = a_2 + 1U;
    }
    a_2 = begin_0;
    b_4 = 0U;
    for(;;)
    {
        if(a_2 < end_0)
        {
        }
        else
        {
            break;
        }
        Record_natural_0 r_2 = *((&kernelContext_16)->records_0+*((&kernelContext_16)->sort_0+(_S104 + a_2)));
        uint q_2 = 0U;
        for(;;)
        {
            if(q_2 < b_4)
            {
            }
            else
            {
                m_0 = 4294967295U;
                break;
            }
            if(((uint4(((&kernelContext_16)->manifolds_0+(begin_0 + q_2))->ids_0) ).y) == ((uint4(r_2.ids_0) ).y))
            {
                m_0 = q_2;
                break;
            }
            q_2 = q_2 + 1U;
        }
        if(m_0 == 4294967295U)
        {
            *((&kernelContext_16)->manifolds_0+(begin_0 + b_4)) = r_2;
            b_4 = b_4 + 1U;
            a_2 = a_2 + 1U;
            continue;
        }
        uint _S108 = begin_0 + m_0;
        Record_natural_0 device* _S109 = (&kernelContext_16)->manifolds_0+_S108;
        float4 _S110 = float4((*_S109).point_0) ;
        float4 _S111 = float4((*_S109).impulse_0) ;
        float4 _S112 = float4((*_S109).other_0) ;
        uint4 _S113 = uint4((*_S109).key_0) ;
        thread Record_0 acc_0;
        (&acc_0)->ids_0 = uint4((*_S109).ids_0) ;
        (&acc_0)->point_0 = _S110;
        (&acc_0)->impulse_0 = _S111;
        (&acc_0)->other_0 = _S112;
        (&acc_0)->key_0 = _S113;
        float w0_0 = (&acc_0)->point_0.w;
        float4 _S114 = float4(r_2.point_0) ;
        float w_0 = _S114.w;
        float total_0 = w0_0 + w_0;
        if(total_0 > 0.0f)
        {
            (&acc_0)->point_0.xyz = ((&acc_0)->point_0.xyz * float3(w0_0)  + _S114.xyz * float3(w_0) ) / float3(total_0) ;
            (&acc_0)->impulse_0.w = ((&acc_0)->impulse_0.w * w0_0 + (float4(r_2.impulse_0) ).w * w_0) / total_0;
        }
        (&acc_0)->impulse_0.xyz = (&acc_0)->impulse_0.xyz + (float4(r_2.impulse_0) ).xyz;
        (&acc_0)->point_0.w = total_0;
        Record_natural_0 device* _S115 = (&kernelContext_16)->manifolds_0+_S108;
        _S115->ids_0 = packed_uint4(acc_0.ids_0) ;
        _S115->point_0 = packed_float4(acc_0.point_0) ;
        _S115->impulse_0 = packed_float4(acc_0.impulse_0) ;
        _S115->other_0 = packed_float4(acc_0.other_0) ;
        _S115->key_0 = packed_uint4(acc_0.key_0) ;
        a_2 = a_2 + 1U;
    }
    *((&kernelContext_16)->sort_0+(n_3 + 1U + k_2)) = b_4;
    return;
}

[[kernel]] void ingest_any(uint3 id_11 [[thread_position_in_grid]], uint device* counters_14 [[buffer(5)]], IngestParams_0 constant* params_15 [[buffer(0)]], uint device* row_counts_14 [[buffer(11)]], uint device* awake_list_14 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_14 [[buffer(4)]], EngineBody_natural_0 device* bodies_14 [[buffer(3)]], Record_natural_0 device* records_14 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_14 [[buffer(1)]], EngineCollider_natural_0 device* colliders_14 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_14 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_14 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_14 [[buffer(15)]], atomic<uint> device* counts_14 [[buffer(10)]], uint device* sort_14 [[buffer(8)]], uint device* scan_blocks_14 [[buffer(12)]], Record_natural_0 device* manifolds_14 [[buffer(9)]], uint device* gate_15 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_17;
    (&kernelContext_17)->counters_0 = counters_14;
    (&kernelContext_17)->params_1 = params_15;
    (&kernelContext_17)->row_counts_0 = row_counts_14;
    (&kernelContext_17)->awake_list_0 = awake_list_14;
    (&kernelContext_17)->start_bodies_0 = start_bodies_14;
    (&kernelContext_17)->bodies_0 = bodies_14;
    (&kernelContext_17)->records_0 = records_14;
    (&kernelContext_17)->contacts_0 = contacts_14;
    (&kernelContext_17)->colliders_0 = colliders_14;
    (&kernelContext_17)->collider_info_0 = collider_info_14;
    (&kernelContext_17)->solver_points_0 = solver_points_14;
    (&kernelContext_17)->contact_meta_0 = contact_meta_14;
    (&kernelContext_17)->counts_0 = counts_14;
    (&kernelContext_17)->sort_0 = sort_14;
    (&kernelContext_17)->scan_blocks_0 = scan_blocks_14;
    (&kernelContext_17)->manifolds_0 = manifolds_14;
    (&kernelContext_17)->gate_1 = gate_15;
    threadgroup array<uint, int(1024)> g_scan_14;
    (&kernelContext_17)->g_scan_0 = &g_scan_14;
    uint _S116 = id_11.x;
    bool _S117;
    if(_S116 >= (params_15->record_count_0))
    {
        _S117 = true;
    }
    else
    {
        bool _S118 = record_live_0(_S116, &kernelContext_17);
        _S117 = !_S118;
    }
    if(_S117)
    {
        return;
    }
    if(((uint4(((&kernelContext_17)->records_0+_S116)->ids_0) ).w) != 0U)
    {
        atomic_store_explicit((&kernelContext_17)->counts_0+2U * (&kernelContext_17)->params_1->chunk_count_0, 1U, memory_order_relaxed);
    }
    return;
}

void gate_size_0(uint slot_1, uint groups_0, KernelContext_0 thread* kernelContext_18)
{
    uint at_1 = 3U * (kernelContext_18->params_1->gate_0 + slot_1);
    *(kernelContext_18->gate_1+at_1) = groups_0;
    *(kernelContext_18->gate_1+(at_1 + 1U)) = 1U;
    *(kernelContext_18->gate_1+(at_1 + 2U)) = 1U;
    return;
}

[[kernel]] void ingest_gate(uint3 id_12 [[thread_position_in_grid]], uint device* counters_15 [[buffer(5)]], IngestParams_0 constant* params_16 [[buffer(0)]], uint device* row_counts_15 [[buffer(11)]], uint device* awake_list_15 [[buffer(14)]], EngineBody_natural_0 device* start_bodies_15 [[buffer(4)]], EngineBody_natural_0 device* bodies_15 [[buffer(3)]], Record_natural_0 device* records_15 [[buffer(7)]], EngineContactRow_natural_0 device* contacts_15 [[buffer(1)]], EngineCollider_natural_0 device* colliders_15 [[buffer(2)]], ColliderInfo_natural_0 device* collider_info_15 [[buffer(6)]], PersistentSolverPoint_natural_0 device* solver_points_15 [[buffer(16)]], PersistentContactMeta_natural_0 device* contact_meta_15 [[buffer(15)]], atomic<uint> device* counts_15 [[buffer(10)]], uint device* sort_15 [[buffer(8)]], uint device* scan_blocks_15 [[buffer(12)]], Record_natural_0 device* manifolds_15 [[buffer(9)]], uint device* gate_16 [[buffer(13)]])
{
    thread KernelContext_0 kernelContext_19;
    (&kernelContext_19)->counters_0 = counters_15;
    (&kernelContext_19)->params_1 = params_16;
    (&kernelContext_19)->row_counts_0 = row_counts_15;
    (&kernelContext_19)->awake_list_0 = awake_list_15;
    (&kernelContext_19)->start_bodies_0 = start_bodies_15;
    (&kernelContext_19)->bodies_0 = bodies_15;
    (&kernelContext_19)->records_0 = records_15;
    (&kernelContext_19)->contacts_0 = contacts_15;
    (&kernelContext_19)->colliders_0 = colliders_15;
    (&kernelContext_19)->collider_info_0 = collider_info_15;
    (&kernelContext_19)->solver_points_0 = solver_points_15;
    (&kernelContext_19)->contact_meta_0 = contact_meta_15;
    (&kernelContext_19)->counts_0 = counts_15;
    (&kernelContext_19)->sort_0 = sort_15;
    (&kernelContext_19)->scan_blocks_0 = scan_blocks_15;
    (&kernelContext_19)->manifolds_0 = manifolds_15;
    (&kernelContext_19)->gate_1 = gate_16;
    threadgroup array<uint, int(1024)> g_scan_15;
    (&kernelContext_19)->g_scan_0 = &g_scan_15;
    uint n_4 = params_16->chunk_count_0;
    uint _S119 = 2U * params_16->chunk_count_0;
    uint _S120 = atomic_load_explicit(counts_15+_S119, memory_order_relaxed);
    bool any_0 = _S120 != 0U;
    atomic_store_explicit((&kernelContext_19)->counts_0+_S119, 0U, memory_order_relaxed);
    uint state_0 = 3U * ((&kernelContext_19)->params_1->gate_0 + 7U);
    uint _S121 = state_0 + 1U;
    uint streak_0 = *((&kernelContext_19)->gate_1+_S121);
    bool zero_0;
    if((*((&kernelContext_19)->gate_1+state_0)) != 0U)
    {
        zero_0 = !any_0;
    }
    else
    {
        zero_0 = false;
    }
    bool skip_0;
    if(zero_0)
    {
        skip_0 = streak_0 >= 2U;
    }
    else
    {
        skip_0 = false;
    }
    uint device* _S122 = (&kernelContext_19)->gate_1+_S121;
    uint _S123;
    if(zero_0)
    {
        _S123 = min(streak_0 + 1U, 2U);
    }
    else
    {
        _S123 = 0U;
    }
    *_S122 = _S123;
    uint device* _S124 = (&kernelContext_19)->gate_1+(state_0 + 2U);
    int _S125;
    if(skip_0)
    {
        _S125 = int(1);
    }
    else
    {
        _S125 = int(0);
    }
    *_S124 = uint(_S125);
    if(skip_0)
    {
        *((&kernelContext_19)->gate_1+3U * (&kernelContext_19)->params_1->gate_0) = 0U;
        *((&kernelContext_19)->gate_1+3U * ((&kernelContext_19)->params_1->gate_0 + 1U)) = 0U;
    }
    if(skip_0)
    {
        _S123 = 0U;
    }
    else
    {
        _S123 = (_S119 + 63U) / 64U;
    }
    gate_size_0(2U, _S123, &kernelContext_19);
    uint live_records_2 = *((&kernelContext_19)->row_counts_0+int(515));
    if(skip_0)
    {
        _S123 = 0U;
    }
    else
    {
        _S123 = (live_records_2 + 63U) / 64U;
    }
    gate_size_0(3U, _S123, &kernelContext_19);
    if(skip_0)
    {
        _S123 = 0U;
    }
    else
    {
        _S123 = (n_4 + 1023U) / 1024U;
    }
    gate_size_0(4U, _S123, &kernelContext_19);
    if(skip_0)
    {
        _S125 = int(0);
    }
    else
    {
        _S125 = int(1);
    }
    gate_size_0(5U, uint(_S125), &kernelContext_19);
    if(skip_0)
    {
        _S123 = 0U;
    }
    else
    {
        _S123 = (n_4 + 63U) / 64U;
    }
    gate_size_0(6U, _S123, &kernelContext_19);
    return;
}

