#include <metal_stdlib>
#include <metal_math>
#include <metal_texture>
using namespace metal;
struct FractureParams_0
{
    uint chunk_count_0;
    uint bond_count_0;
    uint body_count_0;
    uint max_bodies_0;
    uint step_0;
    uint pool_cap_0;
    uint impact_peak_0;
    uint parity_0;
    float dt_0;
    float band_0;
    float scale_m_0;
    float scale_s_0;
    float scale_j_0;
    float strike_speed_0;
    uint shot_count_0;
    uint chunk_used_0;
    uint bond_used_0;
    uint ev_broken_cap_0;
    uint ev_moved_cap_0;
    uint ev_frames_cap_0;
    uint load_model_0;
    uint strike_model_0;
    uint fracture_work_0;
    uint sweeps_0;
    float gx_0;
    float gy_0;
    float gz_0;
    float lp_c1_0;
    float lp_c2_0;
    uint ext_chunks_0;
    uint ext_adj_0;
    uint ext_mat_0;
    float lp_scale_0;
    uint cs_sweeps_0;
    uint cs_row_cap_0;
    float cs_c1_0;
    float cs_c2_0;
    uint cs_row_offset_0;
    uint ext_sides_0;
    float strike_radius_0;
    uint gi_mode_0;
    float gi_scale_0;
    uint gi_sweeps_0;
    uint gi_pad_0;
    uint sw_steps_0;
    uint sw_atom_0;
    uint sw_pieces_0;
    uint sw_sides_0;
    uint sw_colliders_0;
    float sw_span_0;
    float sw_loose_0;
    float sw_h_0;
};

struct Record_natural_0
{
    packed_uint4 ids_0;
    packed_float4 point_0;
    packed_float4 impulse_0;
    packed_float4 other_0;
    packed_uint4 key_0;
};

struct ScanParams_0
{
    uint n_0;
    uint in_base_0;
    uint out_base_0;
    uint block_base_0;
};

struct ViewParams_0
{
    uint mode_0;
    uint shot_count_1;
    uint impactor_base_0;
    uint pad0_0;
    float rest_speed_0;
    float pad1_0;
    float pad2_0;
    float pad3_0;
};

struct CrushParams_0
{
    uint enabled_0;
    uint mode_1;
    uint fragments_0;
    uint pool_size_0;
    uint max_events_0;
    uint t_bonds_0;
    uint t_adj_0;
    uint t_list_0;
    uint t_pool_0;
    uint r_bill_0;
    uint r_shot_0;
    uint r_events_0;
    float park_y_0;
    float park_step_0;
    uint flow_0;
    uint t_normal_0;
    uint r_flow_0;
    uint r_blast_0;
    uint particle_ccd_0;
    uint r_virial_0;
    uint bond_virial_0;
    float pad1_1;
};

struct KernelContext_0
{
    FractureParams_0 constant* params_0;
    atomic<uint> device* atom_0;
    uint device* work_0;
    uint device* sort_0;
    packed_float4 device* loads_0;
    packed_float4 device* frames_0;
    packed_float4 device* bodies_0;
    packed_float4 device* chunks_0;
    Record_natural_0 device* manifolds_0;
    packed_uint4 device* bonds_0;
    uint device* args_0;
    uint device* info_0;
    ScanParams_0 constant* scan_0;
    packed_float4 device* parts_0;
    packed_float4 device* colliders_0;
    packed_uint4 device* collider_info_0;
    packed_float4 device* view_chunks_0;
    ViewParams_0 constant* view_0;
    packed_float4 device* objects_0;
    uint device* shot_bodies_0;
    float device* lines_0;
    packed_float4 device* geometry_0;
    packed_float4 device* shots_0;
    packed_float4 device* lp_0;
    packed_float4 device* ext_0;
    packed_float4 device* engine_contacts_0;
    CrushParams_0 constant* crush_0;
    packed_float4 device* crush_rw_0;
    packed_float4 device* crush_tab_0;
    packed_float4 device* sw_0;
    array<uint, int(1024)> threadgroup* g_scan_0;
    array<float, int(64)> threadgroup* g_il_best_0;
    array<float, int(256)> threadgroup* g_gi_x_0;
    array<float, int(256)> threadgroup* g_gi_m_0;
    array<uint, int(1280)> threadgroup* g_gi_lo_0;
    array<uint, int(1280)> threadgroup* g_gi_hi_0;
};

uint lp_body_0(uint b_0, KernelContext_0 thread* kernelContext_0)
{
    return 22U * kernelContext_0->params_0->chunk_count_0 + 7U * b_0;
}

float il_t_in_0(uint b_1, KernelContext_0 thread* kernelContext_1)
{
    uint _S1 = lp_body_0(b_1, kernelContext_1);
    return (float4(*(kernelContext_1->lp_0+(_S1 + 5U))) ).w;
}

uint a_sums_0(KernelContext_0 thread* kernelContext_2)
{
    return 3U * kernelContext_2->params_0->chunk_count_0;
}

uint a_dirty_0(KernelContext_0 thread* kernelContext_3)
{
    uint _S2 = a_sums_0(kernelContext_3);
    return _S2 + 20U * kernelContext_3->params_0->chunk_count_0;
}

uint a_best_count_0(KernelContext_0 thread* kernelContext_4)
{
    uint _S3 = a_dirty_0(kernelContext_4);
    return _S3 + kernelContext_4->params_0->body_count_0;
}

uint a_best_root_0(KernelContext_0 thread* kernelContext_5)
{
    uint _S4 = a_best_count_0(kernelContext_5);
    return _S4 + kernelContext_5->params_0->body_count_0;
}

uint a_counters_0(KernelContext_0 thread* kernelContext_6)
{
    uint _S5 = a_best_root_0(kernelContext_6);
    return _S5 + kernelContext_6->params_0->body_count_0;
}

uint a_strike_0(KernelContext_0 thread* kernelContext_7)
{
    uint _S6 = a_counters_0(kernelContext_7);
    return _S6 + 26U;
}

float il_t_in_1(uint b_2, KernelContext_0 thread* kernelContext_8)
{
    uint _S7 = a_strike_0(kernelContext_8);
    uint _S8 = atomic_load_explicit(kernelContext_8->atom_0+(_S7 + 9U * b_2 + 6U), memory_order_relaxed);
    return (as_type<float>((_S8)));
}

uint w_body_0()
{
    return 0U;
}

uint body_of_0(uint c_0, KernelContext_0 thread* kernelContext_9)
{
    return *(kernelContext_9->work_0+(w_body_0() + c_0));
}

uint a_first_0(uint shot_0, KernelContext_0 thread* kernelContext_10)
{
    uint _S9 = a_strike_0(kernelContext_10);
    return _S9 + 29U * kernelContext_10->params_0->body_count_0 + shot_0;
}

uint a_il_cursor_0(KernelContext_0 thread* kernelContext_11)
{
    uint _S10 = a_first_0(0U, kernelContext_11);
    return _S10 + 1024U;
}

uint a_cs_0(uint b_3, KernelContext_0 thread* kernelContext_12)
{
    uint _S11 = a_il_cursor_0(kernelContext_12);
    return _S11 + 1U + 12U * b_3;
}

bool cs_struck_0(uint b_4, KernelContext_0 thread* kernelContext_13)
{
    bool _S12;
    if(b_4 < (kernelContext_13->params_0->body_count_0))
    {
        uint _S13 = a_cs_0(b_4, kernelContext_13);
        uint _S14 = atomic_load_explicit(kernelContext_13->atom_0+(_S13 + 1U), memory_order_relaxed);
        _S12 = _S14 != 0U;
    }
    else
    {
        _S12 = false;
    }
    return _S12;
}

bool il_struck_0(uint b_5, KernelContext_0 thread* kernelContext_14)
{
    bool _S15 = cs_struck_0(b_5, kernelContext_14);
    return _S15;
}

void il_path_0(uint b_6, float3 thread* contact_0, float3 thread* d_0, float thread* speed_0, KernelContext_0 thread* kernelContext_15)
{
    uint _S16 = lp_body_0(b_6, kernelContext_15);
    *contact_0 = (float4(*(kernelContext_15->lp_0+(_S16 + 2U))) ).xyz;
    float4 _S17 = float4(*(kernelContext_15->lp_0+(_S16 + 3U))) ;
    *d_0 = _S17.xyz;
    *speed_0 = _S17.w;
    return;
}

struct IlStriker_0
{
    uint body_0;
    float bound_0;
    float radius_0;
    float mass_0;
    float m_eff_0;
    float modulus_0;
    uint launch_0;
};

IlStriker_0 il_striker_0(uint b_7, KernelContext_0 thread* kernelContext_16)
{
    uint _S18 = lp_body_0(b_7, kernelContext_16);
    float4 _S19 = float4(*(kernelContext_16->lp_0+(_S18 + 4U))) ;
    float4 _S20 = float4(*(kernelContext_16->lp_0+(_S18 + 5U))) ;
    thread IlStriker_0 s_0;
    (&s_0)->body_0 = (as_type<uint>((_S19.w)));
    float _S21 = _S19.y;
    (&s_0)->bound_0 = 1.00999999046325684f * _S21 + 0.00100000004749745f;
    (&s_0)->radius_0 = _S21;
    (&s_0)->mass_0 = _S20.z;
    (&s_0)->m_eff_0 = _S19.x;
    (&s_0)->modulus_0 = _S19.z;
    (&s_0)->launch_0 = (as_type<uint>(((float4(*(kernelContext_16->lp_0+(_S18 + 6U))) ).y)));
    return s_0;
}

struct Quat_0
{
    float w_0;
    float x_0;
    float y_0;
    float z_0;
};

Quat_0 quat_of_0(float4 q_0)
{
    thread Quat_0 r_0;
    (&r_0)->x_0 = q_0.x;
    (&r_0)->y_0 = q_0.y;
    (&r_0)->z_0 = q_0.z;
    (&r_0)->w_0 = q_0.w;
    return r_0;
}

Quat_0 conj_0(const Quat_0 thread* q_1)
{
    thread Quat_0 c_1;
    (&c_1)->w_0 = q_1->w_0;
    (&c_1)->x_0 = - q_1->x_0;
    (&c_1)->y_0 = - q_1->y_0;
    (&c_1)->z_0 = - q_1->z_0;
    return c_1;
}

Quat_0 quat_mul_0(const Quat_0 thread* a_0, const Quat_0 thread* o_0)
{
    thread Quat_0 r_1;
    (&r_1)->w_0 = a_0->w_0 * o_0->w_0 - a_0->x_0 * o_0->x_0 - a_0->y_0 * o_0->y_0 - a_0->z_0 * o_0->z_0;
    (&r_1)->x_0 = a_0->w_0 * o_0->x_0 + a_0->x_0 * o_0->w_0 + a_0->y_0 * o_0->z_0 - a_0->z_0 * o_0->y_0;
    (&r_1)->y_0 = a_0->w_0 * o_0->y_0 - a_0->x_0 * o_0->z_0 + a_0->y_0 * o_0->w_0 + a_0->z_0 * o_0->x_0;
    (&r_1)->z_0 = a_0->w_0 * o_0->z_0 + a_0->x_0 * o_0->y_0 - a_0->y_0 * o_0->x_0 + a_0->z_0 * o_0->w_0;
    return r_1;
}

Quat_0 normalized_0(const Quat_0 thread* q_2)
{
    float n_1 = sqrt(q_2->w_0 * q_2->w_0 + q_2->x_0 * q_2->x_0 + q_2->y_0 * q_2->y_0 + q_2->z_0 * q_2->z_0);
    thread Quat_0 r_2;
    (&r_2)->w_0 = q_2->w_0 / n_1;
    (&r_2)->x_0 = q_2->x_0 / n_1;
    (&r_2)->y_0 = q_2->y_0 / n_1;
    (&r_2)->z_0 = q_2->z_0 / n_1;
    return r_2;
}

Quat_0 rot_from_rubble_0(const Quat_0 thread* q_3)
{
    thread Quat_0 axes_0;
    (&axes_0)->w_0 = 0.70710676908493042f;
    (&axes_0)->x_0 = 0.70710676908493042f;
    (&axes_0)->y_0 = 0.0f;
    (&axes_0)->z_0 = 0.0f;
    thread Quat_0 _S22 = axes_0;
    Quat_0 _S23 = quat_mul_0(&_S22, q_3);
    thread Quat_0 _S24 = _S23;
    Quat_0 _S25 = normalized_0(&_S24);
    return _S25;
}

float3 from_rubble_0(float3 v_0)
{
    return float3(v_0.x, - v_0.z, v_0.y);
}

float3 rotate_0(const Quat_0 thread* q_4, float3 v_1)
{
    float3 qv_0 = float3(q_4->x_0, q_4->y_0, q_4->z_0);
    float3 t_0 = cross(qv_0, v_1) * float3(2.0f) ;
    return v_1 + t_0 * float3(q_4->w_0)  + cross(qv_0, t_0);
}

void structure_pose_0(uint slot_0, uint b_8, Quat_0 thread* q_5, float3 thread* origin_0, KernelContext_0 thread* kernelContext_17)
{
    uint _S26 = 2U * slot_0;
    thread Quat_0 _S27 = quat_of_0(float4(*(kernelContext_17->frames_0+(_S26 + 1U))) );
    Quat_0 _S28 = conj_0(&_S27);
    float3 com_0 = (float4(*(kernelContext_17->frames_0+_S26)) ).xyz;
    thread Quat_0 _S29 = quat_of_0(float4(*(kernelContext_17->bodies_0+(b_8 + 1U))) );
    Quat_0 _S30 = rot_from_rubble_0(&_S29);
    thread Quat_0 _S31 = _S30;
    thread Quat_0 _S32 = _S28;
    Quat_0 _S33 = quat_mul_0(&_S31, &_S32);
    thread Quat_0 _S34 = _S33;
    Quat_0 _S35 = normalized_0(&_S34);
    *q_5 = _S35;
    float3 _S36 = from_rubble_0((float4(*(kernelContext_17->bodies_0+b_8)) ).xyz);
    thread Quat_0 _S37 = _S35;
    float3 _S38 = rotate_0(&_S37, com_0);
    *origin_0 = _S36 - _S38;
    return;
}

float3 chunk_box_world_0(uint k_0, Quat_0 thread* q_6, KernelContext_0 thread* kernelContext_18)
{
    uint _S39 = body_of_0(k_0, kernelContext_18);
    thread float3 origin_1;
    structure_pose_0(_S39, 7U * _S39, q_6, &origin_1, kernelContext_18);
    float3 _S40 = (float4(*(kernelContext_18->geometry_0+3U * k_0)) ).xyz;
    thread Quat_0 _S41 = *q_6;
    float3 _S42 = rotate_0(&_S41, _S40);
    return origin_1 + _S42;
}

float float_bits_0(uint bits_0)
{
    return (as_type<float>((bits_0)));
}

float2 il_interval_0(uint k_1, float3 p_0, float3 d_1, float pad_0, KernelContext_0 thread* kernelContext_19)
{
    thread Quat_0 q_7;
    float3 _S43 = chunk_box_world_0(k_1, &q_7, kernelContext_19);
    uint _S44 = 3U * k_1;
    Quat_0 _S45 = quat_of_0(float4(*(kernelContext_19->geometry_0+(_S44 + 2U))) );
    thread Quat_0 _S46 = q_7;
    thread Quat_0 _S47 = _S45;
    Quat_0 _S48 = quat_mul_0(&_S46, &_S47);
    thread Quat_0 _S49 = _S48;
    Quat_0 _S50 = normalized_0(&_S49);
    float3 _S51 = (float4(*(kernelContext_19->geometry_0+(_S44 + 1U))) ).xyz;
    float inf_0 = float_bits_0(2139095040U);
    float t0_0 = - inf_0;
    float t1_0 = inf_0;
    uint ax_0 = 0U;
    for(;;)
    {
        if(ax_0 < 3U)
        {
        }
        else
        {
            break;
        }
        thread float3 e_0 = float3(0.0f) ;
        e_0[ax_0] = 1.0f;
        thread Quat_0 _S52 = _S50;
        float3 _S53 = rotate_0(&_S52, e_0);
        float o_1 = dot(p_0 - _S43, _S53);
        float dv_0 = dot(d_1, _S53);
        float ext_1 = _S51[ax_0] + pad_0;
        if((abs(dv_0)) < 9.99999971718068537e-10f)
        {
            if((abs(o_1)) > ext_1)
            {
                return float2(1.0f, 0.0f);
            }
            ax_0 = ax_0 + 1U;
            continue;
        }
        float ta_0 = (- ext_1 - o_1) / dv_0;
        float tb_0 = (ext_1 - o_1) / dv_0;
        float _S54 = min(t1_0, max(ta_0, tb_0));
        t0_0 = max(t0_0, min(ta_0, tb_0));
        t1_0 = _S54;
        ax_0 = ax_0 + 1U;
    }
    return float2(t0_0, t1_0);
}

uint a_il_0(uint b_9, KernelContext_0 thread* kernelContext_20)
{
    uint _S55 = a_strike_0(kernelContext_20);
    return _S55 + 23U * kernelContext_20->params_0->body_count_0 + 6U * b_9;
}

bool il_tube_0(uint k_2, uint thread* b_10, float2 thread* t_1, KernelContext_0 thread* kernelContext_21)
{
    *b_10 = 0U;
    *t_1 = float2(1.0f, 0.0f);
    if(k_2 >= (kernelContext_21->params_0->chunk_count_0))
    {
        return false;
    }
    uint _S56 = body_of_0(k_2, kernelContext_21);
    *b_10 = _S56;
    bool _S57 = il_struck_0(_S56, kernelContext_21);
    if(!_S57)
    {
        return false;
    }
    thread float3 contact_1;
    thread float3 d_2;
    thread float speed_1;
    il_path_0(*b_10, &contact_1, &d_2, &speed_1, kernelContext_21);
    IlStriker_0 _S58 = il_striker_0(*b_10, kernelContext_21);
    float2 _S59 = il_interval_0(k_2, contact_1, d_2, _S58.radius_0, kernelContext_21);
    *t_1 = _S59;
    bool _S60;
    if((_S59.x) <= (_S59.y))
    {
        float _S61 = (*t_1).y;
        uint _S62 = a_il_0(*b_10, kernelContext_21);
        uint _S63 = atomic_load_explicit(kernelContext_21->atom_0+_S62, memory_order_relaxed);
        _S60 = _S61 > (as_type<float>((_S63)));
    }
    else
    {
        _S60 = false;
    }
    return _S60;
}

uint strike_at_0(uint b_11, KernelContext_0 thread* kernelContext_22)
{
    return 2U * kernelContext_22->params_0->body_count_0 + 9U * kernelContext_22->params_0->chunk_count_0 + 3U * b_11;
}

bool struck_0(uint b_12, uint thread* shot_1, KernelContext_0 thread* kernelContext_23)
{
    uint _S64 = strike_at_0(b_12, kernelContext_23);
    uint k_3 = uint((float4(*(kernelContext_23->frames_0+_S64)) ).w);
    *shot_1 = k_3 - 1U;
    return k_3 != 0U;
}

bool il_struck_1(uint b_13, KernelContext_0 thread* kernelContext_24)
{
    thread uint shot_2;
    bool _S65;
    if((kernelContext_24->params_0->shot_count_0) > 0U)
    {
        _S65 = b_13 < (kernelContext_24->params_0->body_count_0);
    }
    else
    {
        _S65 = false;
    }
    if(_S65)
    {
        bool _S66 = struck_0(b_13, &shot_2, kernelContext_24);
        _S65 = _S66;
    }
    else
    {
        _S65 = false;
    }
    return _S65;
}

void il_path_1(uint b_14, float3 thread* contact_2, float3 thread* d_3, float thread* speed_2, KernelContext_0 thread* kernelContext_25)
{
    uint _S67 = strike_at_0(b_14, kernelContext_25);
    float3 rel_0 = (float4(*(kernelContext_25->frames_0+(_S67 + 1U))) ).xyz;
    float _S68 = length(rel_0);
    *speed_2 = _S68;
    *d_3 = rel_0 / float3(max(_S68, 9.999999960041972e-13f)) ;
    *contact_2 = (float4(*(kernelContext_25->frames_0+(_S67 + 2U))) ).xyz;
    return;
}

IlStriker_0 il_striker_1(uint b_15, KernelContext_0 thread* kernelContext_26)
{
    uint _S69 = strike_at_0(b_15, kernelContext_26);
    uint _S70 = 5U * (uint((float4(*(kernelContext_26->frames_0+_S69)) ).w) - 1U);
    float4 _S71 = float4(*(kernelContext_26->shots_0+_S70)) ;
    thread IlStriker_0 s_1;
    (&s_1)->body_0 = (as_type<uint>((_S71.x)));
    (&s_1)->bound_0 = _S71.y;
    (&s_1)->radius_0 = _S71.z;
    (&s_1)->mass_0 = _S71.w;
    float inv_mass_0 = (float4(*(kernelContext_26->bodies_0+7U * b_15)) ).w;
    float _S72;
    if(inv_mass_0 == 0.0f)
    {
        _S72 = (&s_1)->mass_0;
    }
    else
    {
        _S72 = (&s_1)->mass_0 / (1.0f + (&s_1)->mass_0 * inv_mass_0);
    }
    (&s_1)->m_eff_0 = _S72;
    uint _S73 = _S70 + 1U;
    (&s_1)->modulus_0 = (float4(*(kernelContext_26->shots_0+_S73)) ).x;
    (&s_1)->launch_0 = (as_type<uint>(((float4(*(kernelContext_26->shots_0+_S73)) ).y)));
    return s_1;
}

bool il_tube_1(uint k_4, uint thread* b_16, float2 thread* t_2, KernelContext_0 thread* kernelContext_27)
{
    *b_16 = 0U;
    *t_2 = float2(1.0f, 0.0f);
    if(k_4 >= (kernelContext_27->params_0->chunk_count_0))
    {
        return false;
    }
    uint _S74 = body_of_0(k_4, kernelContext_27);
    *b_16 = _S74;
    bool _S75 = il_struck_1(_S74, kernelContext_27);
    if(!_S75)
    {
        return false;
    }
    thread float3 contact_3;
    thread float3 d_4;
    thread float speed_3;
    il_path_1(*b_16, &contact_3, &d_4, &speed_3, kernelContext_27);
    IlStriker_0 _S76 = il_striker_1(*b_16, kernelContext_27);
    float2 _S77 = il_interval_0(k_4, contact_3, d_4, _S76.radius_0, kernelContext_27);
    *t_2 = _S77;
    bool _S78;
    if((_S77.x) <= (_S77.y))
    {
        float _S79 = (*t_2).y;
        uint _S80 = a_il_0(*b_16, kernelContext_27);
        uint _S81 = atomic_load_explicit(kernelContext_27->atom_0+_S80, memory_order_relaxed);
        _S78 = _S79 > (as_type<float>((_S81)));
    }
    else
    {
        _S78 = false;
    }
    return _S78;
}

uint il_entry_0(uint b_17, KernelContext_0 thread* kernelContext_28)
{
    uint _S82 = a_cs_0(b_17, kernelContext_28);
    uint _S83 = atomic_load_explicit(kernelContext_28->atom_0+(_S82 + 1U), memory_order_relaxed);
    return _S83 - 1U;
}

uint il_entry_1(uint b_18, KernelContext_0 thread* kernelContext_29)
{
    uint _S84 = a_strike_0(kernelContext_29);
    uint _S85 = atomic_load_explicit(kernelContext_29->atom_0+(_S84 + 9U * b_18 + 8U), memory_order_relaxed);
    return _S85;
}

uint firstbitlow_0(uint value_0)
{
    uint _S86;
    if(value_0 == 0U)
    {
        _S86 = 4294967295U;
    }
    else
    {
        uint _S87 = ctz(value_0);
        _S86 = _S87;
    }
    return _S86;
}

uint w_alive_0(KernelContext_0 thread* kernelContext_30)
{
    return kernelContext_30->params_0->chunk_count_0;
}

uint w_label_0(KernelContext_0 thread* kernelContext_31)
{
    uint _S88 = w_alive_0(kernelContext_31);
    return _S88 + kernelContext_31->params_0->bond_count_0;
}

uint w_slot_0(KernelContext_0 thread* kernelContext_32)
{
    uint _S89 = w_label_0(kernelContext_32);
    return _S89 + kernelContext_32->params_0->chunk_count_0;
}

uint w_new_0(KernelContext_0 thread* kernelContext_33)
{
    uint _S90 = w_slot_0(kernelContext_33);
    return _S90 + kernelContext_33->params_0->chunk_count_0;
}

uint w_rank_0(KernelContext_0 thread* kernelContext_34)
{
    uint _S91 = w_new_0(kernelContext_34);
    return _S91 + kernelContext_34->params_0->chunk_count_0;
}

uint w_free_0(KernelContext_0 thread* kernelContext_35)
{
    uint _S92 = w_rank_0(kernelContext_35);
    return _S92 + kernelContext_35->params_0->chunk_count_0;
}

uint w_free_rank_0(KernelContext_0 thread* kernelContext_36)
{
    uint _S93 = w_free_0(kernelContext_36);
    return _S93 + kernelContext_36->params_0->body_count_0;
}

uint w_free_list_0(KernelContext_0 thread* kernelContext_37)
{
    uint _S94 = w_free_rank_0(kernelContext_37);
    return _S94 + kernelContext_37->params_0->body_count_0;
}

uint w_pulses_0(KernelContext_0 thread* kernelContext_38)
{
    uint _S95 = w_free_list_0(kernelContext_38);
    return _S95 + kernelContext_38->params_0->body_count_0 + 2050U;
}

uint w_marks_0(KernelContext_0 thread* kernelContext_39)
{
    uint _S96 = w_pulses_0(kernelContext_39);
    return _S96 + 4U * kernelContext_39->params_0->chunk_count_0;
}

uint w_carry_0(KernelContext_0 thread* kernelContext_40)
{
    uint _S97 = w_marks_0(kernelContext_40);
    return _S97 + kernelContext_40->params_0->chunk_count_0;
}

uint w_il_tube_0(KernelContext_0 thread* kernelContext_41)
{
    uint _S98 = w_carry_0(kernelContext_41);
    return _S98 + 2U * kernelContext_41->params_0->chunk_count_0 + kernelContext_41->params_0->body_count_0;
}

uint w_host_breaks_0(KernelContext_0 thread* kernelContext_42)
{
    uint _S99 = w_il_tube_0(kernelContext_42);
    return _S99 + 2U * kernelContext_42->params_0->chunk_count_0;
}

uint w_cs_rows_0(KernelContext_0 thread* kernelContext_43)
{
    uint _S100 = w_host_breaks_0(kernelContext_43);
    return _S100 + 1U + kernelContext_43->params_0->bond_count_0;
}

uint cs_rows_0(KernelContext_0 thread* kernelContext_44)
{
    uint _S101 = w_cs_rows_0(kernelContext_44);
    return min(*(kernelContext_44->work_0+_S101), kernelContext_44->params_0->cs_row_cap_0);
}

uint cs_row_0(uint r_3, KernelContext_0 thread* kernelContext_45)
{
    return 8U * (kernelContext_45->params_0->cs_row_offset_0 + r_3);
}

float cs_angular_0(uint b_19, float3 r_4, float3 u_0, KernelContext_0 thread* kernelContext_46)
{
    uint at_0 = 7U * b_19;
    thread Quat_0 _S102 = quat_of_0(float4(*(kernelContext_46->bodies_0+(at_0 + 1U))) );
    Quat_0 _S103 = conj_0(&_S102);
    float3 _S104 = cross(r_4, u_0);
    thread Quat_0 _S105 = _S103;
    float3 _S106 = rotate_0(&_S105, _S104);
    return dot(_S106 * (float4(*(kernelContext_46->bodies_0+(at_0 + 2U))) ).xyz, _S106);
}

bool cs_side_0(uint r_5, uint side_0, uint thread* k_5, uint thread* s_2, uint thread* ob_0, uint thread* co_0, float3 thread* p_1, float3 thread* u_1, float thread* v_2, float thread* m_eff_1, float thread* t_in_0, KernelContext_0 thread* kernelContext_47)
{
    *t_in_0 = 0.0f;
    *k_5 = 4294967295U;
    *s_2 = 4294967295U;
    *ob_0 = 4294967295U;
    *co_0 = 4294967295U;
    float3 _S107 = float3(0.0f) ;
    *p_1 = _S107;
    *u_1 = _S107;
    *v_2 = 0.0f;
    *m_eff_1 = 0.0f;
    uint _S108 = cs_row_0(r_5, kernelContext_47);
    uint4 ids_1 = (as_type<uint4>((float4(*(kernelContext_47->engine_contacts_0+_S108)) )));
    if((ids_1.w) == 0U)
    {
        return false;
    }
    bool _S109 = side_0 == 0U;
    uint cm_0;
    if(_S109)
    {
        cm_0 = ids_1.x;
    }
    else
    {
        cm_0 = ids_1.y;
    }
    uint _S110;
    if(_S109)
    {
        _S110 = ids_1.y;
    }
    else
    {
        _S110 = ids_1.x;
    }
    *co_0 = _S110;
    uint _S111 = (uint4(*(kernelContext_47->collider_info_0+2U * cm_0)) ).x;
    *k_5 = _S111;
    bool _S112;
    if(_S111 == 4294967295U)
    {
        _S112 = true;
    }
    else
    {
        _S112 = (*k_5) >= (kernelContext_47->params_0->chunk_count_0);
    }
    if(_S112)
    {
        _S112 = true;
    }
    else
    {
        _S112 = ((uint4(*(kernelContext_47->collider_info_0+2U * *co_0)) ).z) != 2U;
    }
    if(_S112)
    {
        return false;
    }
    uint _S113 = body_of_0(*k_5, kernelContext_47);
    *s_2 = _S113;
    uint _S114 = (as_type<uint>(((float4(*(kernelContext_47->colliders_0+4U * *co_0)) ).x)));
    *ob_0 = _S114;
    if(_S114 == (*s_2))
    {
        _S112 = true;
    }
    else
    {
        _S112 = (*ob_0) >= (kernelContext_47->params_0->max_bodies_0);
    }
    if(_S112)
    {
        return false;
    }
    uint launch_1 = (uint4(*(kernelContext_47->collider_info_0+(2U * *co_0 + 1U))) ).w;
    if(launch_1 != 0U)
    {
        uint _S115 = w_marks_0(kernelContext_47);
        _S112 = (*(kernelContext_47->work_0+(_S115 + *k_5))) == launch_1;
    }
    else
    {
        _S112 = false;
    }
    if(_S112)
    {
        return false;
    }
    uint bs_0 = 7U * *s_2;
    uint bo_0 = 7U * *ob_0;
    float inv_o_0 = (float4(*(kernelContext_47->bodies_0+bo_0)) ).w;
    if(!(inv_o_0 > 0.0f))
    {
        return false;
    }
    float3 n_2 = (float4(*(kernelContext_47->engine_contacts_0+(_S108 + 1U))) ).xyz;
    float3 _S116;
    if(_S109)
    {
        _S116 = - n_2;
    }
    else
    {
        _S116 = n_2;
    }
    *u_1 = _S116;
    Quat_0 _S117 = quat_of_0(float4(*(kernelContext_47->bodies_0+(bs_0 + 1U))) );
    if(_S109)
    {
        _S116 = (float4(*(kernelContext_47->engine_contacts_0+(_S108 + 2U))) ).xyz;
    }
    else
    {
        _S116 = (float4(*(kernelContext_47->engine_contacts_0+(_S108 + 3U))) ).xyz;
    }
    thread Quat_0 _S118 = _S117;
    float3 _S119 = rotate_0(&_S118, _S116);
    Quat_0 _S120 = quat_of_0(float4(*(kernelContext_47->bodies_0+(bo_0 + 1U))) );
    if(_S109)
    {
        _S116 = (float4(*(kernelContext_47->engine_contacts_0+(_S108 + 3U))) ).xyz;
    }
    else
    {
        _S116 = (float4(*(kernelContext_47->engine_contacts_0+(_S108 + 2U))) ).xyz;
    }
    thread Quat_0 _S121 = _S120;
    float3 _S122 = rotate_0(&_S121, _S116);
    float3 _S123 = (float4(*(kernelContext_47->bodies_0+bs_0)) ).xyz + _S119;
    *p_1 = _S123;
    float gap_0 = dot(_S123 - ((float4(*(kernelContext_47->bodies_0+bo_0)) ).xyz + _S122), *u_1);
    float _S124 = dot((float4(*(kernelContext_47->bodies_0+(bo_0 + 3U))) ).xyz + cross((float4(*(kernelContext_47->bodies_0+(bo_0 + 4U))) ).xyz, _S122) - ((float4(*(kernelContext_47->bodies_0+(bs_0 + 3U))) ).xyz + cross((float4(*(kernelContext_47->bodies_0+(bs_0 + 4U))) ).xyz, _S119)), *u_1);
    *v_2 = _S124;
    if(!(_S124 > (kernelContext_47->params_0->strike_speed_0)))
    {
        return false;
    }
    float _S125 = (float4(*(kernelContext_47->bodies_0+bs_0)) ).w;
    float _S126 = cs_angular_0(*s_2, _S119, *u_1, kernelContext_47);
    float _S127 = _S125 + _S126 + inv_o_0;
    float _S128 = cs_angular_0(*ob_0, _S122, *u_1, kernelContext_47);
    float w_1 = _S127 + _S128;
    if(!(w_1 > 0.0f))
    {
        return false;
    }
    *m_eff_1 = 1.0f / w_1;
    *t_in_0 = clamp(gap_0 / *v_2, 0.0f, kernelContext_47->params_0->dt_0);
    return true;
}

uint3 cs_identity_0(uint r_6, uint side_1, KernelContext_0 thread* kernelContext_48)
{
    uint _S129 = cs_row_0(r_6, kernelContext_48);
    uint4 ids_2 = (as_type<uint4>((float4(*(kernelContext_48->engine_contacts_0+_S129)) )));
    uint3 _S130;
    if(side_1 == 0U)
    {
        _S130 = uint3(ids_2.x, ids_2.y, 2U * ids_2.z);
    }
    else
    {
        _S130 = uint3(ids_2.y, ids_2.x, 2U * ids_2.z + 1U);
    }
    return _S130;
}

void cs_pick_0(uint r_7, KernelContext_0 thread* kernelContext_49)
{
    uint _S131 = cs_rows_0(kernelContext_49);
    if(r_7 >= _S131)
    {
        return;
    }
    uint side_2 = 0U;
    for(;;)
    {
        if(side_2 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_6;
        thread uint s_3;
        thread uint ob_1;
        thread uint co_1;
        thread float3 p_2;
        thread float3 u_2;
        thread float v_3;
        thread float m_eff_2;
        thread float t_in_1;
        bool _S132 = cs_side_0(r_7, side_2, &k_6, &s_3, &ob_1, &co_1, &p_2, &u_2, &v_3, &m_eff_2, &t_in_1, kernelContext_49);
        bool _S133;
        if(!_S132)
        {
            _S133 = true;
        }
        else
        {
            uint _S134 = (as_type<uint>((m_eff_2 * v_3)));
            uint _S135 = a_cs_0(s_3, kernelContext_49);
            uint _S136 = atomic_load_explicit(kernelContext_49->atom_0+_S135, memory_order_relaxed);
            _S133 = _S134 != _S136;
        }
        if(_S133)
        {
            side_2 = side_2 + 1U;
            continue;
        }
        uint3 _S137 = cs_identity_0(r_7, side_2, kernelContext_49);
        uint _S138 = a_cs_0(s_3, kernelContext_49);
        uint _S139 = atomic_load_explicit(kernelContext_49->atom_0+(_S138 + 2U), memory_order_relaxed);
        if((~_S139) != (_S137.x))
        {
            side_2 = side_2 + 1U;
            continue;
        }
        uint _S140 = atomic_load_explicit(kernelContext_49->atom_0+(_S138 + 9U), memory_order_relaxed);
        if((~_S140) != (_S137.y))
        {
            side_2 = side_2 + 1U;
            continue;
        }
        uint _S141 = atomic_load_explicit(kernelContext_49->atom_0+(_S138 + 10U), memory_order_relaxed);
        if((~_S141) != (_S137.z))
        {
            side_2 = side_2 + 1U;
            continue;
        }
        atomic_store_explicit(kernelContext_49->atom_0+(_S138 + 11U), 2U * r_7 + side_2 + 1U, memory_order_relaxed);
        side_2 = side_2 + 1U;
    }
    return;
}

void cs_pick_1(uint r_8, KernelContext_0 thread* kernelContext_50)
{
    uint _S142 = cs_rows_0(kernelContext_50);
    if(r_8 >= _S142)
    {
        return;
    }
    uint side_3 = 0U;
    for(;;)
    {
        if(side_3 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_7;
        thread uint s_4;
        thread uint ob_2;
        thread uint co_2;
        thread float3 p_3;
        thread float3 u_3;
        thread float v_4;
        thread float m_eff_3;
        thread float t_in_2;
        bool _S143 = cs_side_0(r_8, side_3, &k_7, &s_4, &ob_2, &co_2, &p_3, &u_3, &v_4, &m_eff_3, &t_in_2, kernelContext_50);
        bool _S144;
        if(!_S143)
        {
            _S144 = true;
        }
        else
        {
            uint _S145 = (as_type<uint>((m_eff_3 * v_4)));
            uint _S146 = a_cs_0(s_4, kernelContext_50);
            uint _S147 = atomic_load_explicit(kernelContext_50->atom_0+_S146, memory_order_relaxed);
            _S144 = _S145 != _S147;
        }
        if(_S144)
        {
            side_3 = side_3 + 1U;
            continue;
        }
        uint3 _S148 = cs_identity_0(r_8, side_3, kernelContext_50);
        uint _S149 = a_cs_0(s_4, kernelContext_50);
        uint _S150 = atomic_load_explicit(kernelContext_50->atom_0+(_S149 + 2U), memory_order_relaxed);
        if((~_S150) != (_S148.x))
        {
            side_3 = side_3 + 1U;
            continue;
        }
        uint _S151 = atomic_load_explicit(kernelContext_50->atom_0+(_S149 + 9U), memory_order_relaxed);
        if((~_S151) != (_S148.y))
        {
            side_3 = side_3 + 1U;
            continue;
        }
        uint _S152 = atomic_fetch_max_explicit(kernelContext_50->atom_0+(_S149 + 10U), ~_S148.z, memory_order_relaxed);
        side_3 = side_3 + 1U;
    }
    return;
}

void cs_pick_2(uint r_9, KernelContext_0 thread* kernelContext_51)
{
    uint _S153 = cs_rows_0(kernelContext_51);
    if(r_9 >= _S153)
    {
        return;
    }
    uint side_4 = 0U;
    for(;;)
    {
        if(side_4 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_8;
        thread uint s_5;
        thread uint ob_3;
        thread uint co_3;
        thread float3 p_4;
        thread float3 u_4;
        thread float v_5;
        thread float m_eff_4;
        thread float t_in_3;
        bool _S154 = cs_side_0(r_9, side_4, &k_8, &s_5, &ob_3, &co_3, &p_4, &u_4, &v_5, &m_eff_4, &t_in_3, kernelContext_51);
        bool _S155;
        if(!_S154)
        {
            _S155 = true;
        }
        else
        {
            uint _S156 = (as_type<uint>((m_eff_4 * v_5)));
            uint _S157 = a_cs_0(s_5, kernelContext_51);
            uint _S158 = atomic_load_explicit(kernelContext_51->atom_0+_S157, memory_order_relaxed);
            _S155 = _S156 != _S158;
        }
        if(_S155)
        {
            side_4 = side_4 + 1U;
            continue;
        }
        uint3 _S159 = cs_identity_0(r_9, side_4, kernelContext_51);
        uint _S160 = a_cs_0(s_5, kernelContext_51);
        uint _S161 = atomic_load_explicit(kernelContext_51->atom_0+(_S160 + 2U), memory_order_relaxed);
        if((~_S161) != (_S159.x))
        {
            side_4 = side_4 + 1U;
            continue;
        }
        uint _S162 = atomic_fetch_max_explicit(kernelContext_51->atom_0+(_S160 + 9U), ~_S159.y, memory_order_relaxed);
        side_4 = side_4 + 1U;
    }
    return;
}

void cs_pick_3(uint r_10, KernelContext_0 thread* kernelContext_52)
{
    uint _S163 = cs_rows_0(kernelContext_52);
    if(r_10 >= _S163)
    {
        return;
    }
    uint side_5 = 0U;
    for(;;)
    {
        if(side_5 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_9;
        thread uint s_6;
        thread uint ob_4;
        thread uint co_4;
        thread float3 p_5;
        thread float3 u_5;
        thread float v_6;
        thread float m_eff_5;
        thread float t_in_4;
        bool _S164 = cs_side_0(r_10, side_5, &k_9, &s_6, &ob_4, &co_4, &p_5, &u_5, &v_6, &m_eff_5, &t_in_4, kernelContext_52);
        bool _S165;
        if(!_S164)
        {
            _S165 = true;
        }
        else
        {
            uint _S166 = (as_type<uint>((m_eff_5 * v_6)));
            uint _S167 = a_cs_0(s_6, kernelContext_52);
            uint _S168 = atomic_load_explicit(kernelContext_52->atom_0+_S167, memory_order_relaxed);
            _S165 = _S166 != _S168;
        }
        if(_S165)
        {
            side_5 = side_5 + 1U;
            continue;
        }
        uint3 _S169 = cs_identity_0(r_10, side_5, kernelContext_52);
        uint _S170 = a_cs_0(s_6, kernelContext_52);
        uint _S171 = atomic_fetch_max_explicit(kernelContext_52->atom_0+(_S170 + 2U), ~_S169.x, memory_order_relaxed);
        side_5 = side_5 + 1U;
    }
    return;
}

struct IlPlace_0
{
    float along_0;
    float radial_0;
    bool entry_0;
    bool crossed_0;
};

bool il_crossed_0(uint k_10, float3 a_1, float3 d_5, float length_0, float r_11, KernelContext_0 thread* kernelContext_53)
{
    thread Quat_0 q_8;
    float3 _S172 = chunk_box_world_0(k_10, &q_8, kernelContext_53);
    uint _S173 = 3U * k_10;
    Quat_0 _S174 = quat_of_0(float4(*(kernelContext_53->geometry_0+(_S173 + 2U))) );
    thread Quat_0 _S175 = q_8;
    thread Quat_0 _S176 = _S174;
    Quat_0 _S177 = quat_mul_0(&_S175, &_S176);
    thread Quat_0 _S178 = _S177;
    Quat_0 _S179 = normalized_0(&_S178);
    float3 half_0 = (float4(*(kernelContext_53->geometry_0+(_S173 + 1U))) ).xyz;
    thread Quat_0 _S180 = _S179;
    Quat_0 _S181 = conj_0(&_S180);
    float3 _S182 = a_1 - _S172;
    thread Quat_0 _S183 = _S181;
    float3 _S184 = rotate_0(&_S183, _S182);
    thread Quat_0 _S185 = _S181;
    float3 _S186 = rotate_0(&_S185, d_5);
    float lo_0 = 0.0f;
    float hi_0 = length_0;
    uint pass_0 = 0U;
    for(;;)
    {
        if(pass_0 < 40U)
        {
        }
        else
        {
            break;
        }
        float _S187 = hi_0 - lo_0;
        float m1_0 = lo_0 + _S187 / 3.0f;
        float m2_0 = hi_0 - _S187 / 3.0f;
        float3 _S188 = float3(0.0f) ;
        float3 e1_0 = max(abs(_S184 + _S186 * float3(m1_0) ) - half_0, _S188);
        float3 e2_0 = max(abs(_S184 + _S186 * float3(m2_0) ) - half_0, _S188);
        if((dot(e1_0, e1_0)) <= (dot(e2_0, e2_0)))
        {
            hi_0 = m2_0;
        }
        else
        {
            lo_0 = m1_0;
        }
        pass_0 = pass_0 + 1U;
    }
    float3 e_1 = max(abs(_S184 + _S186 * float3((0.5f * (lo_0 + hi_0))) ) - half_0, float3(0.0f) );
    return (dot(e_1, e_1)) < (0.99980002641677856f * r_11 * r_11);
}

IlPlace_0 il_place_0(uint k_11, uint entry_1, float3 contact_4, float3 d_6, float r_12, float h_0, KernelContext_0 thread* kernelContext_54)
{
    uint _S189 = body_of_0(k_11, kernelContext_54);
    thread Quat_0 q_9;
    thread float3 origin_2;
    structure_pose_0(_S189, 7U * _S189, &q_9, &origin_2, kernelContext_54);
    float3 _S190 = (float4(*(kernelContext_54->chunks_0+4U * k_11)) ).xyz;
    thread Quat_0 _S191 = q_9;
    float3 _S192 = rotate_0(&_S191, _S190);
    float3 rel_1 = origin_2 + _S192 - contact_4;
    thread IlPlace_0 p_6;
    float _S193 = dot(rel_1, d_6);
    (&p_6)->along_0 = _S193;
    (&p_6)->radial_0 = length(rel_1 - d_6 * float3(_S193) );
    (&p_6)->entry_0 = k_11 == entry_1;
    bool _S194 = il_crossed_0(k_11, contact_4 - d_6 * float3(r_12) , d_6, h_0 + 2.0f * r_12, r_12, kernelContext_54);
    (&p_6)->crossed_0 = _S194;
    return p_6;
}

bool il_plug_0(uint outcome_0, float r_13, float h_1, const IlPlace_0 thread* p_7)
{
    bool _S195;
    if((outcome_0 & 8U) != 0U)
    {
        if(p_7->entry_0)
        {
            _S195 = true;
        }
        else
        {
            _S195 = p_7->crossed_0;
        }
        if(_S195)
        {
            _S195 = true;
        }
        else
        {
            float _S196 = p_7->along_0;
            if((p_7->along_0) >= 0.0f)
            {
                _S195 = _S196 <= h_1;
            }
            else
            {
                _S195 = false;
            }
            if(_S195)
            {
                _S195 = (p_7->radial_0) <= (r_13 + _S196);
            }
            else
            {
                _S195 = false;
            }
        }
    }
    else
    {
        _S195 = false;
    }
    return _S195;
}

bool il_scab_0(uint outcome_1, float r_14, float h_2, float scab_0, const IlPlace_0 thread* p_8)
{
    bool _S197;
    if((outcome_1 & 4U) != 0U)
    {
        _S197 = (p_8->along_0) >= (h_2 - scab_0);
    }
    else
    {
        _S197 = false;
    }
    if(_S197)
    {
        _S197 = (p_8->along_0) <= h_2;
    }
    else
    {
        _S197 = false;
    }
    if(_S197)
    {
        _S197 = (p_8->radial_0) <= (r_14 + h_2);
    }
    else
    {
        _S197 = false;
    }
    return _S197;
}

bool il_crater_0(uint outcome_2, float r_15, float depth_0, float a_2, const IlPlace_0 thread* p_9)
{
    bool _S198;
    if((outcome_2 & 2U) != 0U)
    {
        _S198 = (p_9->along_0) >= 0.0f;
    }
    else
    {
        _S198 = false;
    }
    if(_S198)
    {
        _S198 = (p_9->along_0) <= depth_0;
    }
    else
    {
        _S198 = false;
    }
    if(_S198)
    {
        _S198 = (p_9->radial_0) <= (max(r_15, a_2));
    }
    else
    {
        _S198 = false;
    }
    return _S198;
}

uint a_counters_1(KernelContext_0 thread* kernelContext_55)
{
    uint _S199 = a_best_root_0(kernelContext_55);
    return _S199 + kernelContext_55->params_0->body_count_0;
}

uint a_strike_dist_0(KernelContext_0 thread* kernelContext_56)
{
    uint _S200 = a_cs_0(0U, kernelContext_56);
    return _S200 + 12U * kernelContext_56->params_0->body_count_0;
}

uint a_events_0(KernelContext_0 thread* kernelContext_57)
{
    uint _S201 = a_strike_dist_0(kernelContext_57);
    return _S201 + kernelContext_57->params_0->chunk_count_0;
}

void event_broken_0(uint bond_0, KernelContext_0 thread* kernelContext_58)
{
    if((kernelContext_58->params_0->ev_broken_cap_0) == 0U)
    {
        return;
    }
    uint _S202 = a_counters_1(kernelContext_58);
    uint i_0 = atomic_fetch_add_explicit(kernelContext_58->atom_0+(_S202 + 20U), 1U, memory_order_relaxed);
    if(i_0 < (kernelContext_58->params_0->ev_broken_cap_0))
    {
        uint _S203 = a_events_0(kernelContext_58);
        atomic_store_explicit(kernelContext_58->atom_0+(_S203 + i_0), bond_0, memory_order_relaxed);
    }
    else
    {
        uint _S204 = atomic_fetch_or_explicit(kernelContext_58->atom_0+(_S202 + 3U), 128U, memory_order_relaxed);
    }
    return;
}

void il_breaks_0(uint i_1, KernelContext_0 thread* kernelContext_59)
{
    bool cut_0;
    if(i_1 >= (kernelContext_59->params_0->bond_count_0))
    {
        cut_0 = true;
    }
    else
    {
        uint _S205 = w_alive_0(kernelContext_59);
        cut_0 = (*(kernelContext_59->work_0+(_S205 + i_1))) == 0U;
    }
    if(cut_0)
    {
        return;
    }
    uint4 _S206 = uint4(*(kernelContext_59->bonds_0+i_1)) ;
    uint _S207 = _S206.x;
    uint _S208 = body_of_0(_S207, kernelContext_59);
    bool _S209 = il_struck_0(_S208, kernelContext_59);
    if(!_S209)
    {
        return;
    }
    uint _S210 = lp_body_0(_S208, kernelContext_59);
    float4 _S211 = float4(*(kernelContext_59->lp_0+_S210)) ;
    float4 _S212 = float4(*(kernelContext_59->lp_0+(_S210 + 1U))) ;
    uint outcome_3 = (as_type<uint>((_S211.w)));
    if((outcome_3 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_5;
    thread float3 d_7;
    thread float speed_4;
    il_path_0(_S208, &contact_5, &d_7, &speed_4, kernelContext_59);
    uint _S213 = il_entry_0(_S208, kernelContext_59);
    IlStriker_0 _S214 = il_striker_0(_S208, kernelContext_59);
    float _S215 = max(_S214.radius_0, 0.00100000004749745f);
    float h_3 = _S211.x;
    IlPlace_0 _S216 = il_place_0(_S207, _S213, contact_5, d_7, _S215, h_3, kernelContext_59);
    IlPlace_0 _S217 = il_place_0(_S206.y, _S213, contact_5, d_7, _S215, h_3, kernelContext_59);
    thread IlPlace_0 _S218 = _S216;
    bool _S219 = il_plug_0(outcome_3, _S215, h_3, &_S218);
    thread IlPlace_0 _S220 = _S217;
    bool _S221 = il_plug_0(outcome_3, _S215, h_3, &_S220);
    if(_S219 != _S221)
    {
        cut_0 = true;
    }
    else
    {
        float _S222 = _S212.y;
        thread IlPlace_0 _S223 = _S216;
        bool _S224 = il_scab_0(outcome_3, _S215, h_3, _S222, &_S223);
        thread IlPlace_0 _S225 = _S217;
        bool _S226 = il_scab_0(outcome_3, _S215, h_3, _S222, &_S225);
        cut_0 = _S224 != _S226;
    }
    if(cut_0)
    {
        cut_0 = true;
    }
    else
    {
        float _S227 = _S212.x;
        float _S228 = _S212.z;
        thread IlPlace_0 _S229 = _S216;
        bool _S230 = il_crater_0(outcome_3, _S215, _S227, _S228, &_S229);
        cut_0 = _S230;
    }
    if(cut_0)
    {
        cut_0 = true;
    }
    else
    {
        float _S231 = _S212.x;
        float _S232 = _S212.z;
        thread IlPlace_0 _S233 = _S217;
        bool _S234 = il_crater_0(outcome_3, _S215, _S231, _S232, &_S233);
        cut_0 = _S234;
    }
    if(cut_0)
    {
        uint _S235 = w_alive_0(kernelContext_59);
        *(kernelContext_59->work_0+(_S235 + i_1)) = 0U;
        uint _S236 = a_dirty_0(kernelContext_59);
        uint _S237 = atomic_fetch_or_explicit(kernelContext_59->atom_0+(_S236 + _S208), 1U, memory_order_relaxed);
        uint _S238 = a_counters_1(kernelContext_59);
        uint _S239 = atomic_fetch_add_explicit(kernelContext_59->atom_0+_S238, 1U, memory_order_relaxed);
        uint _S240 = atomic_fetch_add_explicit(kernelContext_59->atom_0+(_S238 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_1, kernelContext_59);
        uint _S241 = atomic_fetch_add_explicit(kernelContext_59->atom_0+(_S238 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

float3 to_rubble_0(float3 v_7)
{
    return float3(v_7.x, v_7.z, - v_7.y);
}

float read64_0(uint at_1, float scale_0, KernelContext_0 thread* kernelContext_60)
{
    uint _S242 = atomic_load_explicit(kernelContext_60->atom_0+(at_1 + 1U), memory_order_relaxed);
    int hi_1 = (as_type<int>((_S242)));
    uint lo_1 = atomic_load_explicit(kernelContext_60->atom_0+at_1, memory_order_relaxed);
    return (float(hi_1) * 4.294967296e+09f + float(lo_1)) / scale_0;
}

void il_carry_0(uint k_12, KernelContext_0 thread* kernelContext_61)
{
    if(k_12 >= (kernelContext_61->params_0->chunk_count_0))
    {
        return;
    }
    uint _S243 = w_carry_0(kernelContext_61);
    uint _S244 = _S243 + k_12;
    uint device* _S245 = kernelContext_61->work_0+_S244;
    uint c_2 = *_S245;
    if((*_S245) == 0U)
    {
        return;
    }
    *(kernelContext_61->work_0+_S244) = 0U;
    uint b0_0 = c_2 - 1U;
    bool _S246 = il_struck_0(b0_0, kernelContext_61);
    if(!_S246)
    {
        return;
    }
    thread float3 contact_6;
    thread float3 d_8;
    thread float speed_5;
    il_path_0(b0_0, &contact_6, &d_8, &speed_5, kernelContext_61);
    float3 dr_0 = to_rubble_0(d_8);
    IlStriker_0 _S247 = il_striker_0(b0_0, kernelContext_61);
    uint _S248 = a_il_0(b0_0, kernelContext_61);
    float _S249 = read64_0(_S248 + 2U, kernelContext_61->params_0->scale_m_0, kernelContext_61);
    float3 v_wall_0 = (float4(*(kernelContext_61->bodies_0+(7U * b0_0 + 3U))) ).xyz;
    uint _S250 = 7U * _S247.body_0;
    float3 v_shot_0 = (float4(*(kernelContext_61->bodies_0+(_S250 + 3U))) ).xyz;
    float closing_0 = dot(v_shot_0 - v_wall_0, dr_0);
    float v_r_0 = _S247.mass_0 * closing_0 / (_S247.mass_0 + _S249);
    float3 _S251 = v_shot_0 + dr_0 * float3((v_r_0 - closing_0)) ;
    float3 _S252 = v_wall_0 + dr_0 * float3(v_r_0) ;
    float _S253 = il_t_in_0(b0_0, kernelContext_61);
    float3 _S254 = (float4(*(kernelContext_61->bodies_0+_S250)) ).xyz + dr_0 * float3(((speed_5 - v_r_0) * clamp(_S253, 0.0f, kernelContext_61->params_0->dt_0))) ;
    uint _S255 = body_of_0(k_12, kernelContext_61);
    uint region_0 = 0U;
    for(;;)
    {
        if(region_0 < 2U)
        {
        }
        else
        {
            break;
        }
        uint s_at_0 = 7U * (_S247.body_0 + region_0 * kernelContext_61->params_0->max_bodies_0);
        (*(kernelContext_61->bodies_0+s_at_0)).xyz = _S254;
        (*(kernelContext_61->bodies_0+(s_at_0 + 3U))).xyz = _S251;
        (*(kernelContext_61->bodies_0+(7U * (_S255 + region_0 * kernelContext_61->params_0->max_bodies_0) + 3U))).xyz = _S252;
        region_0 = region_0 + 1U;
    }
    return;
}

void add64_0(uint at_2, float value_1, float scale_1, KernelContext_0 thread* kernelContext_62)
{
    float x_1 = round(value_1 * scale_1);
    float x_2;
    if(!((abs(x_1)) < 1.073741824e+09f))
    {
        uint _S256 = a_counters_1(kernelContext_62);
        uint _S257 = atomic_fetch_or_explicit(kernelContext_62->atom_0+(_S256 + 3U), 2U, memory_order_relaxed);
        x_2 = 0.0f;
    }
    else
    {
        x_2 = x_1;
    }
    int v_8 = int(x_2);
    uint lo_2 = (as_type<uint>((v_8)));
    uint old_0 = atomic_fetch_add_explicit(kernelContext_62->atom_0+at_2, lo_2, memory_order_relaxed);
    uint carry_0;
    if((old_0 + lo_2) < old_0)
    {
        carry_0 = 1U;
    }
    else
    {
        carry_0 = 0U;
    }
    uint _S258;
    if(v_8 < int(0))
    {
        _S258 = 4294967295U;
    }
    else
    {
        _S258 = 0U;
    }
    uint hi_2 = _S258 + carry_0;
    if(hi_2 != 0U)
    {
        uint _S259 = atomic_fetch_add_explicit(kernelContext_62->atom_0+(at_2 + 1U), hi_2, memory_order_relaxed);
    }
    return;
}

void il_mark_0(uint k_13, KernelContext_0 thread* kernelContext_63)
{
    if(k_13 >= (kernelContext_63->params_0->chunk_count_0))
    {
        return;
    }
    uint _S260 = body_of_0(k_13, kernelContext_63);
    bool _S261 = il_struck_0(_S260, kernelContext_63);
    if(!_S261)
    {
        return;
    }
    uint _S262 = lp_body_0(_S260, kernelContext_63);
    float4 _S263 = float4(*(kernelContext_63->lp_0+_S262)) ;
    float4 _S264 = float4(*(kernelContext_63->lp_0+(_S262 + 1U))) ;
    uint outcome_4 = (as_type<uint>((_S263.w)));
    if((outcome_4 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_7;
    thread float3 d_9;
    thread float speed_6;
    il_path_0(_S260, &contact_7, &d_9, &speed_6, kernelContext_63);
    uint _S265 = il_entry_0(_S260, kernelContext_63);
    IlStriker_0 _S266 = il_striker_0(_S260, kernelContext_63);
    float _S267 = max(_S266.radius_0, 0.00100000004749745f);
    float _S268 = _S263.x;
    IlPlace_0 _S269 = il_place_0(k_13, _S265, contact_7, d_9, _S267, _S268, kernelContext_63);
    thread IlPlace_0 _S270 = _S269;
    bool _S271 = il_plug_0(outcome_4, _S267, _S268, &_S270);
    if((_S266.launch_0) != 0U)
    {
        float2 _S272 = il_interval_0(k_13, contact_7 - d_9 * float3(_S266.bound_0) , d_9, _S266.bound_0, kernelContext_63);
        float _S273 = _S272.x;
        float _S274 = _S272.y;
        bool path_0;
        if(_S273 <= _S274)
        {
            path_0 = _S273 <= (_S268 + 2.0f * _S266.bound_0);
        }
        else
        {
            path_0 = false;
        }
        if(path_0)
        {
            path_0 = _S274 >= 0.0f;
        }
        else
        {
            path_0 = false;
        }
        if(_S271)
        {
            path_0 = true;
        }
        if(path_0)
        {
            path_0 = true;
        }
        else
        {
            float _S275 = _S264.y;
            thread IlPlace_0 _S276 = _S269;
            bool _S277 = il_scab_0(outcome_4, _S267, _S268, _S275, &_S276);
            path_0 = _S277;
        }
        if(path_0)
        {
            path_0 = true;
        }
        else
        {
            float _S278 = _S264.x;
            float _S279 = _S264.z;
            thread IlPlace_0 _S280 = _S269;
            bool _S281 = il_crater_0(outcome_4, _S267, _S278, _S279, &_S280);
            path_0 = _S281;
        }
        if(path_0)
        {
            uint _S282 = w_marks_0(kernelContext_63);
            *(kernelContext_63->work_0+(_S282 + k_13)) = _S266.launch_0;
        }
    }
    if(_S271)
    {
        uint _S283 = w_carry_0(kernelContext_63);
        *(kernelContext_63->work_0+(_S283 + k_13)) = _S260 + 1U;
        uint _S284 = a_il_0(_S260, kernelContext_63);
        add64_0(_S284 + 2U, (float4(*(kernelContext_63->chunks_0+4U * k_13)) ).w, kernelContext_63->params_0->scale_m_0, kernelContext_63);
    }
    return;
}

struct JointMaterial_0
{
    float4 strength_0;
    float4 energy_0;
    float4 dif_0;
    float4 misc_0;
    uint4 kind_flags_0;
};

float dif_factor_0(const JointMaterial_0 thread* mat_0, float strain_rate_0)
{
    float r_16 = abs(strain_rate_0);
    float4 _S285 = mat_0->dif_0;
    float ref_0 = mat_0->dif_0.x;
    if(r_16 <= ref_0)
    {
        return 1.0f;
    }
    float _S286 = _S285.z;
    float f_0;
    if(r_16 <= _S286)
    {
        float _S287 = (metal::fast::divide((r_16), (ref_0)));
        float _S288 = (metal::fast::pow((_S287), (_S285.y)));
        f_0 = _S288;
    }
    else
    {
        float _S289 = (metal::fast::divide((_S286), (ref_0)));
        float _S290 = (metal::fast::pow((_S289), (_S285.y)));
        float _S291 = (metal::fast::divide((r_16), (_S286)));
        float _S292 = (metal::fast::pow((_S291), (_S285.w)));
        f_0 = _S290 * _S292;
    }
    return clamp(f_0, 1.0f, mat_0->misc_0.x);
}

void il_impulse_0(uint b_20, uint sb_0, float m_shot_0, float3 contact_8, float3 d_10, float j_0, KernelContext_0 thread* kernelContext_64)
{
    float3 jr_0 = to_rubble_0(d_10) * float3(j_0) ;
    uint at_3 = 7U * b_20;
    float inv_mass_1 = (float4(*(kernelContext_64->bodies_0+at_3)) ).w;
    float3 _S293 = jr_0 * float3(inv_mass_1) ;
    float3 _S294 = float3(0.0f) ;
    float3 dw_0;
    if(inv_mass_1 > 0.0f)
    {
        Quat_0 q_10 = quat_of_0(float4(*(kernelContext_64->bodies_0+(at_3 + 1U))) );
        float3 r_17 = to_rubble_0(contact_8) - (float4(*(kernelContext_64->bodies_0+at_3)) ).xyz;
        float3 _S295 = (float4(*(kernelContext_64->bodies_0+(at_3 + 2U))) ).xyz;
        thread Quat_0 _S296 = q_10;
        Quat_0 _S297 = conj_0(&_S296);
        float3 _S298 = cross(r_17, jr_0);
        thread Quat_0 _S299 = _S297;
        float3 _S300 = rotate_0(&_S299, _S298);
        float3 _S301 = _S295 * _S300;
        thread Quat_0 _S302 = q_10;
        float3 _S303 = rotate_0(&_S302, _S301);
        dw_0 = _S303;
    }
    else
    {
        dw_0 = _S294;
    }
    uint region_1 = 0U;
    for(;;)
    {
        if(region_1 < 2U)
        {
        }
        else
        {
            break;
        }
        uint s_at_1 = 7U * (sb_0 + region_1 * kernelContext_64->params_0->max_bodies_0) + 3U;
        (*(kernelContext_64->bodies_0+s_at_1)).xyz = (float4(*(kernelContext_64->bodies_0+s_at_1)) ).xyz - jr_0 / float3(m_shot_0) ;
        uint w_at_0 = 7U * (b_20 + region_1 * kernelContext_64->params_0->max_bodies_0);
        uint _S304 = w_at_0 + 3U;
        (*(kernelContext_64->bodies_0+_S304)).xyz = (float4(*(kernelContext_64->bodies_0+_S304)) ).xyz + _S293;
        uint _S305 = w_at_0 + 4U;
        (*(kernelContext_64->bodies_0+_S305)).xyz = (float4(*(kernelContext_64->bodies_0+_S305)) ).xyz + dw_0;
        region_1 = region_1 + 1U;
    }
    return;
}

void il_strike_0(uint b_21, KernelContext_0 thread* kernelContext_65)
{
    bool damage_0;
    if(b_21 >= (kernelContext_65->params_0->body_count_0))
    {
        damage_0 = true;
    }
    else
    {
        bool _S306 = il_struck_0(b_21, kernelContext_65);
        damage_0 = !_S306;
    }
    if(damage_0)
    {
        return;
    }
    float _S307 = il_t_in_0(b_21, kernelContext_65);
    uint _S308 = il_entry_0(b_21, kernelContext_65);
    thread float3 contact_9;
    thread float3 d_11;
    thread float speed_7;
    il_path_0(b_21, &contact_9, &d_11, &speed_7, kernelContext_65);
    IlStriker_0 _S309 = il_striker_0(b_21, kernelContext_65);
    float _S310 = max(_S309.radius_0, 0.00100000004749745f);
    if((_S309.launch_0) != 0U)
    {
        uint _S311 = w_marks_0(kernelContext_65);
        damage_0 = (*(kernelContext_65->work_0+(_S311 + _S308))) == (_S309.launch_0);
    }
    else
    {
        damage_0 = false;
    }
    if(damage_0)
    {
        uint _S312 = lp_body_0(b_21, kernelContext_65);
        packed_float4 _S313 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_65->lp_0+_S312) = _S313;
        *(kernelContext_65->lp_0+(_S312 + 1U)) = _S313;
        return;
    }
    uint _S314 = a_il_0(b_21, kernelContext_65);
    uint _S315 = atomic_load_explicit(kernelContext_65->atom_0+_S314, memory_order_relaxed);
    float _S316 = max((as_type<float>((_S315))) - _S310, 9.99999997475242708e-07f);
    uint o_2 = kernelContext_65->params_0->ext_chunks_0 + 4U * _S308;
    float4 _S317 = float4(*(kernelContext_65->ext_0+(o_2 + 1U))) ;
    thread JointMaterial_0 dm_0;
    float4 _S318 = float4(0.0f) ;
    (&dm_0)->strength_0 = _S318;
    (&dm_0)->energy_0 = _S318;
    (&dm_0)->dif_0 = float4(*(kernelContext_65->ext_0+(o_2 + 2U))) ;
    float4 _S319 = float4(*(kernelContext_65->ext_0+(o_2 + 3U))) ;
    float _S320 = _S319.x;
    (&dm_0)->misc_0 = float4(_S320, 0.0f, 0.0f, 0.0f);
    (&dm_0)->kind_flags_0 = uint4(0U) ;
    float nu_0 = _S319.y;
    float e_target_0 = _S319.z / (1.0f - nu_0 * nu_0);
    float e_star_0 = 1.0f / (1.0f / _S309.modulus_0 + 1.0f / e_target_0);
    float _S321 = max(speed_7, 0.00100000004749745f);
    float _S322 = sqrt(_S310);
    float h0_0 = pow(15.0f * _S309.m_eff_0 * _S321 * _S321 / (16.0f * e_star_0 * _S322), 0.40000000596046448f);
    float t_c_0 = 2.94000005722045898f * h0_0 / _S321;
    float force_0 = 1.33333337306976318f * e_star_0 * _S322 * pow(h0_0, 1.5f);
    float a_3 = sqrt(_S310 * h0_0);
    float p0_0 = 3.0f * force_0 / (6.28318548202514648f * a_3 * a_3);
    float ring_0 = (1.0f - 2.0f * nu_0) * p0_0 / 3.0f;
    float k_14;
    if(_S320 > 0.0f)
    {
        float _S323 = _S321 / _S316;
        thread JointMaterial_0 _S324 = dm_0;
        float _S325 = dif_factor_0(&_S324, _S323);
        k_14 = _S325;
    }
    else
    {
        k_14 = 1.0f;
    }
    float ft_0 = k_14 * _S317.y;
    float fc_0 = k_14 * _S317.z;
    float tau_0 = k_14 * _S317.w;
    if(p0_0 > fc_0)
    {
        damage_0 = true;
    }
    else
    {
        damage_0 = ring_0 > ft_0;
    }
    float _S326 = fc_0 * (3.14159274101257324f * _S310 * _S310);
    float _S327 = min(_S326 * _S316, 1.57079637050628662f * (2.0f * _S310 + _S316) * _S316 * _S316 * tau_0);
    float _S328 = 2.0f * _S327;
    float v_bl_0 = sqrt(_S328 / _S309.m_eff_0);
    bool perforate_0;
    if(damage_0)
    {
        perforate_0 = _S321 >= v_bl_0;
    }
    else
    {
        perforate_0 = false;
    }
    float r2_0 = _S310 + _S316;
    float _S329 = _S317.x;
    float plug_0 = _S329 * 3.14159274101257324f * _S316 / 3.0f * (_S310 * _S310 + _S310 * r2_0 + r2_0 * r2_0);
    float v_res_0;
    if(perforate_0)
    {
        v_res_0 = _S309.mass_0 / (_S309.mass_0 + plug_0) * sqrt(max(_S321 * _S321 - v_bl_0 * v_bl_0, 0.0f));
    }
    else
    {
        v_res_0 = 0.0f;
    }
    bool spall_0;
    if(damage_0)
    {
        spall_0 = !perforate_0;
    }
    else
    {
        spall_0 = false;
    }
    float depth_1;
    if(spall_0)
    {
        depth_1 = min(0.5f * _S309.m_eff_0 * _S321 * _S321 / _S326, _S316);
    }
    else
    {
        depth_1 = 0.0f;
    }
    bool crater_0 = depth_1 > a_3;
    float c_3 = sqrt(e_target_0 / _S329);
    float z_t_0 = _S329 * c_3;
    float rho_p_0 = _S309.mass_0 / (4.18879032135009766f * _S310 * _S310 * _S310);
    float z_p_0 = rho_p_0 * sqrt(_S309.modulus_0 / rho_p_0);
    float mean_pressure_0 = force_0 / (3.14159274101257324f * a_3 * a_3);
    float _S330 = min(min(z_t_0 * _S321 * z_p_0 / (z_p_0 + z_t_0), mean_pressure_0), fc_0);
    float source_radius_0;
    if(mean_pressure_0 > fc_0)
    {
        source_radius_0 = max(a_3, _S310);
    }
    else
    {
        source_radius_0 = a_3;
    }
    float pulse_0 = c_3 * t_c_0;
    float back_0 = _S330 * min(source_radius_0 / _S316, 1.0f) * min(2.0f * _S316 / pulse_0, 1.0f);
    if(damage_0)
    {
        spall_0 = !perforate_0;
    }
    else
    {
        spall_0 = false;
    }
    if(spall_0)
    {
        spall_0 = back_0 > ft_0;
    }
    else
    {
        spall_0 = false;
    }
    float scab_1;
    if(spall_0)
    {
        scab_1 = 0.5f * min(pulse_0, _S316);
    }
    else
    {
        scab_1 = 0.0f;
    }
    uint region_2;
    if(damage_0)
    {
        region_2 = 1U;
    }
    else
    {
        region_2 = 0U;
    }
    uint _S331;
    if(crater_0)
    {
        _S331 = 2U;
    }
    else
    {
        _S331 = 0U;
    }
    uint _S332 = region_2 | _S331;
    if(spall_0)
    {
        region_2 = 4U;
    }
    else
    {
        region_2 = 0U;
    }
    uint _S333 = _S332 | region_2;
    if(perforate_0)
    {
        region_2 = 8U;
    }
    else
    {
        region_2 = 0U;
    }
    uint outcome_5 = _S333 | region_2;
    uint _S334 = lp_body_0(b_21, kernelContext_65);
    *(kernelContext_65->lp_0+_S334) = packed_float4(float4(_S316, v_bl_0, v_res_0, (as_type<float>((outcome_5))))) ;
    packed_float4 device* _S335 = kernelContext_65->lp_0+(_S334 + 1U);
    if(crater_0)
    {
        k_14 = depth_1;
    }
    else
    {
        k_14 = 0.0f;
    }
    *_S335 = packed_float4(float4(k_14, scab_1, a_3, _S327)) ;
    if(perforate_0)
    {
        uint _S336 = a_counters_1(kernelContext_65);
        uint _S337 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S336 + 14U), 1U, memory_order_relaxed);
    }
    else
    {
        if(spall_0)
        {
            uint _S338 = a_counters_1(kernelContext_65);
            uint _S339 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S338 + 13U), 1U, memory_order_relaxed);
        }
        else
        {
            if(crater_0)
            {
                uint _S340 = a_counters_1(kernelContext_65);
                uint _S341 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S340 + 12U), 1U, memory_order_relaxed);
            }
            else
            {
                uint _S342 = a_counters_1(kernelContext_65);
                uint _S343 = atomic_fetch_add_explicit(kernelContext_65->atom_0+(_S342 + 11U), 1U, memory_order_relaxed);
            }
        }
    }
    if(perforate_0)
    {
        if((kernelContext_65->params_0->fracture_work_0) != 0U)
        {
            il_impulse_0(b_21, _S309.body_0, _S309.mass_0, contact_9, d_11, _S309.m_eff_0 * (_S321 - sqrt(max(_S321 * _S321 - _S328 / _S309.m_eff_0, 0.0f))), kernelContext_65);
        }
    }
    else
    {
        if(damage_0)
        {
            il_impulse_0(b_21, _S309.body_0, _S309.mass_0, contact_9, d_11, _S309.m_eff_0 * _S321, kernelContext_65);
            float3 _S344 = to_rubble_0(d_11) * float3((_S321 * clamp(_S307, 0.0f, kernelContext_65->params_0->dt_0))) ;
            region_2 = 0U;
            for(;;)
            {
                if(region_2 < 2U)
                {
                }
                else
                {
                    break;
                }
                uint _S345 = 7U * (_S309.body_0 + region_2 * kernelContext_65->params_0->max_bodies_0);
                (*(kernelContext_65->bodies_0+_S345)).xyz = (float4(*(kernelContext_65->bodies_0+_S345)) ).xyz + _S344;
                region_2 = region_2 + 1U;
            }
        }
    }
    return;
}

uint group_uniform_0(uint value_2, uint thread_0)
{
    return value_2;
}

float group_uniform_float_0(float value_3, uint thread_1)
{
    return value_3;
}

void il_run_0(uint b_22, uint i_2, KernelContext_0 thread* kernelContext_66)
{
    bool _S346 = il_struck_0(b_22, kernelContext_66);
    uint r_18;
    if(_S346)
    {
        r_18 = 1U;
    }
    else
    {
        r_18 = 0U;
    }
    if((group_uniform_0(r_18, i_2)) == 0U)
    {
        return;
    }
    IlStriker_0 _S347 = il_striker_0(b_22, kernelContext_66);
    float _S348 = 0.00100000004749745f + 0.01999999955296516f * _S347.radius_0;
    uint _S349 = a_il_0(b_22, kernelContext_66);
    uint _S350 = atomic_load_explicit(kernelContext_66->atom_0+(_S349 + 4U), memory_order_relaxed);
    uint count_0 = atomic_load_explicit(kernelContext_66->atom_0+(_S349 + 1U), memory_order_relaxed);
    uint _S351 = atomic_load_explicit(kernelContext_66->atom_0+_S349, memory_order_relaxed);
    uint rounds_0 = group_uniform_0(count_0, i_2);
    float end_0 = group_uniform_float_0((as_type<float>((_S351))), i_2);
    r_18 = 0U;
    for(;;)
    {
        if(r_18 <= rounds_0)
        {
        }
        else
        {
            break;
        }
        float best_0 = end_0;
        uint j_1 = i_2;
        for(;;)
        {
            if(j_1 < count_0)
            {
            }
            else
            {
                break;
            }
            uint _S352 = w_il_tube_0(kernelContext_66);
            uint at_4 = _S352 + 2U * (_S350 + j_1);
            if((as_type<float>((*(kernelContext_66->work_0+at_4)))) <= (end_0 + _S348))
            {
                best_0 = max(best_0, (as_type<float>((*(kernelContext_66->work_0+(at_4 + 1U))))));
            }
            j_1 = j_1 + 64U;
        }
        (*kernelContext_66->g_il_best_0)[i_2] = best_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint step_1 = 32U;
        for(;;)
        {
            if(step_1 > 0U)
            {
            }
            else
            {
                break;
            }
            if(i_2 < step_1)
            {
                (*kernelContext_66->g_il_best_0)[i_2] = max((*kernelContext_66->g_il_best_0)[i_2], (*kernelContext_66->g_il_best_0)[i_2 + step_1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            step_1 = step_1 >> 1U;
        }
        float next_0 = group_uniform_float_0((*kernelContext_66->g_il_best_0)[int(0)], i_2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!(next_0 > end_0))
        {
            break;
        }
        uint _S353 = r_18 + 1U;
        end_0 = next_0;
        r_18 = _S353;
    }
    if(i_2 == 0U)
    {
        atomic_store_explicit(kernelContext_66->atom_0+_S349, (as_type<uint>((end_0))), memory_order_relaxed);
        if(r_18 > rounds_0)
        {
            uint _S354 = a_counters_1(kernelContext_66);
            uint _S355 = atomic_fetch_or_explicit(kernelContext_66->atom_0+(_S354 + 3U), 256U, memory_order_relaxed);
        }
    }
    return;
}

void il_tube_collect_0(uint k_15, KernelContext_0 thread* kernelContext_67)
{
    thread uint b_23;
    thread float2 t_3;
    bool _S356 = il_tube_0(k_15, &b_23, &t_3, kernelContext_67);
    if(!_S356)
    {
        return;
    }
    uint _S357 = w_il_tube_0(kernelContext_67);
    uint _S358 = a_il_0(b_23, kernelContext_67);
    uint _S359 = atomic_load_explicit(kernelContext_67->atom_0+(_S358 + 4U), memory_order_relaxed);
    uint _S360 = a_il_0(b_23, kernelContext_67);
    uint _S361 = atomic_fetch_add_explicit(kernelContext_67->atom_0+(_S360 + 5U), 1U, memory_order_relaxed);
    uint at_5 = _S357 + 2U * (_S359 + _S361);
    *(kernelContext_67->work_0+at_5) = (as_type<uint>((t_3.x)));
    *(kernelContext_67->work_0+(at_5 + 1U)) = (as_type<uint>((t_3.y)));
    return;
}

uint a_il_cursor_1(KernelContext_0 thread* kernelContext_68)
{
    uint _S362 = a_first_0(0U, kernelContext_68);
    return _S362 + 1024U;
}

void il_tube_base_0(uint b_24, KernelContext_0 thread* kernelContext_69)
{
    bool _S363;
    if(b_24 < (kernelContext_69->params_0->body_count_0))
    {
        bool _S364 = il_struck_0(b_24, kernelContext_69);
        _S363 = _S364;
    }
    else
    {
        _S363 = false;
    }
    if(_S363)
    {
        uint _S365 = a_il_0(b_24, kernelContext_69);
        atomic<uint> device* _S366 = kernelContext_69->atom_0+(_S365 + 4U);
        uint _S367 = a_il_cursor_1(kernelContext_69);
        atomic<uint> device* _S368 = kernelContext_69->atom_0+_S367;
        uint _S369 = atomic_load_explicit(kernelContext_69->atom_0+(_S365 + 1U), memory_order_relaxed);
        uint _S370 = atomic_fetch_add_explicit(_S368, _S369, memory_order_relaxed);
        atomic_store_explicit(_S366, _S370, memory_order_relaxed);
    }
    return;
}

void il_tube_count_0(uint k_16, KernelContext_0 thread* kernelContext_70)
{
    thread uint b_25;
    thread float2 t_4;
    bool _S371 = il_tube_0(k_16, &b_25, &t_4, kernelContext_70);
    if(_S371)
    {
        uint _S372 = a_il_0(b_25, kernelContext_70);
        uint _S373 = atomic_fetch_add_explicit(kernelContext_70->atom_0+(_S372 + 1U), 1U, memory_order_relaxed);
    }
    return;
}

void il_begin_0(uint b_26, KernelContext_0 thread* kernelContext_71)
{
    bool _S374;
    if(b_26 >= (kernelContext_71->params_0->body_count_0))
    {
        _S374 = true;
    }
    else
    {
        bool _S375 = il_struck_0(b_26, kernelContext_71);
        _S374 = !_S375;
    }
    if(_S374)
    {
        return;
    }
    thread float3 contact_10;
    thread float3 d_12;
    thread float speed_8;
    il_path_0(b_26, &contact_10, &d_12, &speed_8, kernelContext_71);
    uint _S376 = il_entry_0(b_26, kernelContext_71);
    IlStriker_0 _S377 = il_striker_0(b_26, kernelContext_71);
    float2 _S378 = il_interval_0(_S376, contact_10, d_12, _S377.radius_0, kernelContext_71);
    uint _S379 = a_il_0(b_26, kernelContext_71);
    atomic_store_explicit(kernelContext_71->atom_0+_S379, (as_type<uint>((max(_S378.y, 0.0f)))), memory_order_relaxed);
    uint i_3 = 1U;
    for(;;)
    {
        if(i_3 < 6U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit(kernelContext_71->atom_0+(_S379 + i_3), 0U, memory_order_relaxed);
        i_3 = i_3 + 1U;
    }
    return;
}

void il_breaks_1(uint i_4, KernelContext_0 thread* kernelContext_72)
{
    bool cut_1;
    if(i_4 >= (kernelContext_72->params_0->bond_count_0))
    {
        cut_1 = true;
    }
    else
    {
        uint _S380 = w_alive_0(kernelContext_72);
        cut_1 = (*(kernelContext_72->work_0+(_S380 + i_4))) == 0U;
    }
    if(cut_1)
    {
        return;
    }
    uint4 _S381 = uint4(*(kernelContext_72->bonds_0+i_4)) ;
    uint _S382 = _S381.x;
    uint _S383 = body_of_0(_S382, kernelContext_72);
    bool _S384 = il_struck_1(_S383, kernelContext_72);
    if(!_S384)
    {
        return;
    }
    uint _S385 = lp_body_0(_S383, kernelContext_72);
    float4 _S386 = float4(*(kernelContext_72->lp_0+_S385)) ;
    float4 _S387 = float4(*(kernelContext_72->lp_0+(_S385 + 1U))) ;
    uint outcome_6 = (as_type<uint>((_S386.w)));
    if((outcome_6 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_11;
    thread float3 d_13;
    thread float speed_9;
    il_path_1(_S383, &contact_11, &d_13, &speed_9, kernelContext_72);
    uint _S388 = il_entry_1(_S383, kernelContext_72);
    IlStriker_0 _S389 = il_striker_1(_S383, kernelContext_72);
    float _S390 = max(_S389.radius_0, 0.00100000004749745f);
    float h_4 = _S386.x;
    IlPlace_0 _S391 = il_place_0(_S382, _S388, contact_11, d_13, _S390, h_4, kernelContext_72);
    IlPlace_0 _S392 = il_place_0(_S381.y, _S388, contact_11, d_13, _S390, h_4, kernelContext_72);
    thread IlPlace_0 _S393 = _S391;
    bool _S394 = il_plug_0(outcome_6, _S390, h_4, &_S393);
    thread IlPlace_0 _S395 = _S392;
    bool _S396 = il_plug_0(outcome_6, _S390, h_4, &_S395);
    if(_S394 != _S396)
    {
        cut_1 = true;
    }
    else
    {
        float _S397 = _S387.y;
        thread IlPlace_0 _S398 = _S391;
        bool _S399 = il_scab_0(outcome_6, _S390, h_4, _S397, &_S398);
        thread IlPlace_0 _S400 = _S392;
        bool _S401 = il_scab_0(outcome_6, _S390, h_4, _S397, &_S400);
        cut_1 = _S399 != _S401;
    }
    if(cut_1)
    {
        cut_1 = true;
    }
    else
    {
        float _S402 = _S387.x;
        float _S403 = _S387.z;
        thread IlPlace_0 _S404 = _S391;
        bool _S405 = il_crater_0(outcome_6, _S390, _S402, _S403, &_S404);
        cut_1 = _S405;
    }
    if(cut_1)
    {
        cut_1 = true;
    }
    else
    {
        float _S406 = _S387.x;
        float _S407 = _S387.z;
        thread IlPlace_0 _S408 = _S392;
        bool _S409 = il_crater_0(outcome_6, _S390, _S406, _S407, &_S408);
        cut_1 = _S409;
    }
    if(cut_1)
    {
        uint _S410 = w_alive_0(kernelContext_72);
        *(kernelContext_72->work_0+(_S410 + i_4)) = 0U;
        uint _S411 = a_dirty_0(kernelContext_72);
        uint _S412 = atomic_fetch_or_explicit(kernelContext_72->atom_0+(_S411 + _S383), 1U, memory_order_relaxed);
        uint _S413 = a_counters_1(kernelContext_72);
        uint _S414 = atomic_fetch_add_explicit(kernelContext_72->atom_0+_S413, 1U, memory_order_relaxed);
        uint _S415 = atomic_fetch_add_explicit(kernelContext_72->atom_0+(_S413 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_4, kernelContext_72);
    }
    return;
}

void il_carry_1(uint k_17, KernelContext_0 thread* kernelContext_73)
{
    if(k_17 >= (kernelContext_73->params_0->chunk_count_0))
    {
        return;
    }
    uint _S416 = w_carry_0(kernelContext_73);
    uint _S417 = _S416 + k_17;
    uint device* _S418 = kernelContext_73->work_0+_S417;
    uint c_4 = *_S418;
    if((*_S418) == 0U)
    {
        return;
    }
    *(kernelContext_73->work_0+_S417) = 0U;
    uint b0_1 = c_4 - 1U;
    bool _S419 = il_struck_1(b0_1, kernelContext_73);
    if(!_S419)
    {
        return;
    }
    thread float3 contact_12;
    thread float3 d_14;
    thread float speed_10;
    il_path_1(b0_1, &contact_12, &d_14, &speed_10, kernelContext_73);
    float3 dr_1 = to_rubble_0(d_14);
    IlStriker_0 _S420 = il_striker_1(b0_1, kernelContext_73);
    uint _S421 = a_il_0(b0_1, kernelContext_73);
    float _S422 = read64_0(_S421 + 2U, kernelContext_73->params_0->scale_m_0, kernelContext_73);
    float3 v_wall_1 = (float4(*(kernelContext_73->bodies_0+(7U * b0_1 + 3U))) ).xyz;
    uint _S423 = 7U * _S420.body_0;
    float3 v_shot_1 = (float4(*(kernelContext_73->bodies_0+(_S423 + 3U))) ).xyz;
    float closing_1 = dot(v_shot_1 - v_wall_1, dr_1);
    float v_r_1 = _S420.mass_0 * closing_1 / (_S420.mass_0 + _S422);
    float3 _S424 = v_shot_1 + dr_1 * float3((v_r_1 - closing_1)) ;
    float3 _S425 = v_wall_1 + dr_1 * float3(v_r_1) ;
    float _S426 = il_t_in_1(b0_1, kernelContext_73);
    float3 _S427 = (float4(*(kernelContext_73->bodies_0+_S423)) ).xyz + dr_1 * float3(((speed_10 - v_r_1) * clamp(_S426, 0.0f, kernelContext_73->params_0->dt_0))) ;
    uint _S428 = body_of_0(k_17, kernelContext_73);
    uint region_3 = 0U;
    for(;;)
    {
        if(region_3 < 2U)
        {
        }
        else
        {
            break;
        }
        uint s_at_2 = 7U * (_S420.body_0 + region_3 * kernelContext_73->params_0->max_bodies_0);
        (*(kernelContext_73->bodies_0+s_at_2)).xyz = _S427;
        (*(kernelContext_73->bodies_0+(s_at_2 + 3U))).xyz = _S424;
        (*(kernelContext_73->bodies_0+(7U * (_S428 + region_3 * kernelContext_73->params_0->max_bodies_0) + 3U))).xyz = _S425;
        region_3 = region_3 + 1U;
    }
    return;
}

void il_mark_1(uint k_18, KernelContext_0 thread* kernelContext_74)
{
    if(k_18 >= (kernelContext_74->params_0->chunk_count_0))
    {
        return;
    }
    uint _S429 = body_of_0(k_18, kernelContext_74);
    bool _S430 = il_struck_1(_S429, kernelContext_74);
    if(!_S430)
    {
        return;
    }
    uint _S431 = lp_body_0(_S429, kernelContext_74);
    float4 _S432 = float4(*(kernelContext_74->lp_0+_S431)) ;
    float4 _S433 = float4(*(kernelContext_74->lp_0+(_S431 + 1U))) ;
    uint outcome_7 = (as_type<uint>((_S432.w)));
    if((outcome_7 & 14U) == 0U)
    {
        return;
    }
    thread float3 contact_13;
    thread float3 d_15;
    thread float speed_11;
    il_path_1(_S429, &contact_13, &d_15, &speed_11, kernelContext_74);
    uint _S434 = il_entry_1(_S429, kernelContext_74);
    IlStriker_0 _S435 = il_striker_1(_S429, kernelContext_74);
    float _S436 = max(_S435.radius_0, 0.00100000004749745f);
    float _S437 = _S432.x;
    IlPlace_0 _S438 = il_place_0(k_18, _S434, contact_13, d_15, _S436, _S437, kernelContext_74);
    thread IlPlace_0 _S439 = _S438;
    bool _S440 = il_plug_0(outcome_7, _S436, _S437, &_S439);
    if((_S435.launch_0) != 0U)
    {
        float2 _S441 = il_interval_0(k_18, contact_13 - d_15 * float3(_S435.bound_0) , d_15, _S435.bound_0, kernelContext_74);
        float _S442 = _S441.x;
        float _S443 = _S441.y;
        bool path_1;
        if(_S442 <= _S443)
        {
            path_1 = _S442 <= (_S437 + 2.0f * _S435.bound_0);
        }
        else
        {
            path_1 = false;
        }
        if(path_1)
        {
            path_1 = _S443 >= 0.0f;
        }
        else
        {
            path_1 = false;
        }
        if(_S440)
        {
            path_1 = true;
        }
        if(path_1)
        {
            path_1 = true;
        }
        else
        {
            float _S444 = _S433.y;
            thread IlPlace_0 _S445 = _S438;
            bool _S446 = il_scab_0(outcome_7, _S436, _S437, _S444, &_S445);
            path_1 = _S446;
        }
        if(path_1)
        {
            path_1 = true;
        }
        else
        {
            float _S447 = _S433.x;
            float _S448 = _S433.z;
            thread IlPlace_0 _S449 = _S438;
            bool _S450 = il_crater_0(outcome_7, _S436, _S447, _S448, &_S449);
            path_1 = _S450;
        }
        if(path_1)
        {
            uint _S451 = w_marks_0(kernelContext_74);
            *(kernelContext_74->work_0+(_S451 + k_18)) = _S435.launch_0;
        }
    }
    if(_S440)
    {
        uint _S452 = w_carry_0(kernelContext_74);
        *(kernelContext_74->work_0+(_S452 + k_18)) = _S429 + 1U;
        uint _S453 = a_il_0(_S429, kernelContext_74);
        add64_0(_S453 + 2U, (float4(*(kernelContext_74->chunks_0+4U * k_18)) ).w, kernelContext_74->params_0->scale_m_0, kernelContext_74);
    }
    return;
}

bool dirty_0(uint body_1, KernelContext_0 thread* kernelContext_75)
{
    uint _S454 = a_dirty_0(kernelContext_75);
    uint _S455 = atomic_load_explicit(kernelContext_75->atom_0+(_S454 + body_1), memory_order_relaxed);
    return _S455 != 0U;
}

uint w_cs_list_0(KernelContext_0 thread* kernelContext_76)
{
    uint _S456 = w_carry_0(kernelContext_76);
    return _S456 + kernelContext_76->params_0->chunk_count_0;
}

uint w_cs_bodies_0(KernelContext_0 thread* kernelContext_77)
{
    uint _S457 = w_cs_list_0(kernelContext_77);
    return _S457 + kernelContext_77->params_0->chunk_count_0;
}

void gi_record_0(uint b_27, uint entry_2, float3 contact_14, float3 d_16, float v_9, float j_2, float tau_1, float local_0, KernelContext_0 thread* kernelContext_78)
{
    bool _S458 = dirty_0(b_27, kernelContext_78);
    if(_S458)
    {
        return;
    }
    uint _S459 = lp_body_0(b_27, kernelContext_78);
    *(kernelContext_78->lp_0+(_S459 + 2U)) = packed_float4(float4(contact_14, 3.14159274101257324f * j_2 / (2.0f * max(tau_1, 9.99999971718068537e-10f)))) ;
    *(kernelContext_78->lp_0+(_S459 + 3U)) = packed_float4(float4(d_16, v_9)) ;
    *(kernelContext_78->lp_0+(_S459 + 4U)) = packed_float4(float4(local_0, 0.0f, 0.0f, 0.0f)) ;
    *(kernelContext_78->lp_0+(_S459 + 6U)) = packed_float4(float4(0.0f, 0.0f, tau_1, 0.0f)) ;
    uint _S460 = a_cs_0(b_27, kernelContext_78);
    atomic_store_explicit(kernelContext_78->atom_0+(_S460 + 1U), entry_2 + 1U, memory_order_relaxed);
    uint _S461 = atomic_exchange_explicit(kernelContext_78->atom_0+(_S460 + 8U), 1U, memory_order_relaxed);
    if(_S461 == 0U)
    {
        uint _S462 = w_cs_bodies_0(kernelContext_78);
        uint _S463 = a_counters_1(kernelContext_78);
        uint _S464 = atomic_fetch_add_explicit(kernelContext_78->atom_0+(_S463 + 18U), 1U, memory_order_relaxed);
        *(kernelContext_78->work_0+(_S462 + _S464)) = b_27;
    }
    return;
}

void il_strike_1(uint b_28, KernelContext_0 thread* kernelContext_79)
{
    bool damage_1;
    if(b_28 >= (kernelContext_79->params_0->body_count_0))
    {
        damage_1 = true;
    }
    else
    {
        bool _S465 = il_struck_1(b_28, kernelContext_79);
        damage_1 = !_S465;
    }
    if(damage_1)
    {
        return;
    }
    float _S466 = il_t_in_1(b_28, kernelContext_79);
    uint _S467 = il_entry_1(b_28, kernelContext_79);
    thread float3 contact_15;
    thread float3 d_17;
    thread float speed_12;
    il_path_1(b_28, &contact_15, &d_17, &speed_12, kernelContext_79);
    IlStriker_0 _S468 = il_striker_1(b_28, kernelContext_79);
    float _S469 = max(_S468.radius_0, 0.00100000004749745f);
    if((_S468.launch_0) != 0U)
    {
        uint _S470 = w_marks_0(kernelContext_79);
        damage_1 = (*(kernelContext_79->work_0+(_S470 + _S467))) == (_S468.launch_0);
    }
    else
    {
        damage_1 = false;
    }
    if(damage_1)
    {
        uint _S471 = lp_body_0(b_28, kernelContext_79);
        packed_float4 _S472 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_79->lp_0+_S471) = _S472;
        *(kernelContext_79->lp_0+(_S471 + 1U)) = _S472;
        return;
    }
    uint _S473 = a_il_0(b_28, kernelContext_79);
    uint _S474 = atomic_load_explicit(kernelContext_79->atom_0+_S473, memory_order_relaxed);
    float _S475 = max((as_type<float>((_S474))) - _S469, 9.99999997475242708e-07f);
    if(!(_S466 > 0.0f))
    {
        uint _S476 = lp_body_0(b_28, kernelContext_79);
        *(kernelContext_79->lp_0+_S476) = packed_float4(float4(_S475, 0.0f, 0.0f, 0.0f)) ;
        *(kernelContext_79->lp_0+(_S476 + 1U)) = packed_float4(float4(0.0f) ) ;
        return;
    }
    uint o_3 = kernelContext_79->params_0->ext_chunks_0 + 4U * _S467;
    float4 _S477 = float4(*(kernelContext_79->ext_0+(o_3 + 1U))) ;
    thread JointMaterial_0 dm_1;
    float4 _S478 = float4(0.0f) ;
    (&dm_1)->strength_0 = _S478;
    (&dm_1)->energy_0 = _S478;
    (&dm_1)->dif_0 = float4(*(kernelContext_79->ext_0+(o_3 + 2U))) ;
    float4 _S479 = float4(*(kernelContext_79->ext_0+(o_3 + 3U))) ;
    float _S480 = _S479.x;
    (&dm_1)->misc_0 = float4(_S480, 0.0f, 0.0f, 0.0f);
    (&dm_1)->kind_flags_0 = uint4(0U) ;
    float nu_1 = _S479.y;
    float e_target_1 = _S479.z / (1.0f - nu_1 * nu_1);
    float e_star_1 = 1.0f / (1.0f / _S468.modulus_0 + 1.0f / e_target_1);
    float _S481 = max(speed_12, 0.00100000004749745f);
    float _S482 = sqrt(_S469);
    float h0_1 = pow(15.0f * _S468.m_eff_0 * _S481 * _S481 / (16.0f * e_star_1 * _S482), 0.40000000596046448f);
    float t_c_1 = 2.94000005722045898f * h0_1 / _S481;
    float force_1 = 1.33333337306976318f * e_star_1 * _S482 * pow(h0_1, 1.5f);
    float a_4 = sqrt(_S469 * h0_1);
    float p0_1 = 3.0f * force_1 / (6.28318548202514648f * a_4 * a_4);
    float ring_1 = (1.0f - 2.0f * nu_1) * p0_1 / 3.0f;
    float k_19;
    if(_S480 > 0.0f)
    {
        float _S483 = _S481 / _S475;
        thread JointMaterial_0 _S484 = dm_1;
        float _S485 = dif_factor_0(&_S484, _S483);
        k_19 = _S485;
    }
    else
    {
        k_19 = 1.0f;
    }
    float ft_1 = k_19 * _S477.y;
    float fc_1 = k_19 * _S477.z;
    float tau_2 = k_19 * _S477.w;
    if(p0_1 > fc_1)
    {
        damage_1 = true;
    }
    else
    {
        damage_1 = ring_1 > ft_1;
    }
    float _S486 = fc_1 * (3.14159274101257324f * _S469 * _S469);
    float _S487 = min(_S486 * _S475, 1.57079637050628662f * (2.0f * _S469 + _S475) * _S475 * _S475 * tau_2);
    float _S488 = 2.0f * _S487;
    float v_bl_1 = sqrt(_S488 / _S468.m_eff_0);
    bool perforate_1;
    if(damage_1)
    {
        perforate_1 = _S481 >= v_bl_1;
    }
    else
    {
        perforate_1 = false;
    }
    float r2_1 = _S469 + _S475;
    float _S489 = _S477.x;
    float plug_1 = _S489 * 3.14159274101257324f * _S475 / 3.0f * (_S469 * _S469 + _S469 * r2_1 + r2_1 * r2_1);
    float v_res_1;
    if(perforate_1)
    {
        v_res_1 = _S468.mass_0 / (_S468.mass_0 + plug_1) * sqrt(max(_S481 * _S481 - v_bl_1 * v_bl_1, 0.0f));
    }
    else
    {
        v_res_1 = 0.0f;
    }
    bool spall_1;
    if(damage_1)
    {
        spall_1 = !perforate_1;
    }
    else
    {
        spall_1 = false;
    }
    float depth_2;
    if(spall_1)
    {
        depth_2 = min(0.5f * _S468.m_eff_0 * _S481 * _S481 / _S486, _S475);
    }
    else
    {
        depth_2 = 0.0f;
    }
    bool crater_1 = depth_2 > a_4;
    float c_5 = sqrt(e_target_1 / _S489);
    float z_t_1 = _S489 * c_5;
    float rho_p_1 = _S468.mass_0 / (4.18879032135009766f * _S469 * _S469 * _S469);
    float z_p_1 = rho_p_1 * sqrt(_S468.modulus_0 / rho_p_1);
    float mean_pressure_1 = force_1 / (3.14159274101257324f * a_4 * a_4);
    float _S490 = min(min(z_t_1 * _S481 * z_p_1 / (z_p_1 + z_t_1), mean_pressure_1), fc_1);
    float source_radius_1;
    if(mean_pressure_1 > fc_1)
    {
        source_radius_1 = max(a_4, _S469);
    }
    else
    {
        source_radius_1 = a_4;
    }
    float pulse_1 = c_5 * t_c_1;
    float back_1 = _S490 * min(source_radius_1 / _S475, 1.0f) * min(2.0f * _S475 / pulse_1, 1.0f);
    if(damage_1)
    {
        spall_1 = !perforate_1;
    }
    else
    {
        spall_1 = false;
    }
    if(spall_1)
    {
        spall_1 = back_1 > ft_1;
    }
    else
    {
        spall_1 = false;
    }
    float scab_2;
    if(spall_1)
    {
        scab_2 = 0.5f * min(pulse_1, _S475);
    }
    else
    {
        scab_2 = 0.0f;
    }
    uint region_4;
    if(damage_1)
    {
        region_4 = 1U;
    }
    else
    {
        region_4 = 0U;
    }
    uint _S491;
    if(crater_1)
    {
        _S491 = 2U;
    }
    else
    {
        _S491 = 0U;
    }
    uint _S492 = region_4 | _S491;
    if(spall_1)
    {
        region_4 = 4U;
    }
    else
    {
        region_4 = 0U;
    }
    uint _S493 = _S492 | region_4;
    if(perforate_1)
    {
        region_4 = 8U;
    }
    else
    {
        region_4 = 0U;
    }
    uint outcome_8 = _S493 | region_4;
    uint _S494 = lp_body_0(b_28, kernelContext_79);
    *(kernelContext_79->lp_0+_S494) = packed_float4(float4(_S475, v_bl_1, v_res_1, (as_type<float>((outcome_8))))) ;
    packed_float4 device* _S495 = kernelContext_79->lp_0+(_S494 + 1U);
    if(crater_1)
    {
        k_19 = depth_2;
    }
    else
    {
        k_19 = 0.0f;
    }
    *_S495 = packed_float4(float4(k_19, scab_2, a_4, _S487)) ;
    if(perforate_1)
    {
        uint _S496 = a_counters_1(kernelContext_79);
        uint _S497 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S496 + 14U), 1U, memory_order_relaxed);
    }
    else
    {
        if(spall_1)
        {
            uint _S498 = a_counters_1(kernelContext_79);
            uint _S499 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S498 + 13U), 1U, memory_order_relaxed);
        }
        else
        {
            if(crater_1)
            {
                uint _S500 = a_counters_1(kernelContext_79);
                uint _S501 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S500 + 12U), 1U, memory_order_relaxed);
            }
            else
            {
                uint _S502 = a_counters_1(kernelContext_79);
                uint _S503 = atomic_fetch_add_explicit(kernelContext_79->atom_0+(_S502 + 11U), 1U, memory_order_relaxed);
            }
        }
    }
    if(perforate_1)
    {
        if((kernelContext_79->params_0->fracture_work_0) != 0U)
        {
            il_impulse_0(b_28, _S468.body_0, _S468.mass_0, contact_15, d_17, _S468.m_eff_0 * (_S481 - sqrt(max(_S481 * _S481 - _S488 / _S468.m_eff_0, 0.0f))), kernelContext_79);
        }
    }
    else
    {
        if(damage_1)
        {
            il_impulse_0(b_28, _S468.body_0, _S468.mass_0, contact_15, d_17, _S468.m_eff_0 * _S481, kernelContext_79);
            float3 _S504 = to_rubble_0(d_17) * float3((_S481 * clamp(_S466, 0.0f, kernelContext_79->params_0->dt_0))) ;
            region_4 = 0U;
            for(;;)
            {
                if(region_4 < 2U)
                {
                }
                else
                {
                    break;
                }
                uint _S505 = 7U * (_S468.body_0 + region_4 * kernelContext_79->params_0->max_bodies_0);
                (*(kernelContext_79->bodies_0+_S505)).xyz = (float4(*(kernelContext_79->bodies_0+_S505)) ).xyz + _S504;
                region_4 = region_4 + 1U;
            }
        }
    }
    if((kernelContext_79->params_0->gi_mode_0) != 0U)
    {
        if(damage_1)
        {
            damage_1 = true;
        }
        else
        {
            damage_1 = (kernelContext_79->params_0->cs_sweeps_0) == 0U;
        }
    }
    else
    {
        damage_1 = false;
    }
    if(damage_1)
    {
        float3 _S506 = contact_15;
        float3 _S507 = d_17;
        if(perforate_1)
        {
            k_19 = sqrt(max(_S481 * _S481 - v_bl_1 * v_bl_1, 0.0f));
        }
        else
        {
            k_19 = 0.0f;
        }
        float _S508 = _S468.m_eff_0 * (_S481 - k_19);
        if(perforate_1)
        {
            k_19 = _S475;
        }
        else
        {
            k_19 = depth_2;
        }
        gi_record_0(b_28, _S467, _S506, _S507, _S481, _S508, max(t_c_1, 2.0f * k_19 / max(_S481 + v_res_1, 9.99999971718068537e-10f)), _S475, kernelContext_79);
    }
    return;
}

void il_run_1(uint b_29, uint i_5, KernelContext_0 thread* kernelContext_80)
{
    bool _S509 = il_struck_1(b_29, kernelContext_80);
    uint r_19;
    if(_S509)
    {
        r_19 = 1U;
    }
    else
    {
        r_19 = 0U;
    }
    if((group_uniform_0(r_19, i_5)) == 0U)
    {
        return;
    }
    IlStriker_0 _S510 = il_striker_1(b_29, kernelContext_80);
    float _S511 = 0.00100000004749745f + 0.01999999955296516f * _S510.radius_0;
    uint _S512 = a_il_0(b_29, kernelContext_80);
    uint _S513 = atomic_load_explicit(kernelContext_80->atom_0+(_S512 + 4U), memory_order_relaxed);
    uint count_1 = atomic_load_explicit(kernelContext_80->atom_0+(_S512 + 1U), memory_order_relaxed);
    uint _S514 = atomic_load_explicit(kernelContext_80->atom_0+_S512, memory_order_relaxed);
    uint rounds_1 = group_uniform_0(count_1, i_5);
    float end_1 = group_uniform_float_0((as_type<float>((_S514))), i_5);
    r_19 = 0U;
    for(;;)
    {
        if(r_19 <= rounds_1)
        {
        }
        else
        {
            break;
        }
        float best_1 = end_1;
        uint j_3 = i_5;
        for(;;)
        {
            if(j_3 < count_1)
            {
            }
            else
            {
                break;
            }
            uint _S515 = w_il_tube_0(kernelContext_80);
            uint at_6 = _S515 + 2U * (_S513 + j_3);
            if((as_type<float>((*(kernelContext_80->work_0+at_6)))) <= (end_1 + _S511))
            {
                best_1 = max(best_1, (as_type<float>((*(kernelContext_80->work_0+(at_6 + 1U))))));
            }
            j_3 = j_3 + 64U;
        }
        (*kernelContext_80->g_il_best_0)[i_5] = best_1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint step_2 = 32U;
        for(;;)
        {
            if(step_2 > 0U)
            {
            }
            else
            {
                break;
            }
            if(i_5 < step_2)
            {
                (*kernelContext_80->g_il_best_0)[i_5] = max((*kernelContext_80->g_il_best_0)[i_5], (*kernelContext_80->g_il_best_0)[i_5 + step_2]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            step_2 = step_2 >> 1U;
        }
        float next_1 = group_uniform_float_0((*kernelContext_80->g_il_best_0)[int(0)], i_5);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!(next_1 > end_1))
        {
            break;
        }
        uint _S516 = r_19 + 1U;
        end_1 = next_1;
        r_19 = _S516;
    }
    if(i_5 == 0U)
    {
        atomic_store_explicit(kernelContext_80->atom_0+_S512, (as_type<uint>((end_1))), memory_order_relaxed);
        if(r_19 > rounds_1)
        {
            uint _S517 = a_counters_1(kernelContext_80);
            uint _S518 = atomic_fetch_or_explicit(kernelContext_80->atom_0+(_S517 + 3U), 256U, memory_order_relaxed);
        }
    }
    return;
}

void il_tube_collect_1(uint k_20, KernelContext_0 thread* kernelContext_81)
{
    thread uint b_30;
    thread float2 t_5;
    bool _S519 = il_tube_1(k_20, &b_30, &t_5, kernelContext_81);
    if(!_S519)
    {
        return;
    }
    uint _S520 = w_il_tube_0(kernelContext_81);
    uint _S521 = a_il_0(b_30, kernelContext_81);
    uint _S522 = atomic_load_explicit(kernelContext_81->atom_0+(_S521 + 4U), memory_order_relaxed);
    uint _S523 = a_il_0(b_30, kernelContext_81);
    uint _S524 = atomic_fetch_add_explicit(kernelContext_81->atom_0+(_S523 + 5U), 1U, memory_order_relaxed);
    uint at_7 = _S520 + 2U * (_S522 + _S524);
    *(kernelContext_81->work_0+at_7) = (as_type<uint>((t_5.x)));
    *(kernelContext_81->work_0+(at_7 + 1U)) = (as_type<uint>((t_5.y)));
    return;
}

void il_tube_base_1(uint b_31, KernelContext_0 thread* kernelContext_82)
{
    bool _S525;
    if(b_31 < (kernelContext_82->params_0->body_count_0))
    {
        bool _S526 = il_struck_1(b_31, kernelContext_82);
        _S525 = _S526;
    }
    else
    {
        _S525 = false;
    }
    if(_S525)
    {
        uint _S527 = a_il_0(b_31, kernelContext_82);
        atomic<uint> device* _S528 = kernelContext_82->atom_0+(_S527 + 4U);
        uint _S529 = a_il_cursor_1(kernelContext_82);
        atomic<uint> device* _S530 = kernelContext_82->atom_0+_S529;
        uint _S531 = atomic_load_explicit(kernelContext_82->atom_0+(_S527 + 1U), memory_order_relaxed);
        uint _S532 = atomic_fetch_add_explicit(_S530, _S531, memory_order_relaxed);
        atomic_store_explicit(_S528, _S532, memory_order_relaxed);
    }
    return;
}

void il_tube_count_1(uint k_21, KernelContext_0 thread* kernelContext_83)
{
    thread uint b_32;
    thread float2 t_6;
    bool _S533 = il_tube_1(k_21, &b_32, &t_6, kernelContext_83);
    if(_S533)
    {
        uint _S534 = a_il_0(b_32, kernelContext_83);
        uint _S535 = atomic_fetch_add_explicit(kernelContext_83->atom_0+(_S534 + 1U), 1U, memory_order_relaxed);
    }
    return;
}

uint a_first_1(uint shot_3, KernelContext_0 thread* kernelContext_84)
{
    uint _S536 = a_strike_0(kernelContext_84);
    return _S536 + 29U * kernelContext_84->params_0->body_count_0 + shot_3;
}

void il_begin_1(uint b_33, KernelContext_0 thread* kernelContext_85)
{
    bool _S537;
    if(b_33 >= (kernelContext_85->params_0->body_count_0))
    {
        _S537 = true;
    }
    else
    {
        bool _S538 = il_struck_1(b_33, kernelContext_85);
        _S537 = !_S538;
    }
    if(_S537)
    {
        return;
    }
    thread uint shot_4;
    bool _S539 = struck_0(b_33, &shot_4, kernelContext_85);
    uint _S540 = a_strike_0(kernelContext_85);
    uint _S541 = atomic_load_explicit(kernelContext_85->atom_0+(_S540 + 9U * b_33 + 6U), memory_order_relaxed);
    uint _S542 = a_first_1(shot_4, kernelContext_85);
    uint _S543 = atomic_load_explicit(kernelContext_85->atom_0+_S542, memory_order_relaxed);
    if(_S541 != _S543)
    {
        uint _S544 = strike_at_0(b_33, kernelContext_85);
        (*(kernelContext_85->frames_0+_S544))[int(3)] = 0.0f;
        return;
    }
    thread float3 contact_16;
    thread float3 d_18;
    thread float speed_13;
    il_path_1(b_33, &contact_16, &d_18, &speed_13, kernelContext_85);
    uint _S545 = il_entry_1(b_33, kernelContext_85);
    IlStriker_0 _S546 = il_striker_1(b_33, kernelContext_85);
    float2 _S547 = il_interval_0(_S545, contact_16, d_18, _S546.radius_0, kernelContext_85);
    uint _S548 = a_il_0(b_33, kernelContext_85);
    atomic_store_explicit(kernelContext_85->atom_0+_S548, (as_type<uint>((max(_S547.y, 0.0f)))), memory_order_relaxed);
    uint i_6 = 1U;
    for(;;)
    {
        if(i_6 < 6U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit(kernelContext_85->atom_0+(_S548 + i_6), 0U, memory_order_relaxed);
        i_6 = i_6 + 1U;
    }
    return;
}

[[kernel]] void fr_events_reset(uint3 id_0 [[thread_position_in_grid]], FractureParams_0 constant* params_1 [[buffer(0)]], atomic<uint> device* atom_1 [[buffer(5)]], uint device* work_1 [[buffer(4)]], uint device* sort_1 [[buffer(11)]], packed_float4 device* loads_1 [[buffer(12)]], packed_float4 device* frames_1 [[buffer(6)]], packed_float4 device* bodies_1 [[buffer(7)]], packed_float4 device* chunks_1 [[buffer(1)]], Record_natural_0 device* manifolds_1 [[buffer(10)]], packed_uint4 device* bonds_1 [[buffer(2)]], uint device* args_1 [[buffer(13)]], uint device* info_1 [[buffer(15)]], ScanParams_0 constant* scan_1 [[buffer(14)]], packed_float4 device* parts_1 [[buffer(3)]], packed_float4 device* colliders_1 [[buffer(8)]], packed_uint4 device* collider_info_1 [[buffer(9)]], packed_float4 device* view_chunks_1 [[buffer(17)]], ViewParams_0 constant* view_1 [[buffer(16)]], packed_float4 device* objects_1 [[buffer(18)]], uint device* shot_bodies_1 [[buffer(20)]], float device* lines_1 [[buffer(19)]], packed_float4 device* geometry_1 [[buffer(21)]], packed_float4 device* shots_1 [[buffer(22)]], packed_float4 device* lp_1 [[buffer(24)]], packed_float4 device* ext_2 [[buffer(23)]], packed_float4 device* engine_contacts_1 [[buffer(25)]], CrushParams_0 constant* crush_1 [[buffer(28)]], packed_float4 device* crush_rw_1 [[buffer(27)]], packed_float4 device* crush_tab_1 [[buffer(26)]], packed_float4 device* sw_1 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_86;
    (&kernelContext_86)->params_0 = params_1;
    (&kernelContext_86)->atom_0 = atom_1;
    (&kernelContext_86)->work_0 = work_1;
    (&kernelContext_86)->sort_0 = sort_1;
    (&kernelContext_86)->loads_0 = loads_1;
    (&kernelContext_86)->frames_0 = frames_1;
    (&kernelContext_86)->bodies_0 = bodies_1;
    (&kernelContext_86)->chunks_0 = chunks_1;
    (&kernelContext_86)->manifolds_0 = manifolds_1;
    (&kernelContext_86)->bonds_0 = bonds_1;
    (&kernelContext_86)->args_0 = args_1;
    (&kernelContext_86)->info_0 = info_1;
    (&kernelContext_86)->scan_0 = scan_1;
    (&kernelContext_86)->parts_0 = parts_1;
    (&kernelContext_86)->colliders_0 = colliders_1;
    (&kernelContext_86)->collider_info_0 = collider_info_1;
    (&kernelContext_86)->view_chunks_0 = view_chunks_1;
    (&kernelContext_86)->view_0 = view_1;
    (&kernelContext_86)->objects_0 = objects_1;
    (&kernelContext_86)->shot_bodies_0 = shot_bodies_1;
    (&kernelContext_86)->lines_0 = lines_1;
    (&kernelContext_86)->geometry_0 = geometry_1;
    (&kernelContext_86)->shots_0 = shots_1;
    (&kernelContext_86)->lp_0 = lp_1;
    (&kernelContext_86)->ext_0 = ext_2;
    (&kernelContext_86)->engine_contacts_0 = engine_contacts_1;
    (&kernelContext_86)->crush_0 = crush_1;
    (&kernelContext_86)->crush_rw_0 = crush_rw_1;
    (&kernelContext_86)->crush_tab_0 = crush_tab_1;
    (&kernelContext_86)->sw_0 = sw_1;
    threadgroup array<uint, int(1024)> g_scan_1;
    (&kernelContext_86)->g_scan_0 = &g_scan_1;
    threadgroup array<float, int(64)> g_il_best_1;
    (&kernelContext_86)->g_il_best_0 = &g_il_best_1;
    threadgroup array<float, int(256)> g_gi_x_1;
    (&kernelContext_86)->g_gi_x_0 = &g_gi_x_1;
    threadgroup array<float, int(256)> g_gi_m_1;
    (&kernelContext_86)->g_gi_m_0 = &g_gi_m_1;
    threadgroup array<uint, int(1280)> g_gi_lo_1;
    (&kernelContext_86)->g_gi_lo_0 = &g_gi_lo_1;
    threadgroup array<uint, int(1280)> g_gi_hi_1;
    (&kernelContext_86)->g_gi_hi_0 = &g_gi_hi_1;
    uint _S549 = a_counters_1(&kernelContext_86);
    atomic_store_explicit((&kernelContext_86)->atom_0+(_S549 + 20U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_86)->atom_0+(_S549 + 21U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_86)->atom_0+(_S549 + 22U), 0U, memory_order_relaxed);
    return;
}

bool live_0(uint c_6, KernelContext_0 thread* kernelContext_87)
{
    bool _S550;
    if(c_6 < (kernelContext_87->params_0->chunk_used_0))
    {
        uint _S551 = body_of_0(c_6, kernelContext_87);
        _S550 = _S551 != 4294967295U;
    }
    else
    {
        _S550 = false;
    }
    return _S550;
}

uint w_cs_rows_1(KernelContext_0 thread* kernelContext_88)
{
    uint _S552 = w_host_breaks_0(kernelContext_88);
    return _S552 + 1U + kernelContext_88->params_0->bond_count_0;
}

uint w_frame_0(KernelContext_0 thread* kernelContext_89)
{
    uint _S553 = w_cs_rows_1(kernelContext_89);
    return _S553 + 1U;
}

uint frame_parity_0(KernelContext_0 thread* kernelContext_90)
{
    uint _S554 = w_frame_0(kernelContext_90);
    return *(kernelContext_90->work_0+_S554);
}

uint l_vec_0(KernelContext_0 thread* kernelContext_91)
{
    return kernelContext_91->params_0->chunk_count_0 + 6U * kernelContext_91->params_0->pool_cap_0;
}

Quat_0 normalized_1(const Quat_0 thread* q_11)
{
    float n_3 = sqrt(q_11->w_0 * q_11->w_0 + q_11->x_0 * q_11->x_0 + q_11->y_0 * q_11->y_0 + q_11->z_0 * q_11->z_0);
    thread Quat_0 r_20;
    (&r_20)->w_0 = q_11->w_0 / n_3;
    (&r_20)->x_0 = q_11->x_0 / n_3;
    (&r_20)->y_0 = q_11->y_0 / n_3;
    (&r_20)->z_0 = q_11->z_0 / n_3;
    return r_20;
}

float3 rotate_1(const Quat_0 thread* q_12, float3 v_10)
{
    float3 qv_1 = float3(q_12->x_0, q_12->y_0, q_12->z_0);
    float3 t_7 = cross(qv_1, v_10) * float3(2.0f) ;
    return v_10 + t_7 * float3(q_12->w_0)  + cross(qv_1, t_7);
}

uint l_pool_0(uint half_1, KernelContext_0 thread* kernelContext_92)
{
    return kernelContext_92->params_0->chunk_count_0 + 3U * kernelContext_92->params_0->pool_cap_0 * half_1;
}

float pulse_mean_0(float start_0, float plateau_0, float plateau_time_0, float peak_0, float duration_0, float dt_1)
{
    float _S555 = start_0 + plateau_time_0;
    float sum_0 = plateau_0 * max(min(_S555, dt_1) - max(start_0, 0.0f), 0.0f);
    float _S556 = max(0.0f, _S555);
    float _S557 = min(dt_1, _S555 + duration_0);
    bool _S558;
    if(_S557 > _S556)
    {
        _S558 = duration_0 > 0.0f;
    }
    else
    {
        _S558 = false;
    }
    float sum_1;
    if(_S558)
    {
        float w_2 = 3.14159274101257324f / duration_0;
        sum_1 = sum_0 + peak_0 / w_2 * (cos(w_2 * (_S556 - _S555)) - cos(w_2 * (_S557 - _S555)));
    }
    else
    {
        sum_1 = sum_0;
    }
    return sum_1 / dt_1;
}

float hertz_duration_0(float m_0, float r_21, float e_2, float v_11)
{
    return 2.86999988555908203f * pow(m_0 * m_0 / (r_21 * e_2 * e_2 * max(abs(v_11), 0.00100000004749745f)), 0.20000000298023224f);
}

[[kernel]] void fr_loads(uint3 id_1 [[thread_position_in_grid]], FractureParams_0 constant* params_2 [[buffer(0)]], atomic<uint> device* atom_2 [[buffer(5)]], uint device* work_2 [[buffer(4)]], uint device* sort_2 [[buffer(11)]], packed_float4 device* loads_2 [[buffer(12)]], packed_float4 device* frames_2 [[buffer(6)]], packed_float4 device* bodies_2 [[buffer(7)]], packed_float4 device* chunks_2 [[buffer(1)]], Record_natural_0 device* manifolds_2 [[buffer(10)]], packed_uint4 device* bonds_2 [[buffer(2)]], uint device* args_2 [[buffer(13)]], uint device* info_2 [[buffer(15)]], ScanParams_0 constant* scan_2 [[buffer(14)]], packed_float4 device* parts_2 [[buffer(3)]], packed_float4 device* colliders_2 [[buffer(8)]], packed_uint4 device* collider_info_2 [[buffer(9)]], packed_float4 device* view_chunks_2 [[buffer(17)]], ViewParams_0 constant* view_2 [[buffer(16)]], packed_float4 device* objects_2 [[buffer(18)]], uint device* shot_bodies_2 [[buffer(20)]], float device* lines_2 [[buffer(19)]], packed_float4 device* geometry_2 [[buffer(21)]], packed_float4 device* shots_2 [[buffer(22)]], packed_float4 device* lp_2 [[buffer(24)]], packed_float4 device* ext_3 [[buffer(23)]], packed_float4 device* engine_contacts_2 [[buffer(25)]], CrushParams_0 constant* crush_2 [[buffer(28)]], packed_float4 device* crush_rw_2 [[buffer(27)]], packed_float4 device* crush_tab_2 [[buffer(26)]], packed_float4 device* sw_2 [[buffer(29)]])
{
    float3 f_total_0;
    float3 t_total_0;
    bool overflow_0;
    bool overflow_1;
    float m_1;
    uint p_10;
    uint kept_0;
    uint q3_0;
    float3 f_total_1;
    float3 t_total_1;
    thread KernelContext_0 kernelContext_93;
    (&kernelContext_93)->params_0 = params_2;
    (&kernelContext_93)->atom_0 = atom_2;
    (&kernelContext_93)->work_0 = work_2;
    (&kernelContext_93)->sort_0 = sort_2;
    (&kernelContext_93)->loads_0 = loads_2;
    (&kernelContext_93)->frames_0 = frames_2;
    (&kernelContext_93)->bodies_0 = bodies_2;
    (&kernelContext_93)->chunks_0 = chunks_2;
    (&kernelContext_93)->manifolds_0 = manifolds_2;
    (&kernelContext_93)->bonds_0 = bonds_2;
    (&kernelContext_93)->args_0 = args_2;
    (&kernelContext_93)->info_0 = info_2;
    (&kernelContext_93)->scan_0 = scan_2;
    (&kernelContext_93)->parts_0 = parts_2;
    (&kernelContext_93)->colliders_0 = colliders_2;
    (&kernelContext_93)->collider_info_0 = collider_info_2;
    (&kernelContext_93)->view_chunks_0 = view_chunks_2;
    (&kernelContext_93)->view_0 = view_2;
    (&kernelContext_93)->objects_0 = objects_2;
    (&kernelContext_93)->shot_bodies_0 = shot_bodies_2;
    (&kernelContext_93)->lines_0 = lines_2;
    (&kernelContext_93)->geometry_0 = geometry_2;
    (&kernelContext_93)->shots_0 = shots_2;
    (&kernelContext_93)->lp_0 = lp_2;
    (&kernelContext_93)->ext_0 = ext_3;
    (&kernelContext_93)->engine_contacts_0 = engine_contacts_2;
    (&kernelContext_93)->crush_0 = crush_2;
    (&kernelContext_93)->crush_rw_0 = crush_rw_2;
    (&kernelContext_93)->crush_tab_0 = crush_tab_2;
    (&kernelContext_93)->sw_0 = sw_2;
    threadgroup array<uint, int(1024)> g_scan_2;
    (&kernelContext_93)->g_scan_0 = &g_scan_2;
    threadgroup array<float, int(64)> g_il_best_2;
    (&kernelContext_93)->g_il_best_0 = &g_il_best_2;
    threadgroup array<float, int(256)> g_gi_x_2;
    (&kernelContext_93)->g_gi_x_0 = &g_gi_x_2;
    threadgroup array<float, int(256)> g_gi_m_2;
    (&kernelContext_93)->g_gi_m_0 = &g_gi_m_2;
    threadgroup array<uint, int(1280)> g_gi_lo_2;
    (&kernelContext_93)->g_gi_lo_0 = &g_gi_lo_2;
    threadgroup array<uint, int(1280)> g_gi_hi_2;
    (&kernelContext_93)->g_gi_hi_0 = &g_gi_hi_2;
    uint k_22 = id_1.x;
    bool _S559 = live_0(k_22, &kernelContext_93);
    if(!_S559)
    {
        return;
    }
    uint _S560 = frame_parity_0(&kernelContext_93);
    uint to_0 = 1U - _S560;
    uint _S561 = w_pulses_0(&kernelContext_93);
    uint _S562 = 4U * k_22;
    uint _S563 = _S561 + _S562;
    uint _S564 = _S563 + 2U * _S560;
    uint off_0 = *((&kernelContext_93)->work_0+_S564);
    uint device* _S565 = (&kernelContext_93)->work_0+(_S564 + 1U);
    uint carried_0 = *_S565;
    uint mcount_0 = (&kernelContext_93)->sort_0[(&kernelContext_93)->params_0->chunk_count_0 + 1U + k_22];
    bool first_0;
    if((*_S565) == 0U)
    {
        first_0 = mcount_0 == 0U;
    }
    else
    {
        first_0 = false;
    }
    if(first_0)
    {
        uint _S566 = _S563 + 2U * to_0;
        *((&kernelContext_93)->work_0+_S566) = 0U;
        *((&kernelContext_93)->work_0+(_S566 + 1U)) = 0U;
        packed_float4 _S567 = packed_float4(float4(0.0f) ) ;
        *((&kernelContext_93)->loads_0+k_22) = _S567;
        if(((&kernelContext_93)->params_0->load_model_0) == 1U)
        {
            uint _S568 = l_vec_0(&kernelContext_93);
            uint _S569 = _S568 + 2U * k_22;
            *((&kernelContext_93)->loads_0+_S569) = _S567;
            *((&kernelContext_93)->loads_0+(_S569 + 1U)) = _S567;
        }
        return;
    }
    uint _S570 = body_of_0(k_22, &kernelContext_93);
    uint b_34 = 7U * _S570;
    thread Quat_0 q_13;
    thread float3 origin_3;
    structure_pose_0(_S570, b_34, &q_13, &origin_3, &kernelContext_93);
    float4 _S571 = float4(*((&kernelContext_93)->chunks_0+_S562)) ;
    float3 _S572 = _S571.xyz;
    thread Quat_0 _S573 = q_13;
    float3 _S574 = rotate_0(&_S573, _S572);
    float3 centre_0 = origin_3 + _S574;
    float inv_mass_2 = (float4(*((&kernelContext_93)->bodies_0+b_34)) ).w;
    float m_body_0;
    if(inv_mass_2 > 0.0f)
    {
        m_body_0 = 1.0f / inv_mass_2;
    }
    else
    {
        m_body_0 = float_bits_0(2139095040U);
    }
    uint room_0 = carried_0 + mcount_0;
    uint base_0;
    uint room_1;
    if(room_0 != 0U)
    {
        uint _S575 = a_counters_1(&kernelContext_93);
        uint base_1 = atomic_fetch_add_explicit((&kernelContext_93)->atom_0+(_S575 + 5U + to_0), room_0, memory_order_relaxed);
        if((base_1 + room_0) > ((&kernelContext_93)->params_0->pool_cap_0))
        {
            uint _S576 = atomic_fetch_or_explicit((&kernelContext_93)->atom_0+(_S575 + 3U), 8U, memory_order_relaxed);
            if(base_1 < ((&kernelContext_93)->params_0->pool_cap_0))
            {
                base_0 = (&kernelContext_93)->params_0->pool_cap_0 - base_1;
            }
            else
            {
                base_0 = 0U;
            }
        }
        else
        {
            base_0 = room_0;
        }
        uint _S577 = base_0;
        base_0 = base_1;
        room_1 = _S577;
    }
    else
    {
        base_0 = 0U;
        room_1 = room_0;
    }
    uint _S578 = (&kernelContext_93)->params_0->chunk_count_0;
    float _S579 = _S571.w;
    float4 _S580 = float4(*((&kernelContext_93)->chunks_0+(_S562 + 3U))) ;
    float _S581 = (&kernelContext_93)->params_0->band_0;
    float _S582 = (&kernelContext_93)->params_0->dt_0;
    bool _S583 = ((&kernelContext_93)->params_0->impact_peak_0) != 0U;
    uint _S584 = l_pool_0(_S560, &kernelContext_93);
    uint _S585 = _S584 + 3U * off_0;
    uint _S586 = l_pool_0(to_0, &kernelContext_93);
    uint _S587 = _S586 + 3U * base_0;
    for(;;)
    {
        float3 _S588 = float3(0.0f) ;
        uint _S589 = (&kernelContext_93)->sort_0[k_22];
        uint _S590 = (&kernelContext_93)->sort_0[_S578 + 1U + k_22];
        first_0 = true;
        uint last_0 = 0U;
        uint step_3 = 0U;
        f_total_0 = _S588;
        t_total_0 = _S588;
        for(;;)
        {
            if(step_3 < _S590)
            {
            }
            else
            {
                break;
            }
            p_10 = 4294967295U;
            kept_0 = 0U;
            q3_0 = 0U;
            for(;;)
            {
                if(q3_0 < _S590)
                {
                }
                else
                {
                    break;
                }
                uint key_1 = (uint4((&kernelContext_93)->manifolds_0[_S589 + q3_0].ids_0) ).y + 1U;
                if(first_0)
                {
                    overflow_0 = true;
                }
                else
                {
                    overflow_0 = key_1 > last_0;
                }
                if(overflow_0)
                {
                    if(p_10 == 4294967295U)
                    {
                        overflow_1 = true;
                    }
                    else
                    {
                        overflow_1 = key_1 < kept_0;
                    }
                }
                else
                {
                    overflow_1 = false;
                }
                if(overflow_1)
                {
                    p_10 = q3_0;
                    kept_0 = key_1;
                }
                q3_0 = q3_0 + 1U;
            }
            if(p_10 == 4294967295U)
            {
                break;
            }
            Record_natural_0 r_22 = (&kernelContext_93)->manifolds_0[_S589 + p_10];
            float4 _S591 = float4(r_22.impulse_0) ;
            float3 _S592 = _S591.xyz;
            float j_4 = length(_S592);
            if(j_4 == 0.0f)
            {
                uint _S593 = step_3 + 1U;
                first_0 = false;
                last_0 = kept_0;
                step_3 = _S593;
                continue;
            }
            float m_other_0 = (float4(r_22.other_0) ).x;
            if(isinf(m_body_0))
            {
                if(isinf(m_other_0))
                {
                    m_1 = _S579;
                }
                else
                {
                    m_1 = m_other_0;
                }
            }
            else
            {
                if(isinf(m_other_0))
                {
                    m_1 = m_body_0;
                }
                else
                {
                    m_1 = m_body_0 * m_other_0 / (m_body_0 + m_other_0);
                }
            }
            float _S594 = min(j_4, 2.0f * m_1 * max(_S591.w - _S581, 0.0f));
            if(_S594 < j_4)
            {
                float3 f_1 = _S592 / float3(j_4)  * float3(((j_4 - _S594) / _S582)) ;
                float3 _S595 = t_total_0 + cross((float4(r_22.point_0) ).xyz - centre_0, f_1);
                f_total_1 = f_total_0 + f_1;
                t_total_1 = _S595;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            f_total_0 = f_total_1;
            t_total_0 = t_total_1;
            uint _S593 = step_3 + 1U;
            first_0 = false;
            last_0 = kept_0;
            step_3 = _S593;
        }
        p_10 = 0U;
        kept_0 = 0U;
        for(;;)
        {
            if(p_10 < carried_0)
            {
            }
            else
            {
                break;
            }
            uint _S596 = _S585 + 3U * p_10;
            float4 _S597 = float4(*((&kernelContext_93)->loads_0+_S596)) ;
            thread float4 a_5 = _S597;
            float4 _S598 = float4(*((&kernelContext_93)->loads_0+(_S596 + 1U))) ;
            float4 _S599 = float4(*((&kernelContext_93)->loads_0+(_S596 + 2U))) ;
            float _S600 = _S598.w;
            float mean_0 = pulse_mean_0(_S597.x, _S597.y, _S597.z, _S597.w, _S600, _S582);
            if(mean_0 != 0.0f)
            {
                float3 f_2 = _S599.xyz * float3(mean_0) ;
                float3 _S601 = t_total_0 + cross(_S598.xyz - centre_0, f_2);
                f_total_0 = f_total_0 + f_2;
                t_total_0 = _S601;
            }
            if((a_5.x + a_5.z + _S600) > _S582)
            {
                a_5.x = a_5.x - _S582;
                uint _S602 = _S587 + 3U * kept_0;
                *((&kernelContext_93)->loads_0+_S602) = packed_float4(a_5) ;
                *((&kernelContext_93)->loads_0+(_S602 + 1U)) = packed_float4(_S598) ;
                *((&kernelContext_93)->loads_0+(_S602 + 2U)) = packed_float4(_S599) ;
                kept_0 = kept_0 + 1U;
            }
            p_10 = p_10 + 1U;
        }
        q3_0 = 0U;
        overflow_0 = false;
        for(;;)
        {
            if(q3_0 < _S590)
            {
            }
            else
            {
                break;
            }
            Record_natural_0 r_23 = (&kernelContext_93)->manifolds_0[_S589 + q3_0];
            float4 _S603 = float4(r_23.impulse_0) ;
            float3 _S604 = _S603.xyz;
            float j_5 = length(_S604);
            if(j_5 == 0.0f)
            {
                overflow_1 = overflow_0;
                q3_0 = q3_0 + 1U;
                overflow_0 = overflow_1;
                continue;
            }
            float4 _S605 = float4(r_23.other_0) ;
            float m_other_1 = _S605.x;
            if(isinf(m_body_0))
            {
                if(isinf(m_other_1))
                {
                    m_1 = _S579;
                }
                else
                {
                    m_1 = m_other_1;
                }
            }
            else
            {
                if(isinf(m_other_1))
                {
                    m_1 = m_body_0;
                }
                else
                {
                    m_1 = m_body_0 * m_other_1 / (m_body_0 + m_other_1);
                }
            }
            float _S606 = _S603.w;
            float _S607 = min(j_5, 2.0f * m_1 * max(_S606 - _S581, 0.0f));
            if(_S607 <= 0.0f)
            {
                overflow_1 = overflow_0;
                q3_0 = q3_0 + 1U;
                overflow_0 = overflow_1;
                continue;
            }
            float _S608 = _S580.y;
            float duration_1 = hertz_duration_0(m_1, min(_S605.z, _S580.z), 1.0f / ((1.0f - _S608 * _S608) / _S580.x + 1.0f / _S605.y), _S606);
            float peak_1 = 3.14159274101257324f * _S607 / (2.0f * duration_1);
            float3 dir_0 = _S604 / float3(j_5) ;
            float mean_1;
            if(_S583)
            {
                mean_1 = peak_1;
            }
            else
            {
                mean_1 = pulse_mean_0(0.0f, 0.0f, 0.0f, peak_1, duration_1, _S582);
            }
            if(mean_1 != 0.0f)
            {
                float3 f_3 = dir_0 * float3(mean_1) ;
                float3 _S609 = t_total_0 + cross((float4(r_23.point_0) ).xyz - centre_0, f_3);
                f_total_1 = f_total_0 + f_3;
                t_total_1 = _S609;
            }
            else
            {
                f_total_1 = f_total_0;
                t_total_1 = t_total_0;
            }
            uint kept_1;
            if(duration_1 > _S582)
            {
                if(kept_0 < room_1)
                {
                    uint _S610 = _S587 + 3U * kept_0;
                    *((&kernelContext_93)->loads_0+_S610) = packed_float4(float4(- _S582, 0.0f, 0.0f, peak_1)) ;
                    *((&kernelContext_93)->loads_0+(_S610 + 1U)) = packed_float4(float4((float4(r_23.point_0) ).xyz, duration_1)) ;
                    *((&kernelContext_93)->loads_0+(_S610 + 2U)) = packed_float4(float4(dir_0, 0.0f)) ;
                    kept_1 = kept_0 + 1U;
                    overflow_1 = overflow_0;
                }
                else
                {
                    kept_1 = kept_0;
                    overflow_1 = true;
                }
            }
            else
            {
                kept_1 = kept_0;
                overflow_1 = overflow_0;
            }
            f_total_0 = f_total_1;
            t_total_0 = t_total_1;
            kept_0 = kept_1;
            q3_0 = q3_0 + 1U;
            overflow_0 = overflow_1;
        }
        break;
    }
    if(overflow_0)
    {
        uint _S611 = a_counters_1(&kernelContext_93);
        uint _S612 = atomic_fetch_or_explicit((&kernelContext_93)->atom_0+(_S611 + 3U), 8U, memory_order_relaxed);
    }
    uint _S613 = _S563 + 2U * to_0;
    *((&kernelContext_93)->work_0+_S613) = base_0;
    *((&kernelContext_93)->work_0+(_S613 + 1U)) = kept_0;
    *((&kernelContext_93)->loads_0+k_22) = packed_float4(float4(length(f_total_0), f_total_0)) ;
    if(((&kernelContext_93)->params_0->load_model_0) == 1U)
    {
        uint _S614 = l_vec_0(&kernelContext_93);
        uint _S615 = _S614 + 2U * k_22;
        *((&kernelContext_93)->loads_0+_S615) = packed_float4(float4(f_total_0, 0.0f)) ;
        *((&kernelContext_93)->loads_0+(_S615 + 1U)) = packed_float4(float4(t_total_0, 0.0f)) ;
    }
    return;
}

[[kernel]] void fr_breaks(uint3 id_2 [[thread_position_in_grid]], FractureParams_0 constant* params_3 [[buffer(0)]], atomic<uint> device* atom_3 [[buffer(5)]], uint device* work_3 [[buffer(4)]], uint device* sort_3 [[buffer(11)]], packed_float4 device* loads_3 [[buffer(12)]], packed_float4 device* frames_3 [[buffer(6)]], packed_float4 device* bodies_3 [[buffer(7)]], packed_float4 device* chunks_3 [[buffer(1)]], Record_natural_0 device* manifolds_3 [[buffer(10)]], packed_uint4 device* bonds_3 [[buffer(2)]], uint device* args_3 [[buffer(13)]], uint device* info_3 [[buffer(15)]], ScanParams_0 constant* scan_3 [[buffer(14)]], packed_float4 device* parts_3 [[buffer(3)]], packed_float4 device* colliders_3 [[buffer(8)]], packed_uint4 device* collider_info_3 [[buffer(9)]], packed_float4 device* view_chunks_3 [[buffer(17)]], ViewParams_0 constant* view_3 [[buffer(16)]], packed_float4 device* objects_3 [[buffer(18)]], uint device* shot_bodies_3 [[buffer(20)]], float device* lines_3 [[buffer(19)]], packed_float4 device* geometry_3 [[buffer(21)]], packed_float4 device* shots_3 [[buffer(22)]], packed_float4 device* lp_3 [[buffer(24)]], packed_float4 device* ext_4 [[buffer(23)]], packed_float4 device* engine_contacts_3 [[buffer(25)]], CrushParams_0 constant* crush_3 [[buffer(28)]], packed_float4 device* crush_rw_3 [[buffer(27)]], packed_float4 device* crush_tab_3 [[buffer(26)]], packed_float4 device* sw_3 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_94;
    (&kernelContext_94)->params_0 = params_3;
    (&kernelContext_94)->atom_0 = atom_3;
    (&kernelContext_94)->work_0 = work_3;
    (&kernelContext_94)->sort_0 = sort_3;
    (&kernelContext_94)->loads_0 = loads_3;
    (&kernelContext_94)->frames_0 = frames_3;
    (&kernelContext_94)->bodies_0 = bodies_3;
    (&kernelContext_94)->chunks_0 = chunks_3;
    (&kernelContext_94)->manifolds_0 = manifolds_3;
    (&kernelContext_94)->bonds_0 = bonds_3;
    (&kernelContext_94)->args_0 = args_3;
    (&kernelContext_94)->info_0 = info_3;
    (&kernelContext_94)->scan_0 = scan_3;
    (&kernelContext_94)->parts_0 = parts_3;
    (&kernelContext_94)->colliders_0 = colliders_3;
    (&kernelContext_94)->collider_info_0 = collider_info_3;
    (&kernelContext_94)->view_chunks_0 = view_chunks_3;
    (&kernelContext_94)->view_0 = view_3;
    (&kernelContext_94)->objects_0 = objects_3;
    (&kernelContext_94)->shot_bodies_0 = shot_bodies_3;
    (&kernelContext_94)->lines_0 = lines_3;
    (&kernelContext_94)->geometry_0 = geometry_3;
    (&kernelContext_94)->shots_0 = shots_3;
    (&kernelContext_94)->lp_0 = lp_3;
    (&kernelContext_94)->ext_0 = ext_4;
    (&kernelContext_94)->engine_contacts_0 = engine_contacts_3;
    (&kernelContext_94)->crush_0 = crush_3;
    (&kernelContext_94)->crush_rw_0 = crush_rw_3;
    (&kernelContext_94)->crush_tab_0 = crush_tab_3;
    (&kernelContext_94)->sw_0 = sw_3;
    threadgroup array<uint, int(1024)> g_scan_3;
    (&kernelContext_94)->g_scan_0 = &g_scan_3;
    threadgroup array<float, int(64)> g_il_best_3;
    (&kernelContext_94)->g_il_best_0 = &g_il_best_3;
    threadgroup array<float, int(256)> g_gi_x_3;
    (&kernelContext_94)->g_gi_x_0 = &g_gi_x_3;
    threadgroup array<float, int(256)> g_gi_m_3;
    (&kernelContext_94)->g_gi_m_0 = &g_gi_m_3;
    threadgroup array<uint, int(1280)> g_gi_lo_3;
    (&kernelContext_94)->g_gi_lo_0 = &g_gi_lo_3;
    threadgroup array<uint, int(1280)> g_gi_hi_3;
    (&kernelContext_94)->g_gi_hi_0 = &g_gi_hi_3;
    uint i_7 = id_2.x;
    bool _S616;
    if(i_7 >= (params_3->bond_used_0))
    {
        _S616 = true;
    }
    else
    {
        uint _S617 = w_alive_0(&kernelContext_94);
        _S616 = (*((&kernelContext_94)->work_0+(_S617 + i_7))) == 0U;
    }
    if(_S616)
    {
        return;
    }
    uint4 _S618 = uint4(*((&kernelContext_94)->bonds_0+i_7)) ;
    uint _S619 = _S618.x;
    if((max((float4(*((&kernelContext_94)->loads_0+_S619)) ).x, (float4(*((&kernelContext_94)->loads_0+_S618.y)) ).x)) > (as_type<float>((_S618.z))))
    {
        uint _S620 = w_alive_0(&kernelContext_94);
        *((&kernelContext_94)->work_0+(_S620 + i_7)) = 0U;
        uint _S621 = a_dirty_0(&kernelContext_94);
        uint _S622 = body_of_0(_S619, &kernelContext_94);
        uint _S623 = atomic_fetch_or_explicit((&kernelContext_94)->atom_0+(_S621 + _S622), 1U, memory_order_relaxed);
        uint _S624 = a_counters_1(&kernelContext_94);
        uint _S625 = atomic_fetch_add_explicit((&kernelContext_94)->atom_0+_S624, 1U, memory_order_relaxed);
        uint _S626 = atomic_fetch_add_explicit((&kernelContext_94)->atom_0+(_S624 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_7, &kernelContext_94);
    }
    return;
}

uint a_moved_0(KernelContext_0 thread* kernelContext_95)
{
    uint _S627 = a_events_0(kernelContext_95);
    return _S627 + kernelContext_95->params_0->ev_broken_cap_0;
}

uint a_view_0(KernelContext_0 thread* kernelContext_96)
{
    uint _S628 = a_moved_0(kernelContext_96);
    return _S628 + 2U * kernelContext_96->params_0->ev_moved_cap_0;
}

[[kernel]] void fr_stress_clear(uint3 id_3 [[thread_position_in_grid]], FractureParams_0 constant* params_4 [[buffer(0)]], atomic<uint> device* atom_4 [[buffer(5)]], uint device* work_4 [[buffer(4)]], uint device* sort_4 [[buffer(11)]], packed_float4 device* loads_4 [[buffer(12)]], packed_float4 device* frames_4 [[buffer(6)]], packed_float4 device* bodies_4 [[buffer(7)]], packed_float4 device* chunks_4 [[buffer(1)]], Record_natural_0 device* manifolds_4 [[buffer(10)]], packed_uint4 device* bonds_4 [[buffer(2)]], uint device* args_4 [[buffer(13)]], uint device* info_4 [[buffer(15)]], ScanParams_0 constant* scan_4 [[buffer(14)]], packed_float4 device* parts_4 [[buffer(3)]], packed_float4 device* colliders_4 [[buffer(8)]], packed_uint4 device* collider_info_4 [[buffer(9)]], packed_float4 device* view_chunks_4 [[buffer(17)]], ViewParams_0 constant* view_4 [[buffer(16)]], packed_float4 device* objects_4 [[buffer(18)]], uint device* shot_bodies_4 [[buffer(20)]], float device* lines_4 [[buffer(19)]], packed_float4 device* geometry_4 [[buffer(21)]], packed_float4 device* shots_4 [[buffer(22)]], packed_float4 device* lp_4 [[buffer(24)]], packed_float4 device* ext_5 [[buffer(23)]], packed_float4 device* engine_contacts_4 [[buffer(25)]], CrushParams_0 constant* crush_4 [[buffer(28)]], packed_float4 device* crush_rw_4 [[buffer(27)]], packed_float4 device* crush_tab_4 [[buffer(26)]], packed_float4 device* sw_4 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_97;
    (&kernelContext_97)->params_0 = params_4;
    (&kernelContext_97)->atom_0 = atom_4;
    (&kernelContext_97)->work_0 = work_4;
    (&kernelContext_97)->sort_0 = sort_4;
    (&kernelContext_97)->loads_0 = loads_4;
    (&kernelContext_97)->frames_0 = frames_4;
    (&kernelContext_97)->bodies_0 = bodies_4;
    (&kernelContext_97)->chunks_0 = chunks_4;
    (&kernelContext_97)->manifolds_0 = manifolds_4;
    (&kernelContext_97)->bonds_0 = bonds_4;
    (&kernelContext_97)->args_0 = args_4;
    (&kernelContext_97)->info_0 = info_4;
    (&kernelContext_97)->scan_0 = scan_4;
    (&kernelContext_97)->parts_0 = parts_4;
    (&kernelContext_97)->colliders_0 = colliders_4;
    (&kernelContext_97)->collider_info_0 = collider_info_4;
    (&kernelContext_97)->view_chunks_0 = view_chunks_4;
    (&kernelContext_97)->view_0 = view_4;
    (&kernelContext_97)->objects_0 = objects_4;
    (&kernelContext_97)->shot_bodies_0 = shot_bodies_4;
    (&kernelContext_97)->lines_0 = lines_4;
    (&kernelContext_97)->geometry_0 = geometry_4;
    (&kernelContext_97)->shots_0 = shots_4;
    (&kernelContext_97)->lp_0 = lp_4;
    (&kernelContext_97)->ext_0 = ext_5;
    (&kernelContext_97)->engine_contacts_0 = engine_contacts_4;
    (&kernelContext_97)->crush_0 = crush_4;
    (&kernelContext_97)->crush_rw_0 = crush_rw_4;
    (&kernelContext_97)->crush_tab_0 = crush_tab_4;
    (&kernelContext_97)->sw_0 = sw_4;
    threadgroup array<uint, int(1024)> g_scan_4;
    (&kernelContext_97)->g_scan_0 = &g_scan_4;
    threadgroup array<float, int(64)> g_il_best_4;
    (&kernelContext_97)->g_il_best_0 = &g_il_best_4;
    threadgroup array<float, int(256)> g_gi_x_4;
    (&kernelContext_97)->g_gi_x_0 = &g_gi_x_4;
    threadgroup array<float, int(256)> g_gi_m_4;
    (&kernelContext_97)->g_gi_m_0 = &g_gi_m_4;
    threadgroup array<uint, int(1280)> g_gi_lo_4;
    (&kernelContext_97)->g_gi_lo_0 = &g_gi_lo_4;
    threadgroup array<uint, int(1280)> g_gi_hi_4;
    (&kernelContext_97)->g_gi_hi_0 = &g_gi_hi_4;
    uint _S629 = id_3.x;
    if(_S629 < (params_4->chunk_count_0))
    {
        uint _S630 = a_view_0(&kernelContext_97);
        atomic_store_explicit((&kernelContext_97)->atom_0+(_S630 + _S629), 0U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_stress_breaks(uint3 id_4 [[thread_position_in_grid]], FractureParams_0 constant* params_5 [[buffer(0)]], atomic<uint> device* atom_5 [[buffer(5)]], uint device* work_5 [[buffer(4)]], uint device* sort_5 [[buffer(11)]], packed_float4 device* loads_5 [[buffer(12)]], packed_float4 device* frames_5 [[buffer(6)]], packed_float4 device* bodies_5 [[buffer(7)]], packed_float4 device* chunks_5 [[buffer(1)]], Record_natural_0 device* manifolds_5 [[buffer(10)]], packed_uint4 device* bonds_5 [[buffer(2)]], uint device* args_5 [[buffer(13)]], uint device* info_5 [[buffer(15)]], ScanParams_0 constant* scan_5 [[buffer(14)]], packed_float4 device* parts_5 [[buffer(3)]], packed_float4 device* colliders_5 [[buffer(8)]], packed_uint4 device* collider_info_5 [[buffer(9)]], packed_float4 device* view_chunks_5 [[buffer(17)]], ViewParams_0 constant* view_5 [[buffer(16)]], packed_float4 device* objects_5 [[buffer(18)]], uint device* shot_bodies_5 [[buffer(20)]], float device* lines_5 [[buffer(19)]], packed_float4 device* geometry_5 [[buffer(21)]], packed_float4 device* shots_5 [[buffer(22)]], packed_float4 device* lp_5 [[buffer(24)]], packed_float4 device* ext_6 [[buffer(23)]], packed_float4 device* engine_contacts_5 [[buffer(25)]], CrushParams_0 constant* crush_5 [[buffer(28)]], packed_float4 device* crush_rw_5 [[buffer(27)]], packed_float4 device* crush_tab_5 [[buffer(26)]], packed_float4 device* sw_5 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_98;
    (&kernelContext_98)->params_0 = params_5;
    (&kernelContext_98)->atom_0 = atom_5;
    (&kernelContext_98)->work_0 = work_5;
    (&kernelContext_98)->sort_0 = sort_5;
    (&kernelContext_98)->loads_0 = loads_5;
    (&kernelContext_98)->frames_0 = frames_5;
    (&kernelContext_98)->bodies_0 = bodies_5;
    (&kernelContext_98)->chunks_0 = chunks_5;
    (&kernelContext_98)->manifolds_0 = manifolds_5;
    (&kernelContext_98)->bonds_0 = bonds_5;
    (&kernelContext_98)->args_0 = args_5;
    (&kernelContext_98)->info_0 = info_5;
    (&kernelContext_98)->scan_0 = scan_5;
    (&kernelContext_98)->parts_0 = parts_5;
    (&kernelContext_98)->colliders_0 = colliders_5;
    (&kernelContext_98)->collider_info_0 = collider_info_5;
    (&kernelContext_98)->view_chunks_0 = view_chunks_5;
    (&kernelContext_98)->view_0 = view_5;
    (&kernelContext_98)->objects_0 = objects_5;
    (&kernelContext_98)->shot_bodies_0 = shot_bodies_5;
    (&kernelContext_98)->lines_0 = lines_5;
    (&kernelContext_98)->geometry_0 = geometry_5;
    (&kernelContext_98)->shots_0 = shots_5;
    (&kernelContext_98)->lp_0 = lp_5;
    (&kernelContext_98)->ext_0 = ext_6;
    (&kernelContext_98)->engine_contacts_0 = engine_contacts_5;
    (&kernelContext_98)->crush_0 = crush_5;
    (&kernelContext_98)->crush_rw_0 = crush_rw_5;
    (&kernelContext_98)->crush_tab_0 = crush_tab_5;
    (&kernelContext_98)->sw_0 = sw_5;
    threadgroup array<uint, int(1024)> g_scan_5;
    (&kernelContext_98)->g_scan_0 = &g_scan_5;
    threadgroup array<float, int(64)> g_il_best_5;
    (&kernelContext_98)->g_il_best_0 = &g_il_best_5;
    threadgroup array<float, int(256)> g_gi_x_5;
    (&kernelContext_98)->g_gi_x_0 = &g_gi_x_5;
    threadgroup array<float, int(256)> g_gi_m_5;
    (&kernelContext_98)->g_gi_m_0 = &g_gi_m_5;
    threadgroup array<uint, int(1280)> g_gi_lo_5;
    (&kernelContext_98)->g_gi_lo_0 = &g_gi_lo_5;
    threadgroup array<uint, int(1280)> g_gi_hi_5;
    (&kernelContext_98)->g_gi_hi_0 = &g_gi_hi_5;
    uint i_8 = id_4.x;
    bool _S631;
    if(i_8 >= (params_5->bond_used_0))
    {
        _S631 = true;
    }
    else
    {
        uint _S632 = w_alive_0(&kernelContext_98);
        _S631 = (*((&kernelContext_98)->work_0+(_S632 + i_8))) == 0U;
    }
    if(_S631)
    {
        return;
    }
    uint4 _S633 = uint4(*((&kernelContext_98)->bonds_0+i_8)) ;
    float capacity_0 = (as_type<float>((_S633.z)));
    if(capacity_0 <= 0.0f)
    {
        return;
    }
    uint _S634 = _S633.x;
    uint _S635 = _S633.y;
    uint u_6 = (as_type<uint>((max(max((float4(*((&kernelContext_98)->loads_0+_S634)) ).x, (float4(*((&kernelContext_98)->loads_0+_S635)) ).x), 0.0f) / capacity_0)));
    uint _S636 = a_view_0(&kernelContext_98);
    uint _S637 = atomic_fetch_max_explicit((&kernelContext_98)->atom_0+(_S636 + _S634), u_6, memory_order_relaxed);
    uint _S638 = atomic_fetch_max_explicit((&kernelContext_98)->atom_0+(_S636 + _S635), u_6, memory_order_relaxed);
    return;
}

[[kernel]] void fr_host_breaks(uint3 id_5 [[thread_position_in_grid]], FractureParams_0 constant* params_6 [[buffer(0)]], atomic<uint> device* atom_6 [[buffer(5)]], uint device* work_6 [[buffer(4)]], uint device* sort_6 [[buffer(11)]], packed_float4 device* loads_6 [[buffer(12)]], packed_float4 device* frames_6 [[buffer(6)]], packed_float4 device* bodies_6 [[buffer(7)]], packed_float4 device* chunks_6 [[buffer(1)]], Record_natural_0 device* manifolds_6 [[buffer(10)]], packed_uint4 device* bonds_6 [[buffer(2)]], uint device* args_6 [[buffer(13)]], uint device* info_6 [[buffer(15)]], ScanParams_0 constant* scan_6 [[buffer(14)]], packed_float4 device* parts_6 [[buffer(3)]], packed_float4 device* colliders_6 [[buffer(8)]], packed_uint4 device* collider_info_6 [[buffer(9)]], packed_float4 device* view_chunks_6 [[buffer(17)]], ViewParams_0 constant* view_6 [[buffer(16)]], packed_float4 device* objects_6 [[buffer(18)]], uint device* shot_bodies_6 [[buffer(20)]], float device* lines_6 [[buffer(19)]], packed_float4 device* geometry_6 [[buffer(21)]], packed_float4 device* shots_6 [[buffer(22)]], packed_float4 device* lp_6 [[buffer(24)]], packed_float4 device* ext_7 [[buffer(23)]], packed_float4 device* engine_contacts_6 [[buffer(25)]], CrushParams_0 constant* crush_6 [[buffer(28)]], packed_float4 device* crush_rw_6 [[buffer(27)]], packed_float4 device* crush_tab_6 [[buffer(26)]], packed_float4 device* sw_6 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_99;
    (&kernelContext_99)->params_0 = params_6;
    (&kernelContext_99)->atom_0 = atom_6;
    (&kernelContext_99)->work_0 = work_6;
    (&kernelContext_99)->sort_0 = sort_6;
    (&kernelContext_99)->loads_0 = loads_6;
    (&kernelContext_99)->frames_0 = frames_6;
    (&kernelContext_99)->bodies_0 = bodies_6;
    (&kernelContext_99)->chunks_0 = chunks_6;
    (&kernelContext_99)->manifolds_0 = manifolds_6;
    (&kernelContext_99)->bonds_0 = bonds_6;
    (&kernelContext_99)->args_0 = args_6;
    (&kernelContext_99)->info_0 = info_6;
    (&kernelContext_99)->scan_0 = scan_6;
    (&kernelContext_99)->parts_0 = parts_6;
    (&kernelContext_99)->colliders_0 = colliders_6;
    (&kernelContext_99)->collider_info_0 = collider_info_6;
    (&kernelContext_99)->view_chunks_0 = view_chunks_6;
    (&kernelContext_99)->view_0 = view_6;
    (&kernelContext_99)->objects_0 = objects_6;
    (&kernelContext_99)->shot_bodies_0 = shot_bodies_6;
    (&kernelContext_99)->lines_0 = lines_6;
    (&kernelContext_99)->geometry_0 = geometry_6;
    (&kernelContext_99)->shots_0 = shots_6;
    (&kernelContext_99)->lp_0 = lp_6;
    (&kernelContext_99)->ext_0 = ext_7;
    (&kernelContext_99)->engine_contacts_0 = engine_contacts_6;
    (&kernelContext_99)->crush_0 = crush_6;
    (&kernelContext_99)->crush_rw_0 = crush_rw_6;
    (&kernelContext_99)->crush_tab_0 = crush_tab_6;
    (&kernelContext_99)->sw_0 = sw_6;
    threadgroup array<uint, int(1024)> g_scan_6;
    (&kernelContext_99)->g_scan_0 = &g_scan_6;
    threadgroup array<float, int(64)> g_il_best_6;
    (&kernelContext_99)->g_il_best_0 = &g_il_best_6;
    threadgroup array<float, int(256)> g_gi_x_6;
    (&kernelContext_99)->g_gi_x_0 = &g_gi_x_6;
    threadgroup array<float, int(256)> g_gi_m_6;
    (&kernelContext_99)->g_gi_m_0 = &g_gi_m_6;
    threadgroup array<uint, int(1280)> g_gi_lo_6;
    (&kernelContext_99)->g_gi_lo_0 = &g_gi_lo_6;
    threadgroup array<uint, int(1280)> g_gi_hi_6;
    (&kernelContext_99)->g_gi_hi_0 = &g_gi_hi_6;
    uint i_9 = id_5.x;
    uint _S639 = w_host_breaks_0(&kernelContext_99);
    if(i_9 >= (*((&kernelContext_99)->work_0+_S639)))
    {
        return;
    }
    uint device* _S640 = (&kernelContext_99)->work_0+(_S639 + 1U + i_9);
    uint b_35 = *_S640;
    bool _S641;
    if((*_S640) >= ((&kernelContext_99)->params_0->bond_count_0))
    {
        _S641 = true;
    }
    else
    {
        uint _S642 = w_alive_0(&kernelContext_99);
        _S641 = (*((&kernelContext_99)->work_0+(_S642 + b_35))) == 0U;
    }
    if(_S641)
    {
        return;
    }
    uint _S643 = w_alive_0(&kernelContext_99);
    *((&kernelContext_99)->work_0+(_S643 + b_35)) = 0U;
    uint _S644 = a_dirty_0(&kernelContext_99);
    uint _S645 = body_of_0((uint4(*((&kernelContext_99)->bonds_0+b_35)) ).x, &kernelContext_99);
    uint _S646 = atomic_fetch_or_explicit((&kernelContext_99)->atom_0+(_S644 + _S645), 1U, memory_order_relaxed);
    uint _S647 = a_counters_1(&kernelContext_99);
    uint _S648 = atomic_fetch_add_explicit((&kernelContext_99)->atom_0+_S647, 1U, memory_order_relaxed);
    uint _S649 = atomic_fetch_add_explicit((&kernelContext_99)->atom_0+(_S647 + 1U), 1U, memory_order_relaxed);
    event_broken_0(b_35, &kernelContext_99);
    return;
}

[[kernel]] void fr_frame_begin(uint3 id_6 [[thread_position_in_grid]], FractureParams_0 constant* params_7 [[buffer(0)]], atomic<uint> device* atom_7 [[buffer(5)]], uint device* work_7 [[buffer(4)]], uint device* sort_7 [[buffer(11)]], packed_float4 device* loads_7 [[buffer(12)]], packed_float4 device* frames_7 [[buffer(6)]], packed_float4 device* bodies_7 [[buffer(7)]], packed_float4 device* chunks_7 [[buffer(1)]], Record_natural_0 device* manifolds_7 [[buffer(10)]], packed_uint4 device* bonds_7 [[buffer(2)]], uint device* args_7 [[buffer(13)]], uint device* info_7 [[buffer(15)]], ScanParams_0 constant* scan_7 [[buffer(14)]], packed_float4 device* parts_7 [[buffer(3)]], packed_float4 device* colliders_7 [[buffer(8)]], packed_uint4 device* collider_info_7 [[buffer(9)]], packed_float4 device* view_chunks_7 [[buffer(17)]], ViewParams_0 constant* view_7 [[buffer(16)]], packed_float4 device* objects_7 [[buffer(18)]], uint device* shot_bodies_7 [[buffer(20)]], float device* lines_7 [[buffer(19)]], packed_float4 device* geometry_7 [[buffer(21)]], packed_float4 device* shots_7 [[buffer(22)]], packed_float4 device* lp_7 [[buffer(24)]], packed_float4 device* ext_8 [[buffer(23)]], packed_float4 device* engine_contacts_7 [[buffer(25)]], CrushParams_0 constant* crush_7 [[buffer(28)]], packed_float4 device* crush_rw_7 [[buffer(27)]], packed_float4 device* crush_tab_7 [[buffer(26)]], packed_float4 device* sw_7 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_100;
    (&kernelContext_100)->params_0 = params_7;
    (&kernelContext_100)->atom_0 = atom_7;
    (&kernelContext_100)->work_0 = work_7;
    (&kernelContext_100)->sort_0 = sort_7;
    (&kernelContext_100)->loads_0 = loads_7;
    (&kernelContext_100)->frames_0 = frames_7;
    (&kernelContext_100)->bodies_0 = bodies_7;
    (&kernelContext_100)->chunks_0 = chunks_7;
    (&kernelContext_100)->manifolds_0 = manifolds_7;
    (&kernelContext_100)->bonds_0 = bonds_7;
    (&kernelContext_100)->args_0 = args_7;
    (&kernelContext_100)->info_0 = info_7;
    (&kernelContext_100)->scan_0 = scan_7;
    (&kernelContext_100)->parts_0 = parts_7;
    (&kernelContext_100)->colliders_0 = colliders_7;
    (&kernelContext_100)->collider_info_0 = collider_info_7;
    (&kernelContext_100)->view_chunks_0 = view_chunks_7;
    (&kernelContext_100)->view_0 = view_7;
    (&kernelContext_100)->objects_0 = objects_7;
    (&kernelContext_100)->shot_bodies_0 = shot_bodies_7;
    (&kernelContext_100)->lines_0 = lines_7;
    (&kernelContext_100)->geometry_0 = geometry_7;
    (&kernelContext_100)->shots_0 = shots_7;
    (&kernelContext_100)->lp_0 = lp_7;
    (&kernelContext_100)->ext_0 = ext_8;
    (&kernelContext_100)->engine_contacts_0 = engine_contacts_7;
    (&kernelContext_100)->crush_0 = crush_7;
    (&kernelContext_100)->crush_rw_0 = crush_rw_7;
    (&kernelContext_100)->crush_tab_0 = crush_tab_7;
    (&kernelContext_100)->sw_0 = sw_7;
    threadgroup array<uint, int(1024)> g_scan_7;
    (&kernelContext_100)->g_scan_0 = &g_scan_7;
    threadgroup array<float, int(64)> g_il_best_7;
    (&kernelContext_100)->g_il_best_0 = &g_il_best_7;
    threadgroup array<float, int(256)> g_gi_x_7;
    (&kernelContext_100)->g_gi_x_0 = &g_gi_x_7;
    threadgroup array<float, int(256)> g_gi_m_7;
    (&kernelContext_100)->g_gi_m_0 = &g_gi_m_7;
    threadgroup array<uint, int(1280)> g_gi_lo_7;
    (&kernelContext_100)->g_gi_lo_0 = &g_gi_lo_7;
    threadgroup array<uint, int(1280)> g_gi_hi_7;
    (&kernelContext_100)->g_gi_hi_0 = &g_gi_hi_7;
    uint _S650 = w_frame_0(&kernelContext_100);
    *((&kernelContext_100)->work_0+_S650) = 1U - *((&kernelContext_100)->work_0+_S650);
    uint _S651 = _S650 + 1U;
    *((&kernelContext_100)->work_0+_S651) = *((&kernelContext_100)->work_0+_S651) + 1U;
    uint _S652 = _S650 + 2U;
    *((&kernelContext_100)->work_0+_S652) = *((&kernelContext_100)->work_0+_S652) + 1U;
    return;
}

uint groups_of_0(uint n_4, uint size_0)
{
    uint _S653 = (n_4 + size_0 - 1U) / size_0;
    return _S653;
}

void set_args_0(uint at_8, uint x_3, KernelContext_0 thread* kernelContext_101)
{
    uint _S654 = 3U * at_8;
    *(kernelContext_101->args_0+_S654) = x_3;
    *(kernelContext_101->args_0+(_S654 + 1U)) = 1U;
    *(kernelContext_101->args_0+(_S654 + 2U)) = 1U;
    return;
}

[[kernel]] void fr_quiet(uint3 id_7 [[thread_position_in_grid]], FractureParams_0 constant* params_8 [[buffer(0)]], atomic<uint> device* atom_8 [[buffer(5)]], uint device* work_8 [[buffer(4)]], uint device* sort_8 [[buffer(11)]], packed_float4 device* loads_8 [[buffer(12)]], packed_float4 device* frames_8 [[buffer(6)]], packed_float4 device* bodies_8 [[buffer(7)]], packed_float4 device* chunks_8 [[buffer(1)]], Record_natural_0 device* manifolds_8 [[buffer(10)]], packed_uint4 device* bonds_8 [[buffer(2)]], uint device* args_8 [[buffer(13)]], uint device* info_8 [[buffer(15)]], ScanParams_0 constant* scan_8 [[buffer(14)]], packed_float4 device* parts_8 [[buffer(3)]], packed_float4 device* colliders_8 [[buffer(8)]], packed_uint4 device* collider_info_8 [[buffer(9)]], packed_float4 device* view_chunks_8 [[buffer(17)]], ViewParams_0 constant* view_8 [[buffer(16)]], packed_float4 device* objects_8 [[buffer(18)]], uint device* shot_bodies_8 [[buffer(20)]], float device* lines_8 [[buffer(19)]], packed_float4 device* geometry_8 [[buffer(21)]], packed_float4 device* shots_8 [[buffer(22)]], packed_float4 device* lp_8 [[buffer(24)]], packed_float4 device* ext_9 [[buffer(23)]], packed_float4 device* engine_contacts_8 [[buffer(25)]], CrushParams_0 constant* crush_8 [[buffer(28)]], packed_float4 device* crush_rw_8 [[buffer(27)]], packed_float4 device* crush_tab_8 [[buffer(26)]], packed_float4 device* sw_8 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_102;
    (&kernelContext_102)->params_0 = params_8;
    (&kernelContext_102)->atom_0 = atom_8;
    (&kernelContext_102)->work_0 = work_8;
    (&kernelContext_102)->sort_0 = sort_8;
    (&kernelContext_102)->loads_0 = loads_8;
    (&kernelContext_102)->frames_0 = frames_8;
    (&kernelContext_102)->bodies_0 = bodies_8;
    (&kernelContext_102)->chunks_0 = chunks_8;
    (&kernelContext_102)->manifolds_0 = manifolds_8;
    (&kernelContext_102)->bonds_0 = bonds_8;
    (&kernelContext_102)->args_0 = args_8;
    (&kernelContext_102)->info_0 = info_8;
    (&kernelContext_102)->scan_0 = scan_8;
    (&kernelContext_102)->parts_0 = parts_8;
    (&kernelContext_102)->colliders_0 = colliders_8;
    (&kernelContext_102)->collider_info_0 = collider_info_8;
    (&kernelContext_102)->view_chunks_0 = view_chunks_8;
    (&kernelContext_102)->view_0 = view_8;
    (&kernelContext_102)->objects_0 = objects_8;
    (&kernelContext_102)->shot_bodies_0 = shot_bodies_8;
    (&kernelContext_102)->lines_0 = lines_8;
    (&kernelContext_102)->geometry_0 = geometry_8;
    (&kernelContext_102)->shots_0 = shots_8;
    (&kernelContext_102)->lp_0 = lp_8;
    (&kernelContext_102)->ext_0 = ext_9;
    (&kernelContext_102)->engine_contacts_0 = engine_contacts_8;
    (&kernelContext_102)->crush_0 = crush_8;
    (&kernelContext_102)->crush_rw_0 = crush_rw_8;
    (&kernelContext_102)->crush_tab_0 = crush_tab_8;
    (&kernelContext_102)->sw_0 = sw_8;
    threadgroup array<uint, int(1024)> g_scan_8;
    (&kernelContext_102)->g_scan_0 = &g_scan_8;
    threadgroup array<float, int(64)> g_il_best_8;
    (&kernelContext_102)->g_il_best_0 = &g_il_best_8;
    threadgroup array<float, int(256)> g_gi_x_8;
    (&kernelContext_102)->g_gi_x_0 = &g_gi_x_8;
    threadgroup array<float, int(256)> g_gi_m_8;
    (&kernelContext_102)->g_gi_m_0 = &g_gi_m_8;
    threadgroup array<uint, int(1280)> g_gi_lo_8;
    (&kernelContext_102)->g_gi_lo_0 = &g_gi_lo_8;
    threadgroup array<uint, int(1280)> g_gi_hi_8;
    (&kernelContext_102)->g_gi_hi_0 = &g_gi_hi_8;
    uint _S655 = groups_of_0(params_8->chunk_used_0, 64U);
    set_args_0(17U, _S655, &kernelContext_102);
    uint _S656 = groups_of_0((&kernelContext_102)->params_0->bond_used_0, 64U);
    set_args_0(18U, _S656, &kernelContext_102);
    uint device* _S657 = (&kernelContext_102)->args_0+72U;
    uint _S658 = a_counters_1(&kernelContext_102);
    uint _S659 = _S658 + 5U;
    uint _S660 = frame_parity_0(&kernelContext_102);
    uint _S661 = atomic_load_explicit((&kernelContext_102)->atom_0+(_S659 + _S660), memory_order_relaxed);
    int _S662;
    if(_S661 == 0U)
    {
        _S662 = int(1);
    }
    else
    {
        _S662 = int(0);
    }
    *_S657 = uint(_S662);
    return;
}

[[kernel]] void fr_gate(uint3 id_8 [[thread_position_in_grid]], FractureParams_0 constant* params_9 [[buffer(0)]], atomic<uint> device* atom_9 [[buffer(5)]], uint device* work_9 [[buffer(4)]], uint device* sort_9 [[buffer(11)]], packed_float4 device* loads_9 [[buffer(12)]], packed_float4 device* frames_9 [[buffer(6)]], packed_float4 device* bodies_9 [[buffer(7)]], packed_float4 device* chunks_9 [[buffer(1)]], Record_natural_0 device* manifolds_9 [[buffer(10)]], packed_uint4 device* bonds_9 [[buffer(2)]], uint device* args_9 [[buffer(13)]], uint device* info_9 [[buffer(15)]], ScanParams_0 constant* scan_9 [[buffer(14)]], packed_float4 device* parts_9 [[buffer(3)]], packed_float4 device* colliders_9 [[buffer(8)]], packed_uint4 device* collider_info_9 [[buffer(9)]], packed_float4 device* view_chunks_9 [[buffer(17)]], ViewParams_0 constant* view_9 [[buffer(16)]], packed_float4 device* objects_9 [[buffer(18)]], uint device* shot_bodies_9 [[buffer(20)]], float device* lines_9 [[buffer(19)]], packed_float4 device* geometry_9 [[buffer(21)]], packed_float4 device* shots_9 [[buffer(22)]], packed_float4 device* lp_9 [[buffer(24)]], packed_float4 device* ext_10 [[buffer(23)]], packed_float4 device* engine_contacts_9 [[buffer(25)]], CrushParams_0 constant* crush_9 [[buffer(28)]], packed_float4 device* crush_rw_9 [[buffer(27)]], packed_float4 device* crush_tab_9 [[buffer(26)]], packed_float4 device* sw_9 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_103;
    (&kernelContext_103)->params_0 = params_9;
    (&kernelContext_103)->atom_0 = atom_9;
    (&kernelContext_103)->work_0 = work_9;
    (&kernelContext_103)->sort_0 = sort_9;
    (&kernelContext_103)->loads_0 = loads_9;
    (&kernelContext_103)->frames_0 = frames_9;
    (&kernelContext_103)->bodies_0 = bodies_9;
    (&kernelContext_103)->chunks_0 = chunks_9;
    (&kernelContext_103)->manifolds_0 = manifolds_9;
    (&kernelContext_103)->bonds_0 = bonds_9;
    (&kernelContext_103)->args_0 = args_9;
    (&kernelContext_103)->info_0 = info_9;
    (&kernelContext_103)->scan_0 = scan_9;
    (&kernelContext_103)->parts_0 = parts_9;
    (&kernelContext_103)->colliders_0 = colliders_9;
    (&kernelContext_103)->collider_info_0 = collider_info_9;
    (&kernelContext_103)->view_chunks_0 = view_chunks_9;
    (&kernelContext_103)->view_0 = view_9;
    (&kernelContext_103)->objects_0 = objects_9;
    (&kernelContext_103)->shot_bodies_0 = shot_bodies_9;
    (&kernelContext_103)->lines_0 = lines_9;
    (&kernelContext_103)->geometry_0 = geometry_9;
    (&kernelContext_103)->shots_0 = shots_9;
    (&kernelContext_103)->lp_0 = lp_9;
    (&kernelContext_103)->ext_0 = ext_10;
    (&kernelContext_103)->engine_contacts_0 = engine_contacts_9;
    (&kernelContext_103)->crush_0 = crush_9;
    (&kernelContext_103)->crush_rw_0 = crush_rw_9;
    (&kernelContext_103)->crush_tab_0 = crush_tab_9;
    (&kernelContext_103)->sw_0 = sw_9;
    threadgroup array<uint, int(1024)> g_scan_9;
    (&kernelContext_103)->g_scan_0 = &g_scan_9;
    threadgroup array<float, int(64)> g_il_best_9;
    (&kernelContext_103)->g_il_best_0 = &g_il_best_9;
    threadgroup array<float, int(256)> g_gi_x_9;
    (&kernelContext_103)->g_gi_x_0 = &g_gi_x_9;
    threadgroup array<float, int(256)> g_gi_m_9;
    (&kernelContext_103)->g_gi_m_0 = &g_gi_m_9;
    threadgroup array<uint, int(1280)> g_gi_lo_9;
    (&kernelContext_103)->g_gi_lo_0 = &g_gi_lo_9;
    threadgroup array<uint, int(1280)> g_gi_hi_9;
    (&kernelContext_103)->g_gi_hi_0 = &g_gi_hi_9;
    uint _S663 = a_counters_1(&kernelContext_103);
    uint _S664 = atomic_load_explicit((&kernelContext_103)->atom_0+_S663, memory_order_relaxed);
    bool run_0 = _S664 != 0U;
    atomic_store_explicit((&kernelContext_103)->atom_0+_S663, 0U, memory_order_relaxed);
    uint _S665 = _S663 + 5U;
    uint _S666 = frame_parity_0(&kernelContext_103);
    atomic_store_explicit((&kernelContext_103)->atom_0+(_S665 + _S666), 0U, memory_order_relaxed);
    if(run_0)
    {
        uint _S667 = atomic_fetch_add_explicit((&kernelContext_103)->atom_0+(_S663 + 4U), 1U, memory_order_relaxed);
    }
    uint _S668;
    if(run_0)
    {
        uint _S669 = groups_of_0((&kernelContext_103)->params_0->chunk_used_0, 64U);
        _S668 = _S669;
    }
    else
    {
        _S668 = 0U;
    }
    set_args_0(0U, _S668, &kernelContext_103);
    if(run_0)
    {
        uint _S670 = groups_of_0((&kernelContext_103)->params_0->bond_used_0, 64U);
        _S668 = _S670;
    }
    else
    {
        _S668 = 0U;
    }
    set_args_0(1U, _S668, &kernelContext_103);
    if(run_0)
    {
        uint _S671 = groups_of_0((&kernelContext_103)->params_0->body_count_0, 64U);
        _S668 = _S671;
    }
    else
    {
        _S668 = 0U;
    }
    set_args_0(2U, _S668, &kernelContext_103);
    if(run_0)
    {
        uint _S672 = groups_of_0((&kernelContext_103)->params_0->chunk_used_0, 1024U);
        _S668 = _S672;
    }
    else
    {
        _S668 = 0U;
    }
    set_args_0(3U, _S668, &kernelContext_103);
    if(run_0)
    {
        uint _S673 = groups_of_0((&kernelContext_103)->params_0->body_count_0, 1024U);
        _S668 = _S673;
    }
    else
    {
        _S668 = 0U;
    }
    set_args_0(4U, _S668, &kernelContext_103);
    int _S674;
    if(run_0)
    {
        _S674 = int(1);
    }
    else
    {
        _S674 = int(0);
    }
    set_args_0(5U, uint(_S674), &kernelContext_103);
    return;
}

uint a_parent_0()
{
    return 0U;
}

uint a_count_0(KernelContext_0 thread* kernelContext_104)
{
    return kernelContext_104->params_0->chunk_count_0;
}

uint a_anchor_0(KernelContext_0 thread* kernelContext_105)
{
    return 2U * kernelContext_105->params_0->chunk_count_0;
}

[[kernel]] void fr_uf_init(uint3 id_9 [[thread_position_in_grid]], FractureParams_0 constant* params_10 [[buffer(0)]], atomic<uint> device* atom_10 [[buffer(5)]], uint device* work_10 [[buffer(4)]], uint device* sort_10 [[buffer(11)]], packed_float4 device* loads_10 [[buffer(12)]], packed_float4 device* frames_10 [[buffer(6)]], packed_float4 device* bodies_10 [[buffer(7)]], packed_float4 device* chunks_10 [[buffer(1)]], Record_natural_0 device* manifolds_10 [[buffer(10)]], packed_uint4 device* bonds_10 [[buffer(2)]], uint device* args_10 [[buffer(13)]], uint device* info_10 [[buffer(15)]], ScanParams_0 constant* scan_10 [[buffer(14)]], packed_float4 device* parts_10 [[buffer(3)]], packed_float4 device* colliders_10 [[buffer(8)]], packed_uint4 device* collider_info_10 [[buffer(9)]], packed_float4 device* view_chunks_10 [[buffer(17)]], ViewParams_0 constant* view_10 [[buffer(16)]], packed_float4 device* objects_10 [[buffer(18)]], uint device* shot_bodies_10 [[buffer(20)]], float device* lines_10 [[buffer(19)]], packed_float4 device* geometry_10 [[buffer(21)]], packed_float4 device* shots_10 [[buffer(22)]], packed_float4 device* lp_10 [[buffer(24)]], packed_float4 device* ext_11 [[buffer(23)]], packed_float4 device* engine_contacts_10 [[buffer(25)]], CrushParams_0 constant* crush_10 [[buffer(28)]], packed_float4 device* crush_rw_10 [[buffer(27)]], packed_float4 device* crush_tab_10 [[buffer(26)]], packed_float4 device* sw_10 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_106;
    (&kernelContext_106)->params_0 = params_10;
    (&kernelContext_106)->atom_0 = atom_10;
    (&kernelContext_106)->work_0 = work_10;
    (&kernelContext_106)->sort_0 = sort_10;
    (&kernelContext_106)->loads_0 = loads_10;
    (&kernelContext_106)->frames_0 = frames_10;
    (&kernelContext_106)->bodies_0 = bodies_10;
    (&kernelContext_106)->chunks_0 = chunks_10;
    (&kernelContext_106)->manifolds_0 = manifolds_10;
    (&kernelContext_106)->bonds_0 = bonds_10;
    (&kernelContext_106)->args_0 = args_10;
    (&kernelContext_106)->info_0 = info_10;
    (&kernelContext_106)->scan_0 = scan_10;
    (&kernelContext_106)->parts_0 = parts_10;
    (&kernelContext_106)->colliders_0 = colliders_10;
    (&kernelContext_106)->collider_info_0 = collider_info_10;
    (&kernelContext_106)->view_chunks_0 = view_chunks_10;
    (&kernelContext_106)->view_0 = view_10;
    (&kernelContext_106)->objects_0 = objects_10;
    (&kernelContext_106)->shot_bodies_0 = shot_bodies_10;
    (&kernelContext_106)->lines_0 = lines_10;
    (&kernelContext_106)->geometry_0 = geometry_10;
    (&kernelContext_106)->shots_0 = shots_10;
    (&kernelContext_106)->lp_0 = lp_10;
    (&kernelContext_106)->ext_0 = ext_11;
    (&kernelContext_106)->engine_contacts_0 = engine_contacts_10;
    (&kernelContext_106)->crush_0 = crush_10;
    (&kernelContext_106)->crush_rw_0 = crush_rw_10;
    (&kernelContext_106)->crush_tab_0 = crush_tab_10;
    (&kernelContext_106)->sw_0 = sw_10;
    threadgroup array<uint, int(1024)> g_scan_10;
    (&kernelContext_106)->g_scan_0 = &g_scan_10;
    threadgroup array<float, int(64)> g_il_best_10;
    (&kernelContext_106)->g_il_best_0 = &g_il_best_10;
    threadgroup array<float, int(256)> g_gi_x_10;
    (&kernelContext_106)->g_gi_x_0 = &g_gi_x_10;
    threadgroup array<float, int(256)> g_gi_m_10;
    (&kernelContext_106)->g_gi_m_0 = &g_gi_m_10;
    threadgroup array<uint, int(1280)> g_gi_lo_10;
    (&kernelContext_106)->g_gi_lo_0 = &g_gi_lo_10;
    threadgroup array<uint, int(1280)> g_gi_hi_10;
    (&kernelContext_106)->g_gi_hi_0 = &g_gi_hi_10;
    uint c_7 = id_9.x;
    bool _S675 = live_0(c_7, &kernelContext_106);
    bool _S676;
    if(!_S675)
    {
        _S676 = true;
    }
    else
    {
        uint _S677 = body_of_0(c_7, &kernelContext_106);
        bool _S678 = dirty_0(_S677, &kernelContext_106);
        _S676 = !_S678;
    }
    if(_S676)
    {
        return;
    }
    atomic_store_explicit((&kernelContext_106)->atom_0+(a_parent_0() + c_7), c_7, memory_order_relaxed);
    uint _S679 = a_count_0(&kernelContext_106);
    atomic_store_explicit((&kernelContext_106)->atom_0+(_S679 + c_7), 0U, memory_order_relaxed);
    uint _S680 = a_anchor_0(&kernelContext_106);
    atomic_store_explicit((&kernelContext_106)->atom_0+(_S680 + c_7), 0U, memory_order_relaxed);
    uint w_3 = 0U;
    for(;;)
    {
        if(w_3 < 20U)
        {
        }
        else
        {
            break;
        }
        uint _S681 = a_sums_0(&kernelContext_106);
        atomic_store_explicit((&kernelContext_106)->atom_0+(_S681 + 20U * c_7 + w_3), 0U, memory_order_relaxed);
        w_3 = w_3 + 1U;
    }
    return;
}

[[kernel]] void fr_body_init(uint3 id_10 [[thread_position_in_grid]], FractureParams_0 constant* params_11 [[buffer(0)]], atomic<uint> device* atom_11 [[buffer(5)]], uint device* work_11 [[buffer(4)]], uint device* sort_11 [[buffer(11)]], packed_float4 device* loads_11 [[buffer(12)]], packed_float4 device* frames_11 [[buffer(6)]], packed_float4 device* bodies_11 [[buffer(7)]], packed_float4 device* chunks_11 [[buffer(1)]], Record_natural_0 device* manifolds_11 [[buffer(10)]], packed_uint4 device* bonds_11 [[buffer(2)]], uint device* args_11 [[buffer(13)]], uint device* info_11 [[buffer(15)]], ScanParams_0 constant* scan_11 [[buffer(14)]], packed_float4 device* parts_11 [[buffer(3)]], packed_float4 device* colliders_11 [[buffer(8)]], packed_uint4 device* collider_info_11 [[buffer(9)]], packed_float4 device* view_chunks_11 [[buffer(17)]], ViewParams_0 constant* view_11 [[buffer(16)]], packed_float4 device* objects_11 [[buffer(18)]], uint device* shot_bodies_11 [[buffer(20)]], float device* lines_11 [[buffer(19)]], packed_float4 device* geometry_11 [[buffer(21)]], packed_float4 device* shots_11 [[buffer(22)]], packed_float4 device* lp_11 [[buffer(24)]], packed_float4 device* ext_12 [[buffer(23)]], packed_float4 device* engine_contacts_11 [[buffer(25)]], CrushParams_0 constant* crush_11 [[buffer(28)]], packed_float4 device* crush_rw_11 [[buffer(27)]], packed_float4 device* crush_tab_11 [[buffer(26)]], packed_float4 device* sw_11 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_107;
    (&kernelContext_107)->params_0 = params_11;
    (&kernelContext_107)->atom_0 = atom_11;
    (&kernelContext_107)->work_0 = work_11;
    (&kernelContext_107)->sort_0 = sort_11;
    (&kernelContext_107)->loads_0 = loads_11;
    (&kernelContext_107)->frames_0 = frames_11;
    (&kernelContext_107)->bodies_0 = bodies_11;
    (&kernelContext_107)->chunks_0 = chunks_11;
    (&kernelContext_107)->manifolds_0 = manifolds_11;
    (&kernelContext_107)->bonds_0 = bonds_11;
    (&kernelContext_107)->args_0 = args_11;
    (&kernelContext_107)->info_0 = info_11;
    (&kernelContext_107)->scan_0 = scan_11;
    (&kernelContext_107)->parts_0 = parts_11;
    (&kernelContext_107)->colliders_0 = colliders_11;
    (&kernelContext_107)->collider_info_0 = collider_info_11;
    (&kernelContext_107)->view_chunks_0 = view_chunks_11;
    (&kernelContext_107)->view_0 = view_11;
    (&kernelContext_107)->objects_0 = objects_11;
    (&kernelContext_107)->shot_bodies_0 = shot_bodies_11;
    (&kernelContext_107)->lines_0 = lines_11;
    (&kernelContext_107)->geometry_0 = geometry_11;
    (&kernelContext_107)->shots_0 = shots_11;
    (&kernelContext_107)->lp_0 = lp_11;
    (&kernelContext_107)->ext_0 = ext_12;
    (&kernelContext_107)->engine_contacts_0 = engine_contacts_11;
    (&kernelContext_107)->crush_0 = crush_11;
    (&kernelContext_107)->crush_rw_0 = crush_rw_11;
    (&kernelContext_107)->crush_tab_0 = crush_tab_11;
    (&kernelContext_107)->sw_0 = sw_11;
    threadgroup array<uint, int(1024)> g_scan_11;
    (&kernelContext_107)->g_scan_0 = &g_scan_11;
    threadgroup array<float, int(64)> g_il_best_11;
    (&kernelContext_107)->g_il_best_0 = &g_il_best_11;
    threadgroup array<float, int(256)> g_gi_x_11;
    (&kernelContext_107)->g_gi_x_0 = &g_gi_x_11;
    threadgroup array<float, int(256)> g_gi_m_11;
    (&kernelContext_107)->g_gi_m_0 = &g_gi_m_11;
    threadgroup array<uint, int(1280)> g_gi_lo_11;
    (&kernelContext_107)->g_gi_lo_0 = &g_gi_lo_11;
    threadgroup array<uint, int(1280)> g_gi_hi_11;
    (&kernelContext_107)->g_gi_hi_0 = &g_gi_hi_11;
    uint s_7 = id_10.x;
    bool _S682;
    if(s_7 >= (params_11->body_count_0))
    {
        _S682 = true;
    }
    else
    {
        bool _S683 = dirty_0(s_7, &kernelContext_107);
        _S682 = !_S683;
    }
    if(_S682)
    {
        return;
    }
    uint _S684 = a_best_count_0(&kernelContext_107);
    atomic_store_explicit((&kernelContext_107)->atom_0+(_S684 + s_7), 0U, memory_order_relaxed);
    uint _S685 = a_best_root_0(&kernelContext_107);
    atomic_store_explicit((&kernelContext_107)->atom_0+(_S685 + s_7), 4294967295U, memory_order_relaxed);
    return;
}

uint find_0(uint x_4, KernelContext_0 thread* kernelContext_108)
{
    uint _S686 = a_parent_0();
    uint _S687 = atomic_load_explicit(kernelContext_108->atom_0+(_S686 + x_4), memory_order_relaxed);
    uint p_11 = _S687;
    uint _S688 = x_4;
    uint guard_0 = 0U;
    for(;;)
    {
        bool _S689;
        if(guard_0 < 1048576U)
        {
            _S689 = p_11 != _S688;
        }
        else
        {
            _S689 = false;
        }
        if(_S689)
        {
        }
        else
        {
            break;
        }
        uint gp_0 = atomic_load_explicit(kernelContext_108->atom_0+(_S686 + p_11), memory_order_relaxed);
        if(gp_0 != p_11)
        {
            uint _S690;
            {
            uint _metal_cas_comparand = p_11;
            atomic_compare_exchange_weak_explicit(kernelContext_108->atom_0+(_S686 + _S688), &_metal_cas_comparand, gp_0, memory_order_relaxed, memory_order_relaxed);
            _S690 = _metal_cas_comparand;
            }
        }
        uint _S691 = guard_0 + 1U;
        _S688 = p_11;
        p_11 = gp_0;
        guard_0 = _S691;
    }
    if(p_11 != _S688)
    {
        uint _S692 = a_counters_1(kernelContext_108);
        uint _S693 = atomic_fetch_or_explicit(kernelContext_108->atom_0+(_S692 + 3U), 4U, memory_order_relaxed);
    }
    return _S688;
}

[[kernel]] void fr_uf_union(uint3 id_11 [[thread_position_in_grid]], FractureParams_0 constant* params_12 [[buffer(0)]], atomic<uint> device* atom_12 [[buffer(5)]], uint device* work_12 [[buffer(4)]], uint device* sort_12 [[buffer(11)]], packed_float4 device* loads_12 [[buffer(12)]], packed_float4 device* frames_12 [[buffer(6)]], packed_float4 device* bodies_12 [[buffer(7)]], packed_float4 device* chunks_12 [[buffer(1)]], Record_natural_0 device* manifolds_12 [[buffer(10)]], packed_uint4 device* bonds_12 [[buffer(2)]], uint device* args_12 [[buffer(13)]], uint device* info_12 [[buffer(15)]], ScanParams_0 constant* scan_12 [[buffer(14)]], packed_float4 device* parts_12 [[buffer(3)]], packed_float4 device* colliders_12 [[buffer(8)]], packed_uint4 device* collider_info_12 [[buffer(9)]], packed_float4 device* view_chunks_12 [[buffer(17)]], ViewParams_0 constant* view_12 [[buffer(16)]], packed_float4 device* objects_12 [[buffer(18)]], uint device* shot_bodies_12 [[buffer(20)]], float device* lines_12 [[buffer(19)]], packed_float4 device* geometry_12 [[buffer(21)]], packed_float4 device* shots_12 [[buffer(22)]], packed_float4 device* lp_12 [[buffer(24)]], packed_float4 device* ext_13 [[buffer(23)]], packed_float4 device* engine_contacts_12 [[buffer(25)]], CrushParams_0 constant* crush_12 [[buffer(28)]], packed_float4 device* crush_rw_12 [[buffer(27)]], packed_float4 device* crush_tab_12 [[buffer(26)]], packed_float4 device* sw_12 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_109;
    (&kernelContext_109)->params_0 = params_12;
    (&kernelContext_109)->atom_0 = atom_12;
    (&kernelContext_109)->work_0 = work_12;
    (&kernelContext_109)->sort_0 = sort_12;
    (&kernelContext_109)->loads_0 = loads_12;
    (&kernelContext_109)->frames_0 = frames_12;
    (&kernelContext_109)->bodies_0 = bodies_12;
    (&kernelContext_109)->chunks_0 = chunks_12;
    (&kernelContext_109)->manifolds_0 = manifolds_12;
    (&kernelContext_109)->bonds_0 = bonds_12;
    (&kernelContext_109)->args_0 = args_12;
    (&kernelContext_109)->info_0 = info_12;
    (&kernelContext_109)->scan_0 = scan_12;
    (&kernelContext_109)->parts_0 = parts_12;
    (&kernelContext_109)->colliders_0 = colliders_12;
    (&kernelContext_109)->collider_info_0 = collider_info_12;
    (&kernelContext_109)->view_chunks_0 = view_chunks_12;
    (&kernelContext_109)->view_0 = view_12;
    (&kernelContext_109)->objects_0 = objects_12;
    (&kernelContext_109)->shot_bodies_0 = shot_bodies_12;
    (&kernelContext_109)->lines_0 = lines_12;
    (&kernelContext_109)->geometry_0 = geometry_12;
    (&kernelContext_109)->shots_0 = shots_12;
    (&kernelContext_109)->lp_0 = lp_12;
    (&kernelContext_109)->ext_0 = ext_13;
    (&kernelContext_109)->engine_contacts_0 = engine_contacts_12;
    (&kernelContext_109)->crush_0 = crush_12;
    (&kernelContext_109)->crush_rw_0 = crush_rw_12;
    (&kernelContext_109)->crush_tab_0 = crush_tab_12;
    (&kernelContext_109)->sw_0 = sw_12;
    threadgroup array<uint, int(1024)> g_scan_12;
    (&kernelContext_109)->g_scan_0 = &g_scan_12;
    threadgroup array<float, int(64)> g_il_best_12;
    (&kernelContext_109)->g_il_best_0 = &g_il_best_12;
    threadgroup array<float, int(256)> g_gi_x_12;
    (&kernelContext_109)->g_gi_x_0 = &g_gi_x_12;
    threadgroup array<float, int(256)> g_gi_m_12;
    (&kernelContext_109)->g_gi_m_0 = &g_gi_m_12;
    threadgroup array<uint, int(1280)> g_gi_lo_12;
    (&kernelContext_109)->g_gi_lo_0 = &g_gi_lo_12;
    threadgroup array<uint, int(1280)> g_gi_hi_12;
    (&kernelContext_109)->g_gi_hi_0 = &g_gi_hi_12;
    uint i_10 = id_11.x;
    bool _S694;
    if(i_10 >= (params_12->bond_used_0))
    {
        _S694 = true;
    }
    else
    {
        uint _S695 = w_alive_0(&kernelContext_109);
        _S694 = (*((&kernelContext_109)->work_0+(_S695 + i_10))) == 0U;
    }
    if(_S694)
    {
        return;
    }
    uint4 _S696 = uint4(*((&kernelContext_109)->bonds_0+i_10)) ;
    uint _S697 = _S696.x;
    uint _S698 = body_of_0(_S697, &kernelContext_109);
    bool _S699 = dirty_0(_S698, &kernelContext_109);
    if(!_S699)
    {
        return;
    }
    uint _S700 = _S696.y;
    uint a_6 = _S697;
    uint b_36 = _S700;
    uint guard_1 = 0U;
    for(;;)
    {
        if(guard_1 < 4096U)
        {
        }
        else
        {
            break;
        }
        uint _S701 = find_0(a_6, &kernelContext_109);
        uint _S702 = find_0(b_36, &kernelContext_109);
        if(_S701 == _S702)
        {
            return;
        }
        uint _S703 = max(_S701, _S702);
        uint _S704 = min(_S701, _S702);
        uint was_0;
        {
        uint _metal_cas_comparand = _S703;
        atomic_compare_exchange_weak_explicit((&kernelContext_109)->atom_0+(a_parent_0() + _S703), &_metal_cas_comparand, _S704, memory_order_relaxed, memory_order_relaxed);
        was_0 = _metal_cas_comparand;
        }
        if(was_0 == _S703)
        {
            return;
        }
        uint _S705 = guard_1 + 1U;
        a_6 = _S703;
        b_36 = _S704;
        guard_1 = _S705;
    }
    uint _S706 = a_counters_1(&kernelContext_109);
    uint _S707 = atomic_fetch_or_explicit((&kernelContext_109)->atom_0+(_S706 + 3U), 4U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_uf_flatten(uint3 id_12 [[thread_position_in_grid]], FractureParams_0 constant* params_13 [[buffer(0)]], atomic<uint> device* atom_13 [[buffer(5)]], uint device* work_13 [[buffer(4)]], uint device* sort_13 [[buffer(11)]], packed_float4 device* loads_13 [[buffer(12)]], packed_float4 device* frames_13 [[buffer(6)]], packed_float4 device* bodies_13 [[buffer(7)]], packed_float4 device* chunks_13 [[buffer(1)]], Record_natural_0 device* manifolds_13 [[buffer(10)]], packed_uint4 device* bonds_13 [[buffer(2)]], uint device* args_13 [[buffer(13)]], uint device* info_13 [[buffer(15)]], ScanParams_0 constant* scan_13 [[buffer(14)]], packed_float4 device* parts_13 [[buffer(3)]], packed_float4 device* colliders_13 [[buffer(8)]], packed_uint4 device* collider_info_13 [[buffer(9)]], packed_float4 device* view_chunks_13 [[buffer(17)]], ViewParams_0 constant* view_13 [[buffer(16)]], packed_float4 device* objects_13 [[buffer(18)]], uint device* shot_bodies_13 [[buffer(20)]], float device* lines_13 [[buffer(19)]], packed_float4 device* geometry_13 [[buffer(21)]], packed_float4 device* shots_13 [[buffer(22)]], packed_float4 device* lp_13 [[buffer(24)]], packed_float4 device* ext_14 [[buffer(23)]], packed_float4 device* engine_contacts_13 [[buffer(25)]], CrushParams_0 constant* crush_13 [[buffer(28)]], packed_float4 device* crush_rw_13 [[buffer(27)]], packed_float4 device* crush_tab_13 [[buffer(26)]], packed_float4 device* sw_13 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_110;
    (&kernelContext_110)->params_0 = params_13;
    (&kernelContext_110)->atom_0 = atom_13;
    (&kernelContext_110)->work_0 = work_13;
    (&kernelContext_110)->sort_0 = sort_13;
    (&kernelContext_110)->loads_0 = loads_13;
    (&kernelContext_110)->frames_0 = frames_13;
    (&kernelContext_110)->bodies_0 = bodies_13;
    (&kernelContext_110)->chunks_0 = chunks_13;
    (&kernelContext_110)->manifolds_0 = manifolds_13;
    (&kernelContext_110)->bonds_0 = bonds_13;
    (&kernelContext_110)->args_0 = args_13;
    (&kernelContext_110)->info_0 = info_13;
    (&kernelContext_110)->scan_0 = scan_13;
    (&kernelContext_110)->parts_0 = parts_13;
    (&kernelContext_110)->colliders_0 = colliders_13;
    (&kernelContext_110)->collider_info_0 = collider_info_13;
    (&kernelContext_110)->view_chunks_0 = view_chunks_13;
    (&kernelContext_110)->view_0 = view_13;
    (&kernelContext_110)->objects_0 = objects_13;
    (&kernelContext_110)->shot_bodies_0 = shot_bodies_13;
    (&kernelContext_110)->lines_0 = lines_13;
    (&kernelContext_110)->geometry_0 = geometry_13;
    (&kernelContext_110)->shots_0 = shots_13;
    (&kernelContext_110)->lp_0 = lp_13;
    (&kernelContext_110)->ext_0 = ext_14;
    (&kernelContext_110)->engine_contacts_0 = engine_contacts_13;
    (&kernelContext_110)->crush_0 = crush_13;
    (&kernelContext_110)->crush_rw_0 = crush_rw_13;
    (&kernelContext_110)->crush_tab_0 = crush_tab_13;
    (&kernelContext_110)->sw_0 = sw_13;
    threadgroup array<uint, int(1024)> g_scan_13;
    (&kernelContext_110)->g_scan_0 = &g_scan_13;
    threadgroup array<float, int(64)> g_il_best_13;
    (&kernelContext_110)->g_il_best_0 = &g_il_best_13;
    threadgroup array<float, int(256)> g_gi_x_13;
    (&kernelContext_110)->g_gi_x_0 = &g_gi_x_13;
    threadgroup array<float, int(256)> g_gi_m_13;
    (&kernelContext_110)->g_gi_m_0 = &g_gi_m_13;
    threadgroup array<uint, int(1280)> g_gi_lo_13;
    (&kernelContext_110)->g_gi_lo_0 = &g_gi_lo_13;
    threadgroup array<uint, int(1280)> g_gi_hi_13;
    (&kernelContext_110)->g_gi_hi_0 = &g_gi_hi_13;
    uint c_8 = id_12.x;
    bool _S708 = live_0(c_8, &kernelContext_110);
    bool _S709;
    if(!_S708)
    {
        _S709 = true;
    }
    else
    {
        uint _S710 = body_of_0(c_8, &kernelContext_110);
        bool _S711 = dirty_0(_S710, &kernelContext_110);
        _S709 = !_S711;
    }
    if(_S709)
    {
        return;
    }
    uint _S712 = find_0(c_8, &kernelContext_110);
    uint _S713 = w_label_0(&kernelContext_110);
    *((&kernelContext_110)->work_0+(_S713 + c_8)) = _S712;
    uint _S714 = a_count_0(&kernelContext_110);
    uint _S715 = atomic_fetch_add_explicit((&kernelContext_110)->atom_0+(_S714 + _S712), 1U, memory_order_relaxed);
    if(((&kernelContext_110)->info_0[c_8] & 1U) != 0U)
    {
        uint _S716 = a_anchor_0(&kernelContext_110);
        uint _S717 = atomic_fetch_or_explicit((&kernelContext_110)->atom_0+(_S716 + _S712), 1U, memory_order_relaxed);
    }
    uint _S718 = 4U * c_8;
    float4 _S719 = float4(*((&kernelContext_110)->chunks_0+_S718)) ;
    float4 _S720 = float4(*((&kernelContext_110)->chunks_0+(_S718 + 1U))) ;
    float4 _S721 = float4(*((&kernelContext_110)->chunks_0+(_S718 + 2U))) ;
    float m_2 = _S719.w;
    float3 d_19 = _S719.xyz - (float4(*((&kernelContext_110)->chunks_0+4U * _S712)) ).xyz;
    float dd_0 = dot(d_19, d_19);
    uint _S722 = a_sums_0(&kernelContext_110);
    uint at_9 = _S722 + 20U * _S712;
    add64_0(at_9, m_2, (&kernelContext_110)->params_0->scale_m_0, &kernelContext_110);
    float _S723 = d_19.x;
    float _S724 = m_2 * _S723;
    add64_0(at_9 + 2U, _S724, (&kernelContext_110)->params_0->scale_s_0, &kernelContext_110);
    float _S725 = d_19.y;
    float _S726 = m_2 * _S725;
    add64_0(at_9 + 4U, _S726, (&kernelContext_110)->params_0->scale_s_0, &kernelContext_110);
    float _S727 = d_19.z;
    add64_0(at_9 + 6U, m_2 * _S727, (&kernelContext_110)->params_0->scale_s_0, &kernelContext_110);
    add64_0(at_9 + 8U, _S720.x + m_2 * (dd_0 - _S723 * _S723), (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 10U, _S720.y + m_2 * (dd_0 - _S725 * _S725), (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 12U, _S720.z + m_2 * (dd_0 - _S727 * _S727), (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 14U, _S720.w - _S724 * _S725, (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 16U, _S721.x - _S724 * _S727, (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    add64_0(at_9 + 18U, _S721.y - _S726 * _S727, (&kernelContext_110)->params_0->scale_j_0, &kernelContext_110);
    return;
}

bool is_root_0(uint c_9, KernelContext_0 thread* kernelContext_111)
{
    bool _S728 = live_0(c_9, kernelContext_111);
    bool _S729;
    if(_S728)
    {
        uint _S730 = body_of_0(c_9, kernelContext_111);
        bool _S731 = dirty_0(_S730, kernelContext_111);
        _S729 = _S731;
    }
    else
    {
        _S729 = false;
    }
    if(_S729)
    {
        uint _S732 = w_label_0(kernelContext_111);
        _S729 = (*(kernelContext_111->work_0+(_S732 + c_9))) == c_9;
    }
    else
    {
        _S729 = false;
    }
    return _S729;
}

[[kernel]] void fr_best_count(uint3 id_13 [[thread_position_in_grid]], FractureParams_0 constant* params_14 [[buffer(0)]], atomic<uint> device* atom_14 [[buffer(5)]], uint device* work_14 [[buffer(4)]], uint device* sort_14 [[buffer(11)]], packed_float4 device* loads_14 [[buffer(12)]], packed_float4 device* frames_14 [[buffer(6)]], packed_float4 device* bodies_14 [[buffer(7)]], packed_float4 device* chunks_14 [[buffer(1)]], Record_natural_0 device* manifolds_14 [[buffer(10)]], packed_uint4 device* bonds_14 [[buffer(2)]], uint device* args_14 [[buffer(13)]], uint device* info_14 [[buffer(15)]], ScanParams_0 constant* scan_14 [[buffer(14)]], packed_float4 device* parts_14 [[buffer(3)]], packed_float4 device* colliders_14 [[buffer(8)]], packed_uint4 device* collider_info_14 [[buffer(9)]], packed_float4 device* view_chunks_14 [[buffer(17)]], ViewParams_0 constant* view_14 [[buffer(16)]], packed_float4 device* objects_14 [[buffer(18)]], uint device* shot_bodies_14 [[buffer(20)]], float device* lines_14 [[buffer(19)]], packed_float4 device* geometry_14 [[buffer(21)]], packed_float4 device* shots_14 [[buffer(22)]], packed_float4 device* lp_14 [[buffer(24)]], packed_float4 device* ext_15 [[buffer(23)]], packed_float4 device* engine_contacts_14 [[buffer(25)]], CrushParams_0 constant* crush_14 [[buffer(28)]], packed_float4 device* crush_rw_14 [[buffer(27)]], packed_float4 device* crush_tab_14 [[buffer(26)]], packed_float4 device* sw_14 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_112;
    (&kernelContext_112)->params_0 = params_14;
    (&kernelContext_112)->atom_0 = atom_14;
    (&kernelContext_112)->work_0 = work_14;
    (&kernelContext_112)->sort_0 = sort_14;
    (&kernelContext_112)->loads_0 = loads_14;
    (&kernelContext_112)->frames_0 = frames_14;
    (&kernelContext_112)->bodies_0 = bodies_14;
    (&kernelContext_112)->chunks_0 = chunks_14;
    (&kernelContext_112)->manifolds_0 = manifolds_14;
    (&kernelContext_112)->bonds_0 = bonds_14;
    (&kernelContext_112)->args_0 = args_14;
    (&kernelContext_112)->info_0 = info_14;
    (&kernelContext_112)->scan_0 = scan_14;
    (&kernelContext_112)->parts_0 = parts_14;
    (&kernelContext_112)->colliders_0 = colliders_14;
    (&kernelContext_112)->collider_info_0 = collider_info_14;
    (&kernelContext_112)->view_chunks_0 = view_chunks_14;
    (&kernelContext_112)->view_0 = view_14;
    (&kernelContext_112)->objects_0 = objects_14;
    (&kernelContext_112)->shot_bodies_0 = shot_bodies_14;
    (&kernelContext_112)->lines_0 = lines_14;
    (&kernelContext_112)->geometry_0 = geometry_14;
    (&kernelContext_112)->shots_0 = shots_14;
    (&kernelContext_112)->lp_0 = lp_14;
    (&kernelContext_112)->ext_0 = ext_15;
    (&kernelContext_112)->engine_contacts_0 = engine_contacts_14;
    (&kernelContext_112)->crush_0 = crush_14;
    (&kernelContext_112)->crush_rw_0 = crush_rw_14;
    (&kernelContext_112)->crush_tab_0 = crush_tab_14;
    (&kernelContext_112)->sw_0 = sw_14;
    threadgroup array<uint, int(1024)> g_scan_14;
    (&kernelContext_112)->g_scan_0 = &g_scan_14;
    threadgroup array<float, int(64)> g_il_best_14;
    (&kernelContext_112)->g_il_best_0 = &g_il_best_14;
    threadgroup array<float, int(256)> g_gi_x_14;
    (&kernelContext_112)->g_gi_x_0 = &g_gi_x_14;
    threadgroup array<float, int(256)> g_gi_m_14;
    (&kernelContext_112)->g_gi_m_0 = &g_gi_m_14;
    threadgroup array<uint, int(1280)> g_gi_lo_14;
    (&kernelContext_112)->g_gi_lo_0 = &g_gi_lo_14;
    threadgroup array<uint, int(1280)> g_gi_hi_14;
    (&kernelContext_112)->g_gi_hi_0 = &g_gi_hi_14;
    uint c_10 = id_13.x;
    bool _S733 = is_root_0(c_10, &kernelContext_112);
    if(!_S733)
    {
        return;
    }
    uint _S734 = a_best_count_0(&kernelContext_112);
    uint _S735 = body_of_0(c_10, &kernelContext_112);
    atomic<uint> device* _S736 = (&kernelContext_112)->atom_0+(_S734 + _S735);
    uint _S737 = a_count_0(&kernelContext_112);
    uint _S738 = atomic_load_explicit((&kernelContext_112)->atom_0+(_S737 + c_10), memory_order_relaxed);
    uint _S739 = atomic_fetch_max_explicit(_S736, _S738, memory_order_relaxed);
    return;
}

[[kernel]] void fr_best_root(uint3 id_14 [[thread_position_in_grid]], FractureParams_0 constant* params_15 [[buffer(0)]], atomic<uint> device* atom_15 [[buffer(5)]], uint device* work_15 [[buffer(4)]], uint device* sort_15 [[buffer(11)]], packed_float4 device* loads_15 [[buffer(12)]], packed_float4 device* frames_15 [[buffer(6)]], packed_float4 device* bodies_15 [[buffer(7)]], packed_float4 device* chunks_15 [[buffer(1)]], Record_natural_0 device* manifolds_15 [[buffer(10)]], packed_uint4 device* bonds_15 [[buffer(2)]], uint device* args_15 [[buffer(13)]], uint device* info_15 [[buffer(15)]], ScanParams_0 constant* scan_15 [[buffer(14)]], packed_float4 device* parts_15 [[buffer(3)]], packed_float4 device* colliders_15 [[buffer(8)]], packed_uint4 device* collider_info_15 [[buffer(9)]], packed_float4 device* view_chunks_15 [[buffer(17)]], ViewParams_0 constant* view_15 [[buffer(16)]], packed_float4 device* objects_15 [[buffer(18)]], uint device* shot_bodies_15 [[buffer(20)]], float device* lines_15 [[buffer(19)]], packed_float4 device* geometry_15 [[buffer(21)]], packed_float4 device* shots_15 [[buffer(22)]], packed_float4 device* lp_15 [[buffer(24)]], packed_float4 device* ext_16 [[buffer(23)]], packed_float4 device* engine_contacts_15 [[buffer(25)]], CrushParams_0 constant* crush_15 [[buffer(28)]], packed_float4 device* crush_rw_15 [[buffer(27)]], packed_float4 device* crush_tab_15 [[buffer(26)]], packed_float4 device* sw_15 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_113;
    (&kernelContext_113)->params_0 = params_15;
    (&kernelContext_113)->atom_0 = atom_15;
    (&kernelContext_113)->work_0 = work_15;
    (&kernelContext_113)->sort_0 = sort_15;
    (&kernelContext_113)->loads_0 = loads_15;
    (&kernelContext_113)->frames_0 = frames_15;
    (&kernelContext_113)->bodies_0 = bodies_15;
    (&kernelContext_113)->chunks_0 = chunks_15;
    (&kernelContext_113)->manifolds_0 = manifolds_15;
    (&kernelContext_113)->bonds_0 = bonds_15;
    (&kernelContext_113)->args_0 = args_15;
    (&kernelContext_113)->info_0 = info_15;
    (&kernelContext_113)->scan_0 = scan_15;
    (&kernelContext_113)->parts_0 = parts_15;
    (&kernelContext_113)->colliders_0 = colliders_15;
    (&kernelContext_113)->collider_info_0 = collider_info_15;
    (&kernelContext_113)->view_chunks_0 = view_chunks_15;
    (&kernelContext_113)->view_0 = view_15;
    (&kernelContext_113)->objects_0 = objects_15;
    (&kernelContext_113)->shot_bodies_0 = shot_bodies_15;
    (&kernelContext_113)->lines_0 = lines_15;
    (&kernelContext_113)->geometry_0 = geometry_15;
    (&kernelContext_113)->shots_0 = shots_15;
    (&kernelContext_113)->lp_0 = lp_15;
    (&kernelContext_113)->ext_0 = ext_16;
    (&kernelContext_113)->engine_contacts_0 = engine_contacts_15;
    (&kernelContext_113)->crush_0 = crush_15;
    (&kernelContext_113)->crush_rw_0 = crush_rw_15;
    (&kernelContext_113)->crush_tab_0 = crush_tab_15;
    (&kernelContext_113)->sw_0 = sw_15;
    threadgroup array<uint, int(1024)> g_scan_15;
    (&kernelContext_113)->g_scan_0 = &g_scan_15;
    threadgroup array<float, int(64)> g_il_best_15;
    (&kernelContext_113)->g_il_best_0 = &g_il_best_15;
    threadgroup array<float, int(256)> g_gi_x_15;
    (&kernelContext_113)->g_gi_x_0 = &g_gi_x_15;
    threadgroup array<float, int(256)> g_gi_m_15;
    (&kernelContext_113)->g_gi_m_0 = &g_gi_m_15;
    threadgroup array<uint, int(1280)> g_gi_lo_15;
    (&kernelContext_113)->g_gi_lo_0 = &g_gi_lo_15;
    threadgroup array<uint, int(1280)> g_gi_hi_15;
    (&kernelContext_113)->g_gi_hi_0 = &g_gi_hi_15;
    uint c_11 = id_14.x;
    bool _S740 = is_root_0(c_11, &kernelContext_113);
    if(!_S740)
    {
        return;
    }
    uint _S741 = body_of_0(c_11, &kernelContext_113);
    uint _S742 = a_count_0(&kernelContext_113);
    uint _S743 = atomic_load_explicit((&kernelContext_113)->atom_0+(_S742 + c_11), memory_order_relaxed);
    uint _S744 = a_best_count_0(&kernelContext_113);
    uint _S745 = atomic_load_explicit((&kernelContext_113)->atom_0+(_S744 + _S741), memory_order_relaxed);
    if(_S743 == _S745)
    {
        uint _S746 = a_best_root_0(&kernelContext_113);
        uint _S747 = atomic_fetch_min_explicit((&kernelContext_113)->atom_0+(_S746 + _S741), c_11, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_mark(uint3 id_15 [[thread_position_in_grid]], FractureParams_0 constant* params_16 [[buffer(0)]], atomic<uint> device* atom_16 [[buffer(5)]], uint device* work_16 [[buffer(4)]], uint device* sort_16 [[buffer(11)]], packed_float4 device* loads_16 [[buffer(12)]], packed_float4 device* frames_16 [[buffer(6)]], packed_float4 device* bodies_16 [[buffer(7)]], packed_float4 device* chunks_16 [[buffer(1)]], Record_natural_0 device* manifolds_16 [[buffer(10)]], packed_uint4 device* bonds_16 [[buffer(2)]], uint device* args_16 [[buffer(13)]], uint device* info_16 [[buffer(15)]], ScanParams_0 constant* scan_16 [[buffer(14)]], packed_float4 device* parts_16 [[buffer(3)]], packed_float4 device* colliders_16 [[buffer(8)]], packed_uint4 device* collider_info_16 [[buffer(9)]], packed_float4 device* view_chunks_16 [[buffer(17)]], ViewParams_0 constant* view_16 [[buffer(16)]], packed_float4 device* objects_16 [[buffer(18)]], uint device* shot_bodies_16 [[buffer(20)]], float device* lines_16 [[buffer(19)]], packed_float4 device* geometry_16 [[buffer(21)]], packed_float4 device* shots_16 [[buffer(22)]], packed_float4 device* lp_16 [[buffer(24)]], packed_float4 device* ext_17 [[buffer(23)]], packed_float4 device* engine_contacts_16 [[buffer(25)]], CrushParams_0 constant* crush_16 [[buffer(28)]], packed_float4 device* crush_rw_16 [[buffer(27)]], packed_float4 device* crush_tab_16 [[buffer(26)]], packed_float4 device* sw_16 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_114;
    (&kernelContext_114)->params_0 = params_16;
    (&kernelContext_114)->atom_0 = atom_16;
    (&kernelContext_114)->work_0 = work_16;
    (&kernelContext_114)->sort_0 = sort_16;
    (&kernelContext_114)->loads_0 = loads_16;
    (&kernelContext_114)->frames_0 = frames_16;
    (&kernelContext_114)->bodies_0 = bodies_16;
    (&kernelContext_114)->chunks_0 = chunks_16;
    (&kernelContext_114)->manifolds_0 = manifolds_16;
    (&kernelContext_114)->bonds_0 = bonds_16;
    (&kernelContext_114)->args_0 = args_16;
    (&kernelContext_114)->info_0 = info_16;
    (&kernelContext_114)->scan_0 = scan_16;
    (&kernelContext_114)->parts_0 = parts_16;
    (&kernelContext_114)->colliders_0 = colliders_16;
    (&kernelContext_114)->collider_info_0 = collider_info_16;
    (&kernelContext_114)->view_chunks_0 = view_chunks_16;
    (&kernelContext_114)->view_0 = view_16;
    (&kernelContext_114)->objects_0 = objects_16;
    (&kernelContext_114)->shot_bodies_0 = shot_bodies_16;
    (&kernelContext_114)->lines_0 = lines_16;
    (&kernelContext_114)->geometry_0 = geometry_16;
    (&kernelContext_114)->shots_0 = shots_16;
    (&kernelContext_114)->lp_0 = lp_16;
    (&kernelContext_114)->ext_0 = ext_17;
    (&kernelContext_114)->engine_contacts_0 = engine_contacts_16;
    (&kernelContext_114)->crush_0 = crush_16;
    (&kernelContext_114)->crush_rw_0 = crush_rw_16;
    (&kernelContext_114)->crush_tab_0 = crush_tab_16;
    (&kernelContext_114)->sw_0 = sw_16;
    threadgroup array<uint, int(1024)> g_scan_16;
    (&kernelContext_114)->g_scan_0 = &g_scan_16;
    threadgroup array<float, int(64)> g_il_best_16;
    (&kernelContext_114)->g_il_best_0 = &g_il_best_16;
    threadgroup array<float, int(256)> g_gi_x_16;
    (&kernelContext_114)->g_gi_x_0 = &g_gi_x_16;
    threadgroup array<float, int(256)> g_gi_m_16;
    (&kernelContext_114)->g_gi_m_0 = &g_gi_m_16;
    threadgroup array<uint, int(1280)> g_gi_lo_16;
    (&kernelContext_114)->g_gi_lo_0 = &g_gi_lo_16;
    threadgroup array<uint, int(1280)> g_gi_hi_16;
    (&kernelContext_114)->g_gi_hi_0 = &g_gi_hi_16;
    uint c_12 = id_15.x;
    if(c_12 >= (params_16->chunk_used_0))
    {
        return;
    }
    uint _S748 = w_new_0(&kernelContext_114);
    uint device* _S749 = (&kernelContext_114)->work_0+(_S748 + c_12);
    bool _S750 = is_root_0(c_12, &kernelContext_114);
    bool _S751;
    if(_S750)
    {
        uint _S752 = a_best_root_0(&kernelContext_114);
        uint _S753 = body_of_0(c_12, &kernelContext_114);
        uint _S754 = atomic_load_explicit((&kernelContext_114)->atom_0+(_S752 + _S753), memory_order_relaxed);
        _S751 = _S754 != c_12;
    }
    else
    {
        _S751 = false;
    }
    uint _S755;
    if(_S751)
    {
        _S755 = 1U;
    }
    else
    {
        _S755 = 0U;
    }
    *_S749 = _S755;
    return;
}

[[kernel]] void fr_scan_blocks(uint3 group_0 [[threadgroup_position_in_grid]], uint3 thread_2 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_17 [[buffer(0)]], atomic<uint> device* atom_17 [[buffer(5)]], uint device* work_17 [[buffer(4)]], uint device* sort_17 [[buffer(11)]], packed_float4 device* loads_17 [[buffer(12)]], packed_float4 device* frames_17 [[buffer(6)]], packed_float4 device* bodies_17 [[buffer(7)]], packed_float4 device* chunks_17 [[buffer(1)]], Record_natural_0 device* manifolds_17 [[buffer(10)]], packed_uint4 device* bonds_17 [[buffer(2)]], uint device* args_17 [[buffer(13)]], uint device* info_17 [[buffer(15)]], ScanParams_0 constant* scan_17 [[buffer(14)]], packed_float4 device* parts_17 [[buffer(3)]], packed_float4 device* colliders_17 [[buffer(8)]], packed_uint4 device* collider_info_17 [[buffer(9)]], packed_float4 device* view_chunks_17 [[buffer(17)]], ViewParams_0 constant* view_17 [[buffer(16)]], packed_float4 device* objects_17 [[buffer(18)]], uint device* shot_bodies_17 [[buffer(20)]], float device* lines_17 [[buffer(19)]], packed_float4 device* geometry_17 [[buffer(21)]], packed_float4 device* shots_17 [[buffer(22)]], packed_float4 device* lp_17 [[buffer(24)]], packed_float4 device* ext_18 [[buffer(23)]], packed_float4 device* engine_contacts_17 [[buffer(25)]], CrushParams_0 constant* crush_17 [[buffer(28)]], packed_float4 device* crush_rw_17 [[buffer(27)]], packed_float4 device* crush_tab_17 [[buffer(26)]], packed_float4 device* sw_17 [[buffer(29)]])
{
    uint step_4;
    uint add_0;
    thread KernelContext_0 kernelContext_115;
    (&kernelContext_115)->params_0 = params_17;
    (&kernelContext_115)->atom_0 = atom_17;
    (&kernelContext_115)->work_0 = work_17;
    (&kernelContext_115)->sort_0 = sort_17;
    (&kernelContext_115)->loads_0 = loads_17;
    (&kernelContext_115)->frames_0 = frames_17;
    (&kernelContext_115)->bodies_0 = bodies_17;
    (&kernelContext_115)->chunks_0 = chunks_17;
    (&kernelContext_115)->manifolds_0 = manifolds_17;
    (&kernelContext_115)->bonds_0 = bonds_17;
    (&kernelContext_115)->args_0 = args_17;
    (&kernelContext_115)->info_0 = info_17;
    (&kernelContext_115)->scan_0 = scan_17;
    (&kernelContext_115)->parts_0 = parts_17;
    (&kernelContext_115)->colliders_0 = colliders_17;
    (&kernelContext_115)->collider_info_0 = collider_info_17;
    (&kernelContext_115)->view_chunks_0 = view_chunks_17;
    (&kernelContext_115)->view_0 = view_17;
    (&kernelContext_115)->objects_0 = objects_17;
    (&kernelContext_115)->shot_bodies_0 = shot_bodies_17;
    (&kernelContext_115)->lines_0 = lines_17;
    (&kernelContext_115)->geometry_0 = geometry_17;
    (&kernelContext_115)->shots_0 = shots_17;
    (&kernelContext_115)->lp_0 = lp_17;
    (&kernelContext_115)->ext_0 = ext_18;
    (&kernelContext_115)->engine_contacts_0 = engine_contacts_17;
    (&kernelContext_115)->crush_0 = crush_17;
    (&kernelContext_115)->crush_rw_0 = crush_rw_17;
    (&kernelContext_115)->crush_tab_0 = crush_tab_17;
    (&kernelContext_115)->sw_0 = sw_17;
    threadgroup array<uint, int(1024)> g_scan_17;
    (&kernelContext_115)->g_scan_0 = &g_scan_17;
    threadgroup array<float, int(64)> g_il_best_17;
    (&kernelContext_115)->g_il_best_0 = &g_il_best_17;
    threadgroup array<float, int(256)> g_gi_x_17;
    (&kernelContext_115)->g_gi_x_0 = &g_gi_x_17;
    threadgroup array<float, int(256)> g_gi_m_17;
    (&kernelContext_115)->g_gi_m_0 = &g_gi_m_17;
    threadgroup array<uint, int(1280)> g_gi_lo_17;
    (&kernelContext_115)->g_gi_lo_0 = &g_gi_lo_17;
    threadgroup array<uint, int(1280)> g_gi_hi_17;
    (&kernelContext_115)->g_gi_hi_0 = &g_gi_hi_17;
    uint t_8 = thread_2.x;
    uint _S756 = group_0.x;
    uint _S757 = 1024U * _S756 + 4U * t_8;
    thread array<uint, int(4)> v_12;
    uint j_6 = 0U;
    uint sum_2 = 0U;
    for(;;)
    {
        if(j_6 < 4U)
        {
        }
        else
        {
            break;
        }
        if((_S757 + j_6) < ((&kernelContext_115)->scan_0->n_0))
        {
            step_4 = *((&kernelContext_115)->work_0+((&kernelContext_115)->scan_0->in_base_0 + _S757 + j_6));
        }
        else
        {
            step_4 = 0U;
        }
        v_12[j_6] = step_4;
        uint sum_3 = sum_2 + step_4;
        j_6 = j_6 + 1U;
        sum_2 = sum_3;
    }
    (*(&kernelContext_115)->g_scan_0)[t_8] = sum_2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    step_4 = 1U;
    for(;;)
    {
        if(step_4 < 256U)
        {
        }
        else
        {
            break;
        }
        if(t_8 >= step_4)
        {
            add_0 = (*(&kernelContext_115)->g_scan_0)[t_8 - step_4];
        }
        else
        {
            add_0 = 0U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        (*(&kernelContext_115)->g_scan_0)[t_8] = (*(&kernelContext_115)->g_scan_0)[t_8] + add_0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step_4 = step_4 << 1U;
    }
    uint _S758 = (*(&kernelContext_115)->g_scan_0)[t_8] - sum_2;
    j_6 = 0U;
    add_0 = _S758;
    for(;;)
    {
        if(j_6 < 4U)
        {
        }
        else
        {
            break;
        }
        if((_S757 + j_6) < ((&kernelContext_115)->scan_0->n_0))
        {
            *((&kernelContext_115)->work_0+((&kernelContext_115)->scan_0->out_base_0 + _S757 + j_6)) = add_0;
        }
        uint run_1 = add_0 + v_12[j_6];
        j_6 = j_6 + 1U;
        add_0 = run_1;
    }
    if(t_8 == 255U)
    {
        *((&kernelContext_115)->work_0+((&kernelContext_115)->scan_0->block_base_0 + _S756)) = (*(&kernelContext_115)->g_scan_0)[int(255)];
    }
    return;
}

[[kernel]] void fr_scan_top(uint3 thread_3 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_18 [[buffer(0)]], atomic<uint> device* atom_18 [[buffer(5)]], uint device* work_18 [[buffer(4)]], uint device* sort_18 [[buffer(11)]], packed_float4 device* loads_18 [[buffer(12)]], packed_float4 device* frames_18 [[buffer(6)]], packed_float4 device* bodies_18 [[buffer(7)]], packed_float4 device* chunks_18 [[buffer(1)]], Record_natural_0 device* manifolds_18 [[buffer(10)]], packed_uint4 device* bonds_18 [[buffer(2)]], uint device* args_18 [[buffer(13)]], uint device* info_18 [[buffer(15)]], ScanParams_0 constant* scan_18 [[buffer(14)]], packed_float4 device* parts_18 [[buffer(3)]], packed_float4 device* colliders_18 [[buffer(8)]], packed_uint4 device* collider_info_18 [[buffer(9)]], packed_float4 device* view_chunks_18 [[buffer(17)]], ViewParams_0 constant* view_18 [[buffer(16)]], packed_float4 device* objects_18 [[buffer(18)]], uint device* shot_bodies_18 [[buffer(20)]], float device* lines_18 [[buffer(19)]], packed_float4 device* geometry_18 [[buffer(21)]], packed_float4 device* shots_18 [[buffer(22)]], packed_float4 device* lp_18 [[buffer(24)]], packed_float4 device* ext_19 [[buffer(23)]], packed_float4 device* engine_contacts_18 [[buffer(25)]], CrushParams_0 constant* crush_18 [[buffer(28)]], packed_float4 device* crush_rw_18 [[buffer(27)]], packed_float4 device* crush_tab_18 [[buffer(26)]], packed_float4 device* sw_18 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_116;
    (&kernelContext_116)->params_0 = params_18;
    (&kernelContext_116)->atom_0 = atom_18;
    (&kernelContext_116)->work_0 = work_18;
    (&kernelContext_116)->sort_0 = sort_18;
    (&kernelContext_116)->loads_0 = loads_18;
    (&kernelContext_116)->frames_0 = frames_18;
    (&kernelContext_116)->bodies_0 = bodies_18;
    (&kernelContext_116)->chunks_0 = chunks_18;
    (&kernelContext_116)->manifolds_0 = manifolds_18;
    (&kernelContext_116)->bonds_0 = bonds_18;
    (&kernelContext_116)->args_0 = args_18;
    (&kernelContext_116)->info_0 = info_18;
    (&kernelContext_116)->scan_0 = scan_18;
    (&kernelContext_116)->parts_0 = parts_18;
    (&kernelContext_116)->colliders_0 = colliders_18;
    (&kernelContext_116)->collider_info_0 = collider_info_18;
    (&kernelContext_116)->view_chunks_0 = view_chunks_18;
    (&kernelContext_116)->view_0 = view_18;
    (&kernelContext_116)->objects_0 = objects_18;
    (&kernelContext_116)->shot_bodies_0 = shot_bodies_18;
    (&kernelContext_116)->lines_0 = lines_18;
    (&kernelContext_116)->geometry_0 = geometry_18;
    (&kernelContext_116)->shots_0 = shots_18;
    (&kernelContext_116)->lp_0 = lp_18;
    (&kernelContext_116)->ext_0 = ext_19;
    (&kernelContext_116)->engine_contacts_0 = engine_contacts_18;
    (&kernelContext_116)->crush_0 = crush_18;
    (&kernelContext_116)->crush_rw_0 = crush_rw_18;
    (&kernelContext_116)->crush_tab_0 = crush_tab_18;
    (&kernelContext_116)->sw_0 = sw_18;
    threadgroup array<uint, int(1024)> g_scan_18;
    (&kernelContext_116)->g_scan_0 = &g_scan_18;
    threadgroup array<float, int(64)> g_il_best_18;
    (&kernelContext_116)->g_il_best_0 = &g_il_best_18;
    threadgroup array<float, int(256)> g_gi_x_18;
    (&kernelContext_116)->g_gi_x_0 = &g_gi_x_18;
    threadgroup array<float, int(256)> g_gi_m_18;
    (&kernelContext_116)->g_gi_m_0 = &g_gi_m_18;
    threadgroup array<uint, int(1280)> g_gi_lo_18;
    (&kernelContext_116)->g_gi_lo_0 = &g_gi_lo_18;
    threadgroup array<uint, int(1280)> g_gi_hi_18;
    (&kernelContext_116)->g_gi_hi_0 = &g_gi_hi_18;
    uint t_9 = thread_3.x;
    uint blocks_0 = (scan_18->n_0 + 1023U) / 1024U;
    bool _S759 = t_9 < blocks_0;
    uint v_13;
    if(_S759)
    {
        v_13 = *((&kernelContext_116)->work_0+((&kernelContext_116)->scan_0->block_base_0 + t_9));
    }
    else
    {
        v_13 = 0U;
    }
    (*(&kernelContext_116)->g_scan_0)[t_9] = v_13;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step_5 = 1U;
    for(;;)
    {
        if(step_5 < 1024U)
        {
        }
        else
        {
            break;
        }
        uint add_1;
        if(t_9 >= step_5)
        {
            add_1 = (*(&kernelContext_116)->g_scan_0)[t_9 - step_5];
        }
        else
        {
            add_1 = 0U;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        (*(&kernelContext_116)->g_scan_0)[t_9] = (*(&kernelContext_116)->g_scan_0)[t_9] + add_1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step_5 = step_5 << 1U;
    }
    if(_S759)
    {
        *((&kernelContext_116)->work_0+((&kernelContext_116)->scan_0->block_base_0 + t_9)) = (*(&kernelContext_116)->g_scan_0)[t_9] - v_13;
    }
    if(t_9 == 1023U)
    {
        *((&kernelContext_116)->work_0+((&kernelContext_116)->scan_0->block_base_0 + blocks_0)) = (*(&kernelContext_116)->g_scan_0)[int(1023)];
    }
    return;
}

[[kernel]] void fr_scan_add(uint3 id_16 [[thread_position_in_grid]], FractureParams_0 constant* params_19 [[buffer(0)]], atomic<uint> device* atom_19 [[buffer(5)]], uint device* work_19 [[buffer(4)]], uint device* sort_19 [[buffer(11)]], packed_float4 device* loads_19 [[buffer(12)]], packed_float4 device* frames_19 [[buffer(6)]], packed_float4 device* bodies_19 [[buffer(7)]], packed_float4 device* chunks_19 [[buffer(1)]], Record_natural_0 device* manifolds_19 [[buffer(10)]], packed_uint4 device* bonds_19 [[buffer(2)]], uint device* args_19 [[buffer(13)]], uint device* info_19 [[buffer(15)]], ScanParams_0 constant* scan_19 [[buffer(14)]], packed_float4 device* parts_19 [[buffer(3)]], packed_float4 device* colliders_19 [[buffer(8)]], packed_uint4 device* collider_info_19 [[buffer(9)]], packed_float4 device* view_chunks_19 [[buffer(17)]], ViewParams_0 constant* view_19 [[buffer(16)]], packed_float4 device* objects_19 [[buffer(18)]], uint device* shot_bodies_19 [[buffer(20)]], float device* lines_19 [[buffer(19)]], packed_float4 device* geometry_19 [[buffer(21)]], packed_float4 device* shots_19 [[buffer(22)]], packed_float4 device* lp_19 [[buffer(24)]], packed_float4 device* ext_20 [[buffer(23)]], packed_float4 device* engine_contacts_19 [[buffer(25)]], CrushParams_0 constant* crush_19 [[buffer(28)]], packed_float4 device* crush_rw_19 [[buffer(27)]], packed_float4 device* crush_tab_19 [[buffer(26)]], packed_float4 device* sw_19 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_117;
    (&kernelContext_117)->params_0 = params_19;
    (&kernelContext_117)->atom_0 = atom_19;
    (&kernelContext_117)->work_0 = work_19;
    (&kernelContext_117)->sort_0 = sort_19;
    (&kernelContext_117)->loads_0 = loads_19;
    (&kernelContext_117)->frames_0 = frames_19;
    (&kernelContext_117)->bodies_0 = bodies_19;
    (&kernelContext_117)->chunks_0 = chunks_19;
    (&kernelContext_117)->manifolds_0 = manifolds_19;
    (&kernelContext_117)->bonds_0 = bonds_19;
    (&kernelContext_117)->args_0 = args_19;
    (&kernelContext_117)->info_0 = info_19;
    (&kernelContext_117)->scan_0 = scan_19;
    (&kernelContext_117)->parts_0 = parts_19;
    (&kernelContext_117)->colliders_0 = colliders_19;
    (&kernelContext_117)->collider_info_0 = collider_info_19;
    (&kernelContext_117)->view_chunks_0 = view_chunks_19;
    (&kernelContext_117)->view_0 = view_19;
    (&kernelContext_117)->objects_0 = objects_19;
    (&kernelContext_117)->shot_bodies_0 = shot_bodies_19;
    (&kernelContext_117)->lines_0 = lines_19;
    (&kernelContext_117)->geometry_0 = geometry_19;
    (&kernelContext_117)->shots_0 = shots_19;
    (&kernelContext_117)->lp_0 = lp_19;
    (&kernelContext_117)->ext_0 = ext_20;
    (&kernelContext_117)->engine_contacts_0 = engine_contacts_19;
    (&kernelContext_117)->crush_0 = crush_19;
    (&kernelContext_117)->crush_rw_0 = crush_rw_19;
    (&kernelContext_117)->crush_tab_0 = crush_tab_19;
    (&kernelContext_117)->sw_0 = sw_19;
    threadgroup array<uint, int(1024)> g_scan_19;
    (&kernelContext_117)->g_scan_0 = &g_scan_19;
    threadgroup array<float, int(64)> g_il_best_19;
    (&kernelContext_117)->g_il_best_0 = &g_il_best_19;
    threadgroup array<float, int(256)> g_gi_x_19;
    (&kernelContext_117)->g_gi_x_0 = &g_gi_x_19;
    threadgroup array<float, int(256)> g_gi_m_19;
    (&kernelContext_117)->g_gi_m_0 = &g_gi_m_19;
    threadgroup array<uint, int(1280)> g_gi_lo_19;
    (&kernelContext_117)->g_gi_lo_0 = &g_gi_lo_19;
    threadgroup array<uint, int(1280)> g_gi_hi_19;
    (&kernelContext_117)->g_gi_hi_0 = &g_gi_hi_19;
    uint i_11 = id_16.x;
    if(i_11 >= (scan_19->n_0))
    {
        return;
    }
    uint device* _S760 = (&kernelContext_117)->work_0+((&kernelContext_117)->scan_0->out_base_0 + i_11);
    *_S760 = *_S760 + *((&kernelContext_117)->work_0+((&kernelContext_117)->scan_0->block_base_0 + i_11 / 1024U));
    return;
}

[[kernel]] void fr_freelist(uint3 id_17 [[thread_position_in_grid]], FractureParams_0 constant* params_20 [[buffer(0)]], atomic<uint> device* atom_20 [[buffer(5)]], uint device* work_20 [[buffer(4)]], uint device* sort_20 [[buffer(11)]], packed_float4 device* loads_20 [[buffer(12)]], packed_float4 device* frames_20 [[buffer(6)]], packed_float4 device* bodies_20 [[buffer(7)]], packed_float4 device* chunks_20 [[buffer(1)]], Record_natural_0 device* manifolds_20 [[buffer(10)]], packed_uint4 device* bonds_20 [[buffer(2)]], uint device* args_20 [[buffer(13)]], uint device* info_20 [[buffer(15)]], ScanParams_0 constant* scan_20 [[buffer(14)]], packed_float4 device* parts_20 [[buffer(3)]], packed_float4 device* colliders_20 [[buffer(8)]], packed_uint4 device* collider_info_20 [[buffer(9)]], packed_float4 device* view_chunks_20 [[buffer(17)]], ViewParams_0 constant* view_20 [[buffer(16)]], packed_float4 device* objects_20 [[buffer(18)]], uint device* shot_bodies_20 [[buffer(20)]], float device* lines_20 [[buffer(19)]], packed_float4 device* geometry_20 [[buffer(21)]], packed_float4 device* shots_20 [[buffer(22)]], packed_float4 device* lp_20 [[buffer(24)]], packed_float4 device* ext_21 [[buffer(23)]], packed_float4 device* engine_contacts_20 [[buffer(25)]], CrushParams_0 constant* crush_20 [[buffer(28)]], packed_float4 device* crush_rw_20 [[buffer(27)]], packed_float4 device* crush_tab_20 [[buffer(26)]], packed_float4 device* sw_20 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_118;
    (&kernelContext_118)->params_0 = params_20;
    (&kernelContext_118)->atom_0 = atom_20;
    (&kernelContext_118)->work_0 = work_20;
    (&kernelContext_118)->sort_0 = sort_20;
    (&kernelContext_118)->loads_0 = loads_20;
    (&kernelContext_118)->frames_0 = frames_20;
    (&kernelContext_118)->bodies_0 = bodies_20;
    (&kernelContext_118)->chunks_0 = chunks_20;
    (&kernelContext_118)->manifolds_0 = manifolds_20;
    (&kernelContext_118)->bonds_0 = bonds_20;
    (&kernelContext_118)->args_0 = args_20;
    (&kernelContext_118)->info_0 = info_20;
    (&kernelContext_118)->scan_0 = scan_20;
    (&kernelContext_118)->parts_0 = parts_20;
    (&kernelContext_118)->colliders_0 = colliders_20;
    (&kernelContext_118)->collider_info_0 = collider_info_20;
    (&kernelContext_118)->view_chunks_0 = view_chunks_20;
    (&kernelContext_118)->view_0 = view_20;
    (&kernelContext_118)->objects_0 = objects_20;
    (&kernelContext_118)->shot_bodies_0 = shot_bodies_20;
    (&kernelContext_118)->lines_0 = lines_20;
    (&kernelContext_118)->geometry_0 = geometry_20;
    (&kernelContext_118)->shots_0 = shots_20;
    (&kernelContext_118)->lp_0 = lp_20;
    (&kernelContext_118)->ext_0 = ext_21;
    (&kernelContext_118)->engine_contacts_0 = engine_contacts_20;
    (&kernelContext_118)->crush_0 = crush_20;
    (&kernelContext_118)->crush_rw_0 = crush_rw_20;
    (&kernelContext_118)->crush_tab_0 = crush_tab_20;
    (&kernelContext_118)->sw_0 = sw_20;
    threadgroup array<uint, int(1024)> g_scan_20;
    (&kernelContext_118)->g_scan_0 = &g_scan_20;
    threadgroup array<float, int(64)> g_il_best_20;
    (&kernelContext_118)->g_il_best_0 = &g_il_best_20;
    threadgroup array<float, int(256)> g_gi_x_20;
    (&kernelContext_118)->g_gi_x_0 = &g_gi_x_20;
    threadgroup array<float, int(256)> g_gi_m_20;
    (&kernelContext_118)->g_gi_m_0 = &g_gi_m_20;
    threadgroup array<uint, int(1280)> g_gi_lo_20;
    (&kernelContext_118)->g_gi_lo_0 = &g_gi_lo_20;
    threadgroup array<uint, int(1280)> g_gi_hi_20;
    (&kernelContext_118)->g_gi_hi_0 = &g_gi_hi_20;
    uint s_8 = id_17.x;
    bool _S761;
    if(s_8 >= (params_20->body_count_0))
    {
        _S761 = true;
    }
    else
    {
        uint _S762 = w_free_0(&kernelContext_118);
        _S761 = (*((&kernelContext_118)->work_0+(_S762 + s_8))) == 0U;
    }
    if(_S761)
    {
        return;
    }
    uint _S763 = w_free_list_0(&kernelContext_118);
    uint _S764 = w_free_rank_0(&kernelContext_118);
    *((&kernelContext_118)->work_0+(_S763 + *((&kernelContext_118)->work_0+(_S764 + s_8)))) = s_8;
    return;
}

uint scan_new_blocks_0(KernelContext_0 thread* kernelContext_119)
{
    uint _S765 = w_free_list_0(kernelContext_119);
    return _S765 + kernelContext_119->params_0->body_count_0;
}

uint scan_new_blocks_1(KernelContext_0 thread* kernelContext_120)
{
    uint _S766 = w_free_list_0(kernelContext_120);
    return _S766 + kernelContext_120->params_0->body_count_0;
}

uint scan_free_blocks_0(KernelContext_0 thread* kernelContext_121)
{
    uint _S767 = scan_new_blocks_1(kernelContext_121);
    return _S767 + 1025U;
}

uint free_total_0(KernelContext_0 thread* kernelContext_122)
{
    uint blocks_1 = (kernelContext_122->params_0->body_count_0 + 1023U) / 1024U;
    uint _S768 = scan_free_blocks_0(kernelContext_122);
    return *(kernelContext_122->work_0+(_S768 + blocks_1));
}

[[kernel]] void fr_assign(uint3 id_18 [[thread_position_in_grid]], FractureParams_0 constant* params_21 [[buffer(0)]], atomic<uint> device* atom_21 [[buffer(5)]], uint device* work_21 [[buffer(4)]], uint device* sort_21 [[buffer(11)]], packed_float4 device* loads_21 [[buffer(12)]], packed_float4 device* frames_21 [[buffer(6)]], packed_float4 device* bodies_21 [[buffer(7)]], packed_float4 device* chunks_21 [[buffer(1)]], Record_natural_0 device* manifolds_21 [[buffer(10)]], packed_uint4 device* bonds_21 [[buffer(2)]], uint device* args_21 [[buffer(13)]], uint device* info_21 [[buffer(15)]], ScanParams_0 constant* scan_21 [[buffer(14)]], packed_float4 device* parts_21 [[buffer(3)]], packed_float4 device* colliders_21 [[buffer(8)]], packed_uint4 device* collider_info_21 [[buffer(9)]], packed_float4 device* view_chunks_21 [[buffer(17)]], ViewParams_0 constant* view_21 [[buffer(16)]], packed_float4 device* objects_21 [[buffer(18)]], uint device* shot_bodies_21 [[buffer(20)]], float device* lines_21 [[buffer(19)]], packed_float4 device* geometry_21 [[buffer(21)]], packed_float4 device* shots_21 [[buffer(22)]], packed_float4 device* lp_21 [[buffer(24)]], packed_float4 device* ext_22 [[buffer(23)]], packed_float4 device* engine_contacts_21 [[buffer(25)]], CrushParams_0 constant* crush_21 [[buffer(28)]], packed_float4 device* crush_rw_21 [[buffer(27)]], packed_float4 device* crush_tab_21 [[buffer(26)]], packed_float4 device* sw_21 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_123;
    (&kernelContext_123)->params_0 = params_21;
    (&kernelContext_123)->atom_0 = atom_21;
    (&kernelContext_123)->work_0 = work_21;
    (&kernelContext_123)->sort_0 = sort_21;
    (&kernelContext_123)->loads_0 = loads_21;
    (&kernelContext_123)->frames_0 = frames_21;
    (&kernelContext_123)->bodies_0 = bodies_21;
    (&kernelContext_123)->chunks_0 = chunks_21;
    (&kernelContext_123)->manifolds_0 = manifolds_21;
    (&kernelContext_123)->bonds_0 = bonds_21;
    (&kernelContext_123)->args_0 = args_21;
    (&kernelContext_123)->info_0 = info_21;
    (&kernelContext_123)->scan_0 = scan_21;
    (&kernelContext_123)->parts_0 = parts_21;
    (&kernelContext_123)->colliders_0 = colliders_21;
    (&kernelContext_123)->collider_info_0 = collider_info_21;
    (&kernelContext_123)->view_chunks_0 = view_chunks_21;
    (&kernelContext_123)->view_0 = view_21;
    (&kernelContext_123)->objects_0 = objects_21;
    (&kernelContext_123)->shot_bodies_0 = shot_bodies_21;
    (&kernelContext_123)->lines_0 = lines_21;
    (&kernelContext_123)->geometry_0 = geometry_21;
    (&kernelContext_123)->shots_0 = shots_21;
    (&kernelContext_123)->lp_0 = lp_21;
    (&kernelContext_123)->ext_0 = ext_22;
    (&kernelContext_123)->engine_contacts_0 = engine_contacts_21;
    (&kernelContext_123)->crush_0 = crush_21;
    (&kernelContext_123)->crush_rw_0 = crush_rw_21;
    (&kernelContext_123)->crush_tab_0 = crush_tab_21;
    (&kernelContext_123)->sw_0 = sw_21;
    threadgroup array<uint, int(1024)> g_scan_21;
    (&kernelContext_123)->g_scan_0 = &g_scan_21;
    threadgroup array<float, int(64)> g_il_best_21;
    (&kernelContext_123)->g_il_best_0 = &g_il_best_21;
    threadgroup array<float, int(256)> g_gi_x_21;
    (&kernelContext_123)->g_gi_x_0 = &g_gi_x_21;
    threadgroup array<float, int(256)> g_gi_m_21;
    (&kernelContext_123)->g_gi_m_0 = &g_gi_m_21;
    threadgroup array<uint, int(1280)> g_gi_lo_21;
    (&kernelContext_123)->g_gi_lo_0 = &g_gi_lo_21;
    threadgroup array<uint, int(1280)> g_gi_hi_21;
    (&kernelContext_123)->g_gi_hi_0 = &g_gi_hi_21;
    uint c_13 = id_18.x;
    bool _S769 = is_root_0(c_13, &kernelContext_123);
    if(!_S769)
    {
        return;
    }
    uint _S770 = body_of_0(c_13, &kernelContext_123);
    uint _S771 = a_best_root_0(&kernelContext_123);
    uint _S772 = atomic_load_explicit((&kernelContext_123)->atom_0+(_S771 + _S770), memory_order_relaxed);
    uint slot_1;
    if(_S772 != c_13)
    {
        uint _S773 = w_rank_0(&kernelContext_123);
        uint device* _S774 = (&kernelContext_123)->work_0+(_S773 + c_13);
        uint k_23 = *_S774;
        uint _S775 = free_total_0(&kernelContext_123);
        if((*_S774) < _S775)
        {
            uint _S776 = w_free_list_0(&kernelContext_123);
            uint device* _S777 = (&kernelContext_123)->work_0+(_S776 + k_23);
            uint slot_2 = *_S777;
            uint _S778 = w_free_0(&kernelContext_123);
            *((&kernelContext_123)->work_0+(_S778 + *_S777)) = 0U;
            uint _S779 = a_counters_1(&kernelContext_123);
            uint _S780 = atomic_fetch_add_explicit((&kernelContext_123)->atom_0+(_S779 + 2U), 1U, memory_order_relaxed);
            slot_1 = slot_2;
        }
        else
        {
            uint _S781 = a_counters_1(&kernelContext_123);
            uint _S782 = atomic_fetch_or_explicit((&kernelContext_123)->atom_0+(_S781 + 3U), 1U, memory_order_relaxed);
            slot_1 = _S770;
        }
    }
    else
    {
        slot_1 = _S770;
    }
    uint _S783 = w_slot_0(&kernelContext_123);
    *((&kernelContext_123)->work_0+(_S783 + c_13)) = slot_1;
    return;
}

float read64_1(uint at_10, float scale_2, KernelContext_0 thread* kernelContext_124)
{
    uint _S784 = atomic_load_explicit(kernelContext_124->atom_0+(at_10 + 1U), memory_order_relaxed);
    int hi_3 = (as_type<int>((_S784)));
    uint lo_3 = atomic_load_explicit(kernelContext_124->atom_0+at_10, memory_order_relaxed);
    return (float(hi_3) * 4.294967296e+09f + float(lo_3)) / scale_2;
}

Quat_0 quat_from_columns_0(float3 c0_0, float3 c1_0, float3 c2_0)
{
    float m00_0 = c0_0.x;
    float m01_0 = c0_0.y;
    float m02_0 = c0_0.z;
    float m10_0 = c1_0.x;
    float m11_0 = c1_0.y;
    float m12_0 = c1_0.z;
    float m20_0 = c2_0.x;
    float m21_0 = c2_0.y;
    float m22_0 = c2_0.z;
    thread Quat_0 q_14;
    if(m22_0 <= 0.0f)
    {
        float dif10_0 = m11_0 - m00_0;
        float omm22_0 = 1.0f - m22_0;
        if(dif10_0 <= 0.0f)
        {
            float f_4 = omm22_0 - dif10_0;
            float inv_0 = 0.5f / sqrt(f_4);
            (&q_14)->x_0 = f_4 * inv_0;
            (&q_14)->y_0 = (m01_0 + m10_0) * inv_0;
            (&q_14)->z_0 = (m02_0 + m20_0) * inv_0;
            (&q_14)->w_0 = (m12_0 - m21_0) * inv_0;
        }
        else
        {
            float f_5 = omm22_0 + dif10_0;
            float inv_1 = 0.5f / sqrt(f_5);
            (&q_14)->x_0 = (m01_0 + m10_0) * inv_1;
            (&q_14)->y_0 = f_5 * inv_1;
            (&q_14)->z_0 = (m12_0 + m21_0) * inv_1;
            (&q_14)->w_0 = (m20_0 - m02_0) * inv_1;
        }
    }
    else
    {
        float sum10_0 = m11_0 + m00_0;
        float opm22_0 = 1.0f + m22_0;
        if(sum10_0 <= 0.0f)
        {
            float f_6 = opm22_0 - sum10_0;
            float inv_2 = 0.5f / sqrt(f_6);
            (&q_14)->x_0 = (m02_0 + m20_0) * inv_2;
            (&q_14)->y_0 = (m12_0 + m21_0) * inv_2;
            (&q_14)->z_0 = f_6 * inv_2;
            (&q_14)->w_0 = (m01_0 - m10_0) * inv_2;
        }
        else
        {
            float f_7 = opm22_0 + sum10_0;
            float inv_3 = 0.5f / sqrt(f_7);
            (&q_14)->x_0 = (m12_0 - m21_0) * inv_3;
            (&q_14)->y_0 = (m20_0 - m02_0) * inv_3;
            (&q_14)->z_0 = (m01_0 - m10_0) * inv_3;
            (&q_14)->w_0 = f_7 * inv_3;
        }
    }
    return q_14;
}

void principal_axes_0(float3 r0_0, float3 r1_0, float3 r2_2, Quat_0 thread* rot_0, float3 thread* moments_0)
{
    array<float, int(3)> _S785 = { { r0_0.x, r0_0.y, r0_0.z } };
    array<float, int(3)> _S786 = { { r1_0.x, r1_0.y, r1_0.z } };
    array<float, int(3)> _S787 = { { r2_2.x, r2_2.y, r2_2.z } };
    thread array<array<float, int(3)>, int(3)> a_7;
    a_7[int(0)] = _S785;
    a_7[int(1)] = _S786;
    a_7[int(2)] = _S787;
    array<float, int(3)> _S788 = { { 1.0f, 0.0f, 0.0f } };
    array<float, int(3)> _S789 = { { 0.0f, 1.0f, 0.0f } };
    array<float, int(3)> _S790 = { { 0.0f, 0.0f, 1.0f } };
    thread array<array<float, int(3)>, int(3)> v_14;
    v_14[int(0)] = _S788;
    v_14[int(1)] = _S789;
    v_14[int(2)] = _S790;
    uint it_0 = 0U;
    for(;;)
    {
        if(it_0 < 32U)
        {
        }
        else
        {
            break;
        }
        uint q_15;
        if((abs(a_7[int(0)][int(2)])) > (abs(a_7[0U][1U])))
        {
            q_15 = 2U;
        }
        else
        {
            q_15 = 1U;
        }
        uint p_12;
        uint q_16;
        if((abs(a_7[int(1)][int(2)])) > (abs(a_7[0U][q_15])))
        {
            p_12 = 1U;
            q_16 = 2U;
        }
        else
        {
            p_12 = 0U;
            q_16 = q_15;
        }
        if((abs(a_7[p_12][q_16])) <= (9.99999982451670044e-15f * max(max(abs(a_7[int(0)][int(0)]), abs(a_7[int(1)][int(1)])), max(abs(a_7[int(2)][int(2)]), 1.00000000317107685e-30f))))
        {
            break;
        }
        float theta_0 = 0.5f * atan2(2.0f * a_7[p_12][q_16], a_7[q_16][q_16] - a_7[p_12][p_12]);
        float s_9 = sin(theta_0);
        float c_14 = cos(theta_0);
        float app_0 = a_7[p_12][p_12];
        float aqq_0 = a_7[q_16][q_16];
        float apq_0 = a_7[p_12][q_16];
        uint k_24 = 0U;
        for(;;)
        {
            if(k_24 < 3U)
            {
            }
            else
            {
                break;
            }
            bool _S791;
            if(k_24 != p_12)
            {
                _S791 = k_24 != q_16;
            }
            else
            {
                _S791 = false;
            }
            if(_S791)
            {
                float kp_0 = a_7[k_24][p_12];
                float kq_0 = a_7[k_24][q_16];
                float _S792 = c_14 * a_7[k_24][p_12] - s_9 * a_7[k_24][q_16];
                a_7[k_24][p_12] = _S792;
                a_7[p_12][k_24] = _S792;
                float _S793 = s_9 * kp_0 + c_14 * kq_0;
                a_7[k_24][q_16] = _S793;
                a_7[q_16][k_24] = _S793;
            }
            k_24 = k_24 + 1U;
        }
        float _S794 = c_14 * c_14;
        float _S795 = 2.0f * s_9 * c_14 * apq_0;
        float _S796 = s_9 * s_9;
        a_7[p_12][p_12] = _S794 * app_0 - _S795 + _S796 * aqq_0;
        a_7[q_16][q_16] = _S796 * app_0 + _S795 + _S794 * aqq_0;
        a_7[p_12][q_16] = 0.0f;
        a_7[q_16][p_12] = 0.0f;
        uint row_0 = 0U;
        for(;;)
        {
            if(row_0 < 3U)
            {
            }
            else
            {
                break;
            }
            float kp_1 = v_14[row_0][p_12];
            float kq_1 = v_14[row_0][q_16];
            v_14[row_0][p_12] = c_14 * v_14[row_0][p_12] - s_9 * v_14[row_0][q_16];
            v_14[row_0][q_16] = s_9 * kp_1 + c_14 * kq_1;
            row_0 = row_0 + 1U;
        }
        it_0 = it_0 + 1U;
    }
    float3 x_5 = float3(v_14[int(0)][int(0)], v_14[int(1)][int(0)], v_14[int(2)][int(0)]);
    float3 y_1 = float3(v_14[int(0)][int(1)], v_14[int(1)][int(1)], v_14[int(2)][int(1)]);
    float3 z_1 = float3(v_14[int(0)][int(2)], v_14[int(1)][int(2)], v_14[int(2)][int(2)]);
    float3 z_2;
    if((dot(cross(x_5, y_1), z_1)) < 0.0f)
    {
        z_2 = - z_1;
    }
    else
    {
        z_2 = z_1;
    }
    thread Quat_0 _S797 = quat_from_columns_0(x_5, y_1, z_2);
    Quat_0 _S798 = normalized_0(&_S797);
    *rot_0 = _S798;
    *moments_0 = float3(a_7[int(0)][int(0)], a_7[int(1)][int(1)], a_7[int(2)][int(2)]);
    return;
}

Quat_0 rot_to_rubble_0(const Quat_0 thread* q_17)
{
    thread Quat_0 axes_1;
    (&axes_1)->w_0 = 0.70710676908493042f;
    (&axes_1)->x_0 = -0.70710676908493042f;
    (&axes_1)->y_0 = 0.0f;
    (&axes_1)->z_0 = 0.0f;
    thread Quat_0 _S799 = axes_1;
    Quat_0 _S800 = quat_mul_0(&_S799, q_17);
    thread Quat_0 _S801 = _S800;
    Quat_0 _S802 = normalized_0(&_S801);
    return _S802;
}

uint stage_0(uint c_15, KernelContext_0 thread* kernelContext_125)
{
    return 2U * kernelContext_125->params_0->body_count_0 + 9U * c_15;
}

float4 quat_vec_0(const Quat_0 thread* q_18)
{
    return float4(q_18->x_0, q_18->y_0, q_18->z_0, q_18->w_0);
}

uint frame_step_0(KernelContext_0 thread* kernelContext_126)
{
    uint _S803 = w_frame_0(kernelContext_126);
    return *(kernelContext_126->work_0+(_S803 + 1U));
}

[[kernel]] void fr_piece(uint3 id_19 [[thread_position_in_grid]], FractureParams_0 constant* params_22 [[buffer(0)]], atomic<uint> device* atom_22 [[buffer(5)]], uint device* work_22 [[buffer(4)]], uint device* sort_22 [[buffer(11)]], packed_float4 device* loads_22 [[buffer(12)]], packed_float4 device* frames_22 [[buffer(6)]], packed_float4 device* bodies_22 [[buffer(7)]], packed_float4 device* chunks_22 [[buffer(1)]], Record_natural_0 device* manifolds_22 [[buffer(10)]], packed_uint4 device* bonds_22 [[buffer(2)]], uint device* args_22 [[buffer(13)]], uint device* info_22 [[buffer(15)]], ScanParams_0 constant* scan_22 [[buffer(14)]], packed_float4 device* parts_22 [[buffer(3)]], packed_float4 device* colliders_22 [[buffer(8)]], packed_uint4 device* collider_info_22 [[buffer(9)]], packed_float4 device* view_chunks_22 [[buffer(17)]], ViewParams_0 constant* view_22 [[buffer(16)]], packed_float4 device* objects_22 [[buffer(18)]], uint device* shot_bodies_22 [[buffer(20)]], float device* lines_22 [[buffer(19)]], packed_float4 device* geometry_22 [[buffer(21)]], packed_float4 device* shots_22 [[buffer(22)]], packed_float4 device* lp_22 [[buffer(24)]], packed_float4 device* ext_23 [[buffer(23)]], packed_float4 device* engine_contacts_22 [[buffer(25)]], CrushParams_0 constant* crush_22 [[buffer(28)]], packed_float4 device* crush_rw_22 [[buffer(27)]], packed_float4 device* crush_tab_22 [[buffer(26)]], packed_float4 device* sw_22 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_127;
    (&kernelContext_127)->params_0 = params_22;
    (&kernelContext_127)->atom_0 = atom_22;
    (&kernelContext_127)->work_0 = work_22;
    (&kernelContext_127)->sort_0 = sort_22;
    (&kernelContext_127)->loads_0 = loads_22;
    (&kernelContext_127)->frames_0 = frames_22;
    (&kernelContext_127)->bodies_0 = bodies_22;
    (&kernelContext_127)->chunks_0 = chunks_22;
    (&kernelContext_127)->manifolds_0 = manifolds_22;
    (&kernelContext_127)->bonds_0 = bonds_22;
    (&kernelContext_127)->args_0 = args_22;
    (&kernelContext_127)->info_0 = info_22;
    (&kernelContext_127)->scan_0 = scan_22;
    (&kernelContext_127)->parts_0 = parts_22;
    (&kernelContext_127)->colliders_0 = colliders_22;
    (&kernelContext_127)->collider_info_0 = collider_info_22;
    (&kernelContext_127)->view_chunks_0 = view_chunks_22;
    (&kernelContext_127)->view_0 = view_22;
    (&kernelContext_127)->objects_0 = objects_22;
    (&kernelContext_127)->shot_bodies_0 = shot_bodies_22;
    (&kernelContext_127)->lines_0 = lines_22;
    (&kernelContext_127)->geometry_0 = geometry_22;
    (&kernelContext_127)->shots_0 = shots_22;
    (&kernelContext_127)->lp_0 = lp_22;
    (&kernelContext_127)->ext_0 = ext_23;
    (&kernelContext_127)->engine_contacts_0 = engine_contacts_22;
    (&kernelContext_127)->crush_0 = crush_22;
    (&kernelContext_127)->crush_rw_0 = crush_rw_22;
    (&kernelContext_127)->crush_tab_0 = crush_tab_22;
    (&kernelContext_127)->sw_0 = sw_22;
    threadgroup array<uint, int(1024)> g_scan_22;
    (&kernelContext_127)->g_scan_0 = &g_scan_22;
    threadgroup array<float, int(64)> g_il_best_22;
    (&kernelContext_127)->g_il_best_0 = &g_il_best_22;
    threadgroup array<float, int(256)> g_gi_x_22;
    (&kernelContext_127)->g_gi_x_0 = &g_gi_x_22;
    threadgroup array<float, int(256)> g_gi_m_22;
    (&kernelContext_127)->g_gi_m_0 = &g_gi_m_22;
    threadgroup array<uint, int(1280)> g_gi_lo_22;
    (&kernelContext_127)->g_gi_lo_0 = &g_gi_lo_22;
    threadgroup array<uint, int(1280)> g_gi_hi_22;
    (&kernelContext_127)->g_gi_hi_0 = &g_gi_hi_22;
    uint c_16 = id_19.x;
    bool _S804 = is_root_0(c_16, &kernelContext_127);
    if(!_S804)
    {
        return;
    }
    uint _S805 = body_of_0(c_16, &kernelContext_127);
    uint pb_0 = 7U * _S805;
    uint _S806 = a_sums_0(&kernelContext_127);
    uint at_11 = _S806 + 20U * c_16;
    float _S807 = read64_0(at_11, (&kernelContext_127)->params_0->scale_m_0, &kernelContext_127);
    float _S808 = read64_0(at_11 + 2U, (&kernelContext_127)->params_0->scale_s_0, &kernelContext_127);
    float _S809 = read64_0(at_11 + 4U, (&kernelContext_127)->params_0->scale_s_0, &kernelContext_127);
    float _S810 = read64_0(at_11 + 6U, (&kernelContext_127)->params_0->scale_s_0, &kernelContext_127);
    float3 d_20 = float3(_S808, _S809, _S810) / float3(max(_S807, 1.00000000317107685e-30f)) ;
    float _S811 = read64_0(at_11 + 8U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S812 = read64_0(at_11 + 10U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S813 = read64_0(at_11 + 12U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S814 = read64_0(at_11 + 14U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S815 = read64_0(at_11 + 16U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float _S816 = read64_0(at_11 + 18U, (&kernelContext_127)->params_0->scale_j_0, &kernelContext_127);
    float dd_1 = dot(d_20, d_20);
    float _S817 = d_20.x;
    float _S818 = _S807 * _S817;
    float _S819 = d_20.y;
    float _S820 = _S814 + _S818 * _S819;
    float _S821 = d_20.z;
    float _S822 = _S815 + _S818 * _S821;
    float _S823 = _S816 + _S807 * _S819 * _S821;
    float3 com_1 = (float4(*((&kernelContext_127)->chunks_0+4U * c_16)) ).xyz + d_20;
    thread Quat_0 principal_0;
    thread float3 moments_1;
    principal_axes_0(float3(_S811 - _S807 * (dd_1 - _S817 * _S817), _S820, _S822), float3(_S820, _S812 - _S807 * (dd_1 - _S819 * _S819), _S823), float3(_S822, _S823, _S813 - _S807 * (dd_1 - _S821 * _S821)), &principal_0, &moments_1);
    uint _S824 = a_anchor_0(&kernelContext_127);
    uint _S825 = atomic_load_explicit((&kernelContext_127)->atom_0+(_S824 + c_16), memory_order_relaxed);
    bool anchored_0 = _S825 != 0U;
    thread Quat_0 q_19;
    thread float3 origin_4;
    structure_pose_0(_S805, pb_0, &q_19, &origin_4, &kernelContext_127);
    float3 p_parent_0 = (float4(*((&kernelContext_127)->bodies_0+pb_0)) ).xyz;
    float3 v_parent_0 = (float4(*((&kernelContext_127)->bodies_0+(pb_0 + 3U))) ).xyz;
    float3 w_parent_0 = (float4(*((&kernelContext_127)->bodies_0+(pb_0 + 4U))) ).xyz;
    thread Quat_0 _S826 = q_19;
    float3 _S827 = rotate_0(&_S826, com_1);
    float3 pos_0 = to_rubble_0(origin_4 + _S827);
    thread Quat_0 _S828 = q_19;
    thread Quat_0 _S829 = principal_0;
    Quat_0 _S830 = quat_mul_0(&_S828, &_S829);
    thread Quat_0 _S831 = _S830;
    Quat_0 _S832 = normalized_0(&_S831);
    thread Quat_0 _S833 = _S832;
    Quat_0 _S834 = rot_to_rubble_0(&_S833);
    bool _S835;
    if(anchored_0)
    {
        _S835 = true;
    }
    else
    {
        _S835 = !(_S807 > 0.0f);
    }
    float inv_mass_3;
    if(_S835)
    {
        inv_mass_3 = 0.0f;
    }
    else
    {
        inv_mass_3 = 1.0f / _S807;
    }
    float3 _S836 = float3(0.0f) ;
    float3 inv_inertia_0;
    if(!anchored_0)
    {
        float _S837;
        if((moments_1.x) > 0.0f)
        {
            _S837 = 1.0f / moments_1.x;
        }
        else
        {
            _S837 = 0.0f;
        }
        float _S838;
        if((moments_1.y) > 0.0f)
        {
            _S838 = 1.0f / moments_1.y;
        }
        else
        {
            _S838 = 0.0f;
        }
        float _S839;
        if((moments_1.z) > 0.0f)
        {
            _S839 = 1.0f / moments_1.z;
        }
        else
        {
            _S839 = 0.0f;
        }
        inv_inertia_0 = float3(_S837, _S838, _S839);
    }
    else
    {
        inv_inertia_0 = _S836;
    }
    float3 velocity_0;
    if(anchored_0)
    {
        velocity_0 = _S836;
    }
    else
    {
        velocity_0 = v_parent_0 + cross(w_parent_0, pos_0 - p_parent_0);
    }
    float3 spin_0;
    if(anchored_0)
    {
        spin_0 = _S836;
    }
    else
    {
        spin_0 = w_parent_0;
    }
    uint flags_0;
    if(anchored_0)
    {
        flags_0 = 0U;
    }
    else
    {
        flags_0 = 9U;
    }
    uint _S840 = stage_0(c_16, &kernelContext_127);
    *((&kernelContext_127)->frames_0+_S840) = packed_float4(float4(pos_0, inv_mass_3)) ;
    packed_float4 device* _S841 = (&kernelContext_127)->frames_0+(_S840 + 1U);
    thread Quat_0 _S842 = _S834;
    float4 _S843 = quat_vec_0(&_S842);
    *_S841 = packed_float4(_S843) ;
    *((&kernelContext_127)->frames_0+(_S840 + 2U)) = packed_float4(float4(inv_inertia_0, (as_type<float>((flags_0))))) ;
    *((&kernelContext_127)->frames_0+(_S840 + 3U)) = packed_float4(float4(velocity_0, 0.0f)) ;
    packed_float4 device* _S844 = (&kernelContext_127)->frames_0+(_S840 + 4U);
    uint _S845 = frame_step_0(&kernelContext_127);
    *_S844 = packed_float4(float4(spin_0, (as_type<float>((_S845))))) ;
    *((&kernelContext_127)->frames_0+(_S840 + 5U)) = packed_float4(float4(0.0f) ) ;
    *((&kernelContext_127)->frames_0+(_S840 + 6U)) = packed_float4(float4(0.0f, 0.0f, 0.0f, 1.0f)) ;
    *((&kernelContext_127)->frames_0+(_S840 + 7U)) = packed_float4(float4(com_1, (float4(*((&kernelContext_127)->frames_0+2U * _S805)) ).w)) ;
    packed_float4 device* _S846 = (&kernelContext_127)->frames_0+(_S840 + 8U);
    thread Quat_0 _S847 = principal_0;
    float4 _S848 = quat_vec_0(&_S847);
    *_S846 = packed_float4(_S848) ;
    return;
}

uint f_events_0(KernelContext_0 thread* kernelContext_128)
{
    return 2U * kernelContext_128->params_0->body_count_0 + 9U * kernelContext_128->params_0->chunk_count_0 + 3U * kernelContext_128->params_0->body_count_0;
}

[[kernel]] void fr_commit(uint3 id_20 [[thread_position_in_grid]], FractureParams_0 constant* params_23 [[buffer(0)]], atomic<uint> device* atom_23 [[buffer(5)]], uint device* work_23 [[buffer(4)]], uint device* sort_23 [[buffer(11)]], packed_float4 device* loads_23 [[buffer(12)]], packed_float4 device* frames_23 [[buffer(6)]], packed_float4 device* bodies_23 [[buffer(7)]], packed_float4 device* chunks_23 [[buffer(1)]], Record_natural_0 device* manifolds_23 [[buffer(10)]], packed_uint4 device* bonds_23 [[buffer(2)]], uint device* args_23 [[buffer(13)]], uint device* info_23 [[buffer(15)]], ScanParams_0 constant* scan_23 [[buffer(14)]], packed_float4 device* parts_23 [[buffer(3)]], packed_float4 device* colliders_23 [[buffer(8)]], packed_uint4 device* collider_info_23 [[buffer(9)]], packed_float4 device* view_chunks_23 [[buffer(17)]], ViewParams_0 constant* view_23 [[buffer(16)]], packed_float4 device* objects_23 [[buffer(18)]], uint device* shot_bodies_23 [[buffer(20)]], float device* lines_23 [[buffer(19)]], packed_float4 device* geometry_23 [[buffer(21)]], packed_float4 device* shots_23 [[buffer(22)]], packed_float4 device* lp_23 [[buffer(24)]], packed_float4 device* ext_24 [[buffer(23)]], packed_float4 device* engine_contacts_23 [[buffer(25)]], CrushParams_0 constant* crush_23 [[buffer(28)]], packed_float4 device* crush_rw_23 [[buffer(27)]], packed_float4 device* crush_tab_23 [[buffer(26)]], packed_float4 device* sw_23 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_129;
    (&kernelContext_129)->params_0 = params_23;
    (&kernelContext_129)->atom_0 = atom_23;
    (&kernelContext_129)->work_0 = work_23;
    (&kernelContext_129)->sort_0 = sort_23;
    (&kernelContext_129)->loads_0 = loads_23;
    (&kernelContext_129)->frames_0 = frames_23;
    (&kernelContext_129)->bodies_0 = bodies_23;
    (&kernelContext_129)->chunks_0 = chunks_23;
    (&kernelContext_129)->manifolds_0 = manifolds_23;
    (&kernelContext_129)->bonds_0 = bonds_23;
    (&kernelContext_129)->args_0 = args_23;
    (&kernelContext_129)->info_0 = info_23;
    (&kernelContext_129)->scan_0 = scan_23;
    (&kernelContext_129)->parts_0 = parts_23;
    (&kernelContext_129)->colliders_0 = colliders_23;
    (&kernelContext_129)->collider_info_0 = collider_info_23;
    (&kernelContext_129)->view_chunks_0 = view_chunks_23;
    (&kernelContext_129)->view_0 = view_23;
    (&kernelContext_129)->objects_0 = objects_23;
    (&kernelContext_129)->shot_bodies_0 = shot_bodies_23;
    (&kernelContext_129)->lines_0 = lines_23;
    (&kernelContext_129)->geometry_0 = geometry_23;
    (&kernelContext_129)->shots_0 = shots_23;
    (&kernelContext_129)->lp_0 = lp_23;
    (&kernelContext_129)->ext_0 = ext_24;
    (&kernelContext_129)->engine_contacts_0 = engine_contacts_23;
    (&kernelContext_129)->crush_0 = crush_23;
    (&kernelContext_129)->crush_rw_0 = crush_rw_23;
    (&kernelContext_129)->crush_tab_0 = crush_tab_23;
    (&kernelContext_129)->sw_0 = sw_23;
    threadgroup array<uint, int(1024)> g_scan_23;
    (&kernelContext_129)->g_scan_0 = &g_scan_23;
    threadgroup array<float, int(64)> g_il_best_23;
    (&kernelContext_129)->g_il_best_0 = &g_il_best_23;
    threadgroup array<float, int(256)> g_gi_x_23;
    (&kernelContext_129)->g_gi_x_0 = &g_gi_x_23;
    threadgroup array<float, int(256)> g_gi_m_23;
    (&kernelContext_129)->g_gi_m_0 = &g_gi_m_23;
    threadgroup array<uint, int(1280)> g_gi_lo_23;
    (&kernelContext_129)->g_gi_lo_0 = &g_gi_lo_23;
    threadgroup array<uint, int(1280)> g_gi_hi_23;
    (&kernelContext_129)->g_gi_hi_0 = &g_gi_hi_23;
    uint c_17 = id_20.x;
    bool _S849 = is_root_0(c_17, &kernelContext_129);
    if(!_S849)
    {
        return;
    }
    uint _S850 = w_slot_0(&kernelContext_129);
    uint slot_3 = *((&kernelContext_129)->work_0+(_S850 + c_17));
    uint _S851 = stage_0(c_17, &kernelContext_129);
    uint region_5 = 0U;
    for(;;)
    {
        if(region_5 < 2U)
        {
        }
        else
        {
            break;
        }
        uint w_4 = 0U;
        for(;;)
        {
            if(w_4 < 7U)
            {
            }
            else
            {
                break;
            }
            *((&kernelContext_129)->bodies_0+(7U * (slot_3 + region_5 * (&kernelContext_129)->params_0->max_bodies_0) + w_4)) = packed_float4(float4(*((&kernelContext_129)->frames_0+(_S851 + w_4))) ) ;
            w_4 = w_4 + 1U;
        }
        region_5 = region_5 + 1U;
    }
    uint _S852 = 2U * slot_3;
    uint _S853 = _S851 + 7U;
    *((&kernelContext_129)->frames_0+_S852) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S853)) ) ;
    uint _S854 = _S851 + 8U;
    *((&kernelContext_129)->frames_0+(_S852 + 1U)) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S854)) ) ;
    if(((&kernelContext_129)->params_0->ev_frames_cap_0) != 0U)
    {
        uint _S855 = a_counters_1(&kernelContext_129);
        uint i_12 = atomic_fetch_add_explicit((&kernelContext_129)->atom_0+(_S855 + 22U), 1U, memory_order_relaxed);
        if(i_12 < ((&kernelContext_129)->params_0->ev_frames_cap_0))
        {
            uint _S856 = f_events_0(&kernelContext_129);
            uint at_12 = _S856 + 3U * i_12;
            *((&kernelContext_129)->frames_0+at_12) = packed_float4(float4((as_type<float>((slot_3))), 0.0f, 0.0f, 0.0f)) ;
            *((&kernelContext_129)->frames_0+(at_12 + 1U)) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S853)) ) ;
            *((&kernelContext_129)->frames_0+(at_12 + 2U)) = packed_float4(float4(*((&kernelContext_129)->frames_0+_S854)) ) ;
        }
        else
        {
            uint _S857 = atomic_fetch_or_explicit((&kernelContext_129)->atom_0+(_S855 + 3U), 128U, memory_order_relaxed);
        }
    }
    return;
}

[[kernel]] void fr_reparent(uint3 id_21 [[thread_position_in_grid]], FractureParams_0 constant* params_24 [[buffer(0)]], atomic<uint> device* atom_24 [[buffer(5)]], uint device* work_24 [[buffer(4)]], uint device* sort_24 [[buffer(11)]], packed_float4 device* loads_24 [[buffer(12)]], packed_float4 device* frames_24 [[buffer(6)]], packed_float4 device* bodies_24 [[buffer(7)]], packed_float4 device* chunks_24 [[buffer(1)]], Record_natural_0 device* manifolds_24 [[buffer(10)]], packed_uint4 device* bonds_24 [[buffer(2)]], uint device* args_24 [[buffer(13)]], uint device* info_24 [[buffer(15)]], ScanParams_0 constant* scan_24 [[buffer(14)]], packed_float4 device* parts_24 [[buffer(3)]], packed_float4 device* colliders_24 [[buffer(8)]], packed_uint4 device* collider_info_24 [[buffer(9)]], packed_float4 device* view_chunks_24 [[buffer(17)]], ViewParams_0 constant* view_24 [[buffer(16)]], packed_float4 device* objects_24 [[buffer(18)]], uint device* shot_bodies_24 [[buffer(20)]], float device* lines_24 [[buffer(19)]], packed_float4 device* geometry_24 [[buffer(21)]], packed_float4 device* shots_24 [[buffer(22)]], packed_float4 device* lp_24 [[buffer(24)]], packed_float4 device* ext_25 [[buffer(23)]], packed_float4 device* engine_contacts_24 [[buffer(25)]], CrushParams_0 constant* crush_24 [[buffer(28)]], packed_float4 device* crush_rw_24 [[buffer(27)]], packed_float4 device* crush_tab_24 [[buffer(26)]], packed_float4 device* sw_24 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_130;
    (&kernelContext_130)->params_0 = params_24;
    (&kernelContext_130)->atom_0 = atom_24;
    (&kernelContext_130)->work_0 = work_24;
    (&kernelContext_130)->sort_0 = sort_24;
    (&kernelContext_130)->loads_0 = loads_24;
    (&kernelContext_130)->frames_0 = frames_24;
    (&kernelContext_130)->bodies_0 = bodies_24;
    (&kernelContext_130)->chunks_0 = chunks_24;
    (&kernelContext_130)->manifolds_0 = manifolds_24;
    (&kernelContext_130)->bonds_0 = bonds_24;
    (&kernelContext_130)->args_0 = args_24;
    (&kernelContext_130)->info_0 = info_24;
    (&kernelContext_130)->scan_0 = scan_24;
    (&kernelContext_130)->parts_0 = parts_24;
    (&kernelContext_130)->colliders_0 = colliders_24;
    (&kernelContext_130)->collider_info_0 = collider_info_24;
    (&kernelContext_130)->view_chunks_0 = view_chunks_24;
    (&kernelContext_130)->view_0 = view_24;
    (&kernelContext_130)->objects_0 = objects_24;
    (&kernelContext_130)->shot_bodies_0 = shot_bodies_24;
    (&kernelContext_130)->lines_0 = lines_24;
    (&kernelContext_130)->geometry_0 = geometry_24;
    (&kernelContext_130)->shots_0 = shots_24;
    (&kernelContext_130)->lp_0 = lp_24;
    (&kernelContext_130)->ext_0 = ext_25;
    (&kernelContext_130)->engine_contacts_0 = engine_contacts_24;
    (&kernelContext_130)->crush_0 = crush_24;
    (&kernelContext_130)->crush_rw_0 = crush_rw_24;
    (&kernelContext_130)->crush_tab_0 = crush_tab_24;
    (&kernelContext_130)->sw_0 = sw_24;
    threadgroup array<uint, int(1024)> g_scan_24;
    (&kernelContext_130)->g_scan_0 = &g_scan_24;
    threadgroup array<float, int(64)> g_il_best_24;
    (&kernelContext_130)->g_il_best_0 = &g_il_best_24;
    threadgroup array<float, int(256)> g_gi_x_24;
    (&kernelContext_130)->g_gi_x_0 = &g_gi_x_24;
    threadgroup array<float, int(256)> g_gi_m_24;
    (&kernelContext_130)->g_gi_m_0 = &g_gi_m_24;
    threadgroup array<uint, int(1280)> g_gi_lo_24;
    (&kernelContext_130)->g_gi_lo_0 = &g_gi_lo_24;
    threadgroup array<uint, int(1280)> g_gi_hi_24;
    (&kernelContext_130)->g_gi_hi_0 = &g_gi_hi_24;
    uint c_18 = id_21.x;
    bool _S858 = live_0(c_18, &kernelContext_130);
    bool _S859;
    if(!_S858)
    {
        _S859 = true;
    }
    else
    {
        uint _S860 = body_of_0(c_18, &kernelContext_130);
        bool _S861 = dirty_0(_S860, &kernelContext_130);
        _S859 = !_S861;
    }
    if(_S859)
    {
        return;
    }
    uint _S862 = w_label_0(&kernelContext_130);
    uint device* _S863 = (&kernelContext_130)->work_0+(_S862 + c_18);
    uint r_24 = *_S863;
    uint _S864 = w_slot_0(&kernelContext_130);
    uint device* _S865 = (&kernelContext_130)->work_0+(_S864 + *_S863);
    uint slot_4 = *_S865;
    uint _S866 = body_of_0(c_18, &kernelContext_130);
    if((*_S865) != _S866)
    {
        _S859 = ((&kernelContext_130)->params_0->ev_moved_cap_0) != 0U;
    }
    else
    {
        _S859 = false;
    }
    if(_S859)
    {
        uint _S867 = a_counters_1(&kernelContext_130);
        uint i_13 = atomic_fetch_add_explicit((&kernelContext_130)->atom_0+(_S867 + 21U), 1U, memory_order_relaxed);
        if(i_13 < ((&kernelContext_130)->params_0->ev_moved_cap_0))
        {
            uint _S868 = a_moved_0(&kernelContext_130);
            uint _S869 = _S868 + 2U * i_13;
            atomic_store_explicit((&kernelContext_130)->atom_0+_S869, c_18, memory_order_relaxed);
            atomic_store_explicit((&kernelContext_130)->atom_0+(_S869 + 1U), slot_4, memory_order_relaxed);
        }
        else
        {
            uint _S870 = atomic_fetch_or_explicit((&kernelContext_130)->atom_0+(_S867 + 3U), 128U, memory_order_relaxed);
        }
    }
    *((&kernelContext_130)->work_0+(w_body_0() + c_18)) = slot_4;
    uint _S871 = 2U * slot_4;
    float3 _S872 = (float4(*((&kernelContext_130)->frames_0+_S871)) ).xyz;
    thread Quat_0 _S873 = quat_of_0(float4(*((&kernelContext_130)->frames_0+(_S871 + 1U))) );
    Quat_0 _S874 = conj_0(&_S873);
    float inv_mass_4 = (float4(*((&kernelContext_130)->bodies_0+7U * slot_4)) ).w;
    float _S875;
    if(inv_mass_4 > 0.0f)
    {
        _S875 = 1.0f / inv_mass_4;
    }
    else
    {
        _S875 = float_bits_0(2139095040U);
    }
    float4 _S876 = float4(*((&kernelContext_130)->chunks_0+(4U * c_18 + 2U))) ;
    uint first_1 = (as_type<uint>((_S876.z)));
    uint _S877 = (as_type<uint>((_S876.w)));
    float4 _S878 = float4(*((&kernelContext_130)->chunks_0+(4U * r_24 + 3U))) ;
    uint p_13 = first_1;
    for(;;)
    {
        if(p_13 < (first_1 + _S877))
        {
        }
        else
        {
            break;
        }
        uint _S879 = 2U * p_13;
        float4 _S880 = float4(*((&kernelContext_130)->parts_0+_S879)) ;
        uint col_0 = (as_type<uint>((_S880.w)));
        Quat_0 rot_1 = quat_of_0(float4(*((&kernelContext_130)->parts_0+(_S879 + 1U))) );
        uint _S881 = 4U * col_0;
        float4 _S882 = float4(*((&kernelContext_130)->colliders_0+_S881)) ;
        *((&kernelContext_130)->colliders_0+_S881) = packed_float4(float4((as_type<float>((slot_4))), _S882.y, _S882.z, _S882.w)) ;
        uint _S883 = _S881 + 1U;
        packed_float4 device* _S884 = (&kernelContext_130)->colliders_0+_S883;
        float3 _S885 = _S880.xyz - _S872;
        thread Quat_0 _S886 = _S874;
        float3 _S887 = rotate_0(&_S886, _S885);
        *_S884 = packed_float4(float4(_S887, (float4(*((&kernelContext_130)->colliders_0+_S883)) ).w)) ;
        packed_float4 device* _S888 = (&kernelContext_130)->colliders_0+(_S881 + 2U);
        thread Quat_0 _S889 = _S874;
        thread Quat_0 _S890 = rot_1;
        Quat_0 _S891 = quat_mul_0(&_S889, &_S890);
        thread Quat_0 _S892 = _S891;
        Quat_0 _S893 = normalized_0(&_S892);
        thread Quat_0 _S894 = _S893;
        float4 _S895 = quat_vec_0(&_S894);
        *_S888 = packed_float4(_S895) ;
        uint _S896 = 2U * col_0;
        uint4 _S897 = uint4(*((&kernelContext_130)->collider_info_0+_S896)) ;
        *((&kernelContext_130)->collider_info_0+_S896) = packed_uint4(uint4(_S897.x, slot_4, _S897.z, _S897.w)) ;
        *((&kernelContext_130)->collider_info_0+(_S896 + 1U)) = packed_uint4(uint4((as_type<uint>((_S875))), (as_type<uint>((_S878.x))), (as_type<uint>((_S878.w))), 0U)) ;
        p_13 = p_13 + 1U;
    }
    return;
}

[[kernel]] void fr_body_clear(uint3 id_22 [[thread_position_in_grid]], FractureParams_0 constant* params_25 [[buffer(0)]], atomic<uint> device* atom_25 [[buffer(5)]], uint device* work_25 [[buffer(4)]], uint device* sort_25 [[buffer(11)]], packed_float4 device* loads_25 [[buffer(12)]], packed_float4 device* frames_25 [[buffer(6)]], packed_float4 device* bodies_25 [[buffer(7)]], packed_float4 device* chunks_25 [[buffer(1)]], Record_natural_0 device* manifolds_25 [[buffer(10)]], packed_uint4 device* bonds_25 [[buffer(2)]], uint device* args_25 [[buffer(13)]], uint device* info_25 [[buffer(15)]], ScanParams_0 constant* scan_25 [[buffer(14)]], packed_float4 device* parts_25 [[buffer(3)]], packed_float4 device* colliders_25 [[buffer(8)]], packed_uint4 device* collider_info_25 [[buffer(9)]], packed_float4 device* view_chunks_25 [[buffer(17)]], ViewParams_0 constant* view_25 [[buffer(16)]], packed_float4 device* objects_25 [[buffer(18)]], uint device* shot_bodies_25 [[buffer(20)]], float device* lines_25 [[buffer(19)]], packed_float4 device* geometry_25 [[buffer(21)]], packed_float4 device* shots_25 [[buffer(22)]], packed_float4 device* lp_25 [[buffer(24)]], packed_float4 device* ext_26 [[buffer(23)]], packed_float4 device* engine_contacts_25 [[buffer(25)]], CrushParams_0 constant* crush_25 [[buffer(28)]], packed_float4 device* crush_rw_25 [[buffer(27)]], packed_float4 device* crush_tab_25 [[buffer(26)]], packed_float4 device* sw_25 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_131;
    (&kernelContext_131)->params_0 = params_25;
    (&kernelContext_131)->atom_0 = atom_25;
    (&kernelContext_131)->work_0 = work_25;
    (&kernelContext_131)->sort_0 = sort_25;
    (&kernelContext_131)->loads_0 = loads_25;
    (&kernelContext_131)->frames_0 = frames_25;
    (&kernelContext_131)->bodies_0 = bodies_25;
    (&kernelContext_131)->chunks_0 = chunks_25;
    (&kernelContext_131)->manifolds_0 = manifolds_25;
    (&kernelContext_131)->bonds_0 = bonds_25;
    (&kernelContext_131)->args_0 = args_25;
    (&kernelContext_131)->info_0 = info_25;
    (&kernelContext_131)->scan_0 = scan_25;
    (&kernelContext_131)->parts_0 = parts_25;
    (&kernelContext_131)->colliders_0 = colliders_25;
    (&kernelContext_131)->collider_info_0 = collider_info_25;
    (&kernelContext_131)->view_chunks_0 = view_chunks_25;
    (&kernelContext_131)->view_0 = view_25;
    (&kernelContext_131)->objects_0 = objects_25;
    (&kernelContext_131)->shot_bodies_0 = shot_bodies_25;
    (&kernelContext_131)->lines_0 = lines_25;
    (&kernelContext_131)->geometry_0 = geometry_25;
    (&kernelContext_131)->shots_0 = shots_25;
    (&kernelContext_131)->lp_0 = lp_25;
    (&kernelContext_131)->ext_0 = ext_26;
    (&kernelContext_131)->engine_contacts_0 = engine_contacts_25;
    (&kernelContext_131)->crush_0 = crush_25;
    (&kernelContext_131)->crush_rw_0 = crush_rw_25;
    (&kernelContext_131)->crush_tab_0 = crush_tab_25;
    (&kernelContext_131)->sw_0 = sw_25;
    threadgroup array<uint, int(1024)> g_scan_25;
    (&kernelContext_131)->g_scan_0 = &g_scan_25;
    threadgroup array<float, int(64)> g_il_best_25;
    (&kernelContext_131)->g_il_best_0 = &g_il_best_25;
    threadgroup array<float, int(256)> g_gi_x_25;
    (&kernelContext_131)->g_gi_x_0 = &g_gi_x_25;
    threadgroup array<float, int(256)> g_gi_m_25;
    (&kernelContext_131)->g_gi_m_0 = &g_gi_m_25;
    threadgroup array<uint, int(1280)> g_gi_lo_25;
    (&kernelContext_131)->g_gi_lo_0 = &g_gi_lo_25;
    threadgroup array<uint, int(1280)> g_gi_hi_25;
    (&kernelContext_131)->g_gi_hi_0 = &g_gi_hi_25;
    uint s_10 = id_22.x;
    if(s_10 >= (params_25->body_count_0))
    {
        return;
    }
    uint _S898 = a_dirty_0(&kernelContext_131);
    atomic_store_explicit((&kernelContext_131)->atom_0+(_S898 + s_10), 0U, memory_order_relaxed);
    return;
}

float3 slot_color_0(uint slot_5)
{
    float h_5 = fract(float(slot_5) * 0.6180340051651001f) * 6.0f;
    float f_8 = fract(h_5);
    float q_20 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * f_8);
    float t_10 = 0.92000001668930054f * (1.0f - 0.62000000476837158f * (1.0f - f_8));
    uint k_25 = uint(h_5);
    float3 _S899;
    if(k_25 == 0U)
    {
        _S899 = float3(0.92000001668930054f, t_10, 0.34959998726844788f);
    }
    else
    {
        if(k_25 == 1U)
        {
            _S899 = float3(q_20, 0.92000001668930054f, 0.34959998726844788f);
        }
        else
        {
            if(k_25 == 2U)
            {
                _S899 = float3(0.34959998726844788f, 0.92000001668930054f, t_10);
            }
            else
            {
                if(k_25 == 3U)
                {
                    _S899 = float3(0.34959998726844788f, q_20, 0.92000001668930054f);
                }
                else
                {
                    if(k_25 == 4U)
                    {
                        _S899 = float3(t_10, 0.34959998726844788f, 0.92000001668930054f);
                    }
                    else
                    {
                        _S899 = float3(0.92000001668930054f, 0.34959998726844788f, q_20);
                    }
                }
            }
        }
    }
    return _S899;
}

void write_object_0(uint o_4, const Quat_0 thread* q_21, float3 t_11, float4 color_0, KernelContext_0 thread* kernelContext_132)
{
    float3 _S900 = rotate_0(q_21, float3(1.0f, 0.0f, 0.0f));
    float3 _S901 = rotate_0(q_21, float3(0.0f, 1.0f, 0.0f));
    float3 _S902 = rotate_0(q_21, float3(0.0f, 0.0f, 1.0f));
    uint _S903 = 4U * o_4;
    *(kernelContext_132->objects_0+_S903) = packed_float4(float4(_S900.x, _S901.x, _S902.x, t_11.x)) ;
    *(kernelContext_132->objects_0+(_S903 + 1U)) = packed_float4(float4(_S900.y, _S901.y, _S902.y, t_11.y)) ;
    *(kernelContext_132->objects_0+(_S903 + 2U)) = packed_float4(float4(_S900.z, _S901.z, _S902.z, t_11.z)) ;
    *(kernelContext_132->objects_0+(_S903 + 3U)) = packed_float4(color_0) ;
    return;
}

[[kernel]] void fr_view_chunks(uint3 id_23 [[thread_position_in_grid]], FractureParams_0 constant* params_26 [[buffer(0)]], atomic<uint> device* atom_26 [[buffer(5)]], uint device* work_26 [[buffer(4)]], uint device* sort_26 [[buffer(11)]], packed_float4 device* loads_26 [[buffer(12)]], packed_float4 device* frames_26 [[buffer(6)]], packed_float4 device* bodies_26 [[buffer(7)]], packed_float4 device* chunks_26 [[buffer(1)]], Record_natural_0 device* manifolds_26 [[buffer(10)]], packed_uint4 device* bonds_26 [[buffer(2)]], uint device* args_26 [[buffer(13)]], uint device* info_26 [[buffer(15)]], ScanParams_0 constant* scan_26 [[buffer(14)]], packed_float4 device* parts_26 [[buffer(3)]], packed_float4 device* colliders_26 [[buffer(8)]], packed_uint4 device* collider_info_26 [[buffer(9)]], packed_float4 device* view_chunks_26 [[buffer(17)]], ViewParams_0 constant* view_26 [[buffer(16)]], packed_float4 device* objects_26 [[buffer(18)]], uint device* shot_bodies_26 [[buffer(20)]], float device* lines_26 [[buffer(19)]], packed_float4 device* geometry_26 [[buffer(21)]], packed_float4 device* shots_26 [[buffer(22)]], packed_float4 device* lp_26 [[buffer(24)]], packed_float4 device* ext_27 [[buffer(23)]], packed_float4 device* engine_contacts_26 [[buffer(25)]], CrushParams_0 constant* crush_26 [[buffer(28)]], packed_float4 device* crush_rw_26 [[buffer(27)]], packed_float4 device* crush_tab_26 [[buffer(26)]], packed_float4 device* sw_26 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_133;
    (&kernelContext_133)->params_0 = params_26;
    (&kernelContext_133)->atom_0 = atom_26;
    (&kernelContext_133)->work_0 = work_26;
    (&kernelContext_133)->sort_0 = sort_26;
    (&kernelContext_133)->loads_0 = loads_26;
    (&kernelContext_133)->frames_0 = frames_26;
    (&kernelContext_133)->bodies_0 = bodies_26;
    (&kernelContext_133)->chunks_0 = chunks_26;
    (&kernelContext_133)->manifolds_0 = manifolds_26;
    (&kernelContext_133)->bonds_0 = bonds_26;
    (&kernelContext_133)->args_0 = args_26;
    (&kernelContext_133)->info_0 = info_26;
    (&kernelContext_133)->scan_0 = scan_26;
    (&kernelContext_133)->parts_0 = parts_26;
    (&kernelContext_133)->colliders_0 = colliders_26;
    (&kernelContext_133)->collider_info_0 = collider_info_26;
    (&kernelContext_133)->view_chunks_0 = view_chunks_26;
    (&kernelContext_133)->view_0 = view_26;
    (&kernelContext_133)->objects_0 = objects_26;
    (&kernelContext_133)->shot_bodies_0 = shot_bodies_26;
    (&kernelContext_133)->lines_0 = lines_26;
    (&kernelContext_133)->geometry_0 = geometry_26;
    (&kernelContext_133)->shots_0 = shots_26;
    (&kernelContext_133)->lp_0 = lp_26;
    (&kernelContext_133)->ext_0 = ext_27;
    (&kernelContext_133)->engine_contacts_0 = engine_contacts_26;
    (&kernelContext_133)->crush_0 = crush_26;
    (&kernelContext_133)->crush_rw_0 = crush_rw_26;
    (&kernelContext_133)->crush_tab_0 = crush_tab_26;
    (&kernelContext_133)->sw_0 = sw_26;
    threadgroup array<uint, int(1024)> g_scan_26;
    (&kernelContext_133)->g_scan_0 = &g_scan_26;
    threadgroup array<float, int(64)> g_il_best_26;
    (&kernelContext_133)->g_il_best_0 = &g_il_best_26;
    threadgroup array<float, int(256)> g_gi_x_26;
    (&kernelContext_133)->g_gi_x_0 = &g_gi_x_26;
    threadgroup array<float, int(256)> g_gi_m_26;
    (&kernelContext_133)->g_gi_m_0 = &g_gi_m_26;
    threadgroup array<uint, int(1280)> g_gi_lo_26;
    (&kernelContext_133)->g_gi_lo_0 = &g_gi_lo_26;
    threadgroup array<uint, int(1280)> g_gi_hi_26;
    (&kernelContext_133)->g_gi_hi_0 = &g_gi_hi_26;
    uint k_26 = id_23.x;
    bool _S904 = live_0(k_26, &kernelContext_133);
    if(!_S904)
    {
        return;
    }
    uint _S905 = 3U * k_26;
    float4 _S906 = float4(*((&kernelContext_133)->view_chunks_0+_S905)) ;
    uint _S907 = (as_type<uint>((_S906.w)));
    if(_S907 == 4294967295U)
    {
        return;
    }
    uint _S908 = body_of_0(k_26, &kernelContext_133);
    uint b_37 = 7U * _S908;
    thread Quat_0 q_22;
    thread float3 origin_5;
    structure_pose_0(_S908, b_37, &q_22, &origin_5, &kernelContext_133);
    uint _S909 = _S905 + 2U;
    float3 base_2 = (float4(*((&kernelContext_133)->view_chunks_0+_S909)) ).xyz;
    bool fixed_0 = ((float4(*((&kernelContext_133)->bodies_0+b_37)) ).w) == 0.0f;
    bool _S910;
    if(((&kernelContext_133)->view_0->mode_0) == 0U)
    {
        _S910 = true;
    }
    else
    {
        _S910 = ((&kernelContext_133)->view_0->mode_0) == 3U;
    }
    float surface_0;
    if(_S910)
    {
        surface_0 = max((float4(*((&kernelContext_133)->view_chunks_0+_S909)) ).w, 1.0f);
    }
    else
    {
        surface_0 = 1.0f;
    }
    float3 color_1;
    if(((&kernelContext_133)->view_0->mode_0) == 1U)
    {
        float _S911 = max(length((float4(*((&kernelContext_133)->bodies_0+(b_37 + 3U))) ).xyz), length((float4(*((&kernelContext_133)->bodies_0+(b_37 + 4U))) ).xyz));
        if(fixed_0)
        {
            color_1 = float3(0.44999998807907104f, 0.44999998807907104f, 0.47999998927116394f);
        }
        else
        {
            if(_S911 > ((&kernelContext_133)->view_0->rest_speed_0))
            {
                color_1 = float3(1.0f, 0.44999998807907104f, 0.11999999731779099f);
            }
            else
            {
                color_1 = float3(0.25f, 0.44999998807907104f, 0.85000002384185791f);
            }
        }
    }
    else
    {
        if(((&kernelContext_133)->view_0->mode_0) == 2U)
        {
            color_1 = slot_color_0(_S908);
        }
        else
        {
            if(((&kernelContext_133)->view_0->mode_0) == 3U)
            {
                color_1 = base_2;
            }
            else
            {
                if(fixed_0)
                {
                    color_1 = base_2;
                }
                else
                {
                    color_1 = float3(0.44999998807907104f)  * base_2 + float3(0.55000001192092896f)  * slot_color_0(_S908);
                }
            }
        }
    }
    Quat_0 _S912 = quat_of_0(float4(*((&kernelContext_133)->view_chunks_0+(_S905 + 1U))) );
    thread Quat_0 _S913 = q_22;
    thread Quat_0 _S914 = _S912;
    Quat_0 _S915 = quat_mul_0(&_S913, &_S914);
    thread Quat_0 _S916 = _S915;
    Quat_0 _S917 = normalized_0(&_S916);
    float3 _S918 = _S906.xyz;
    thread Quat_0 _S919 = q_22;
    float3 _S920 = rotate_0(&_S919, _S918);
    float3 _S921 = origin_5 + _S920;
    float4 _S922 = float4(color_1, surface_0);
    thread Quat_0 _S923 = _S917;
    write_object_0(_S907, &_S923, _S921, _S922, &kernelContext_133);
    return;
}

[[kernel]] void fr_view_shots(uint3 id_24 [[thread_position_in_grid]], FractureParams_0 constant* params_27 [[buffer(0)]], atomic<uint> device* atom_27 [[buffer(5)]], uint device* work_27 [[buffer(4)]], uint device* sort_27 [[buffer(11)]], packed_float4 device* loads_27 [[buffer(12)]], packed_float4 device* frames_27 [[buffer(6)]], packed_float4 device* bodies_27 [[buffer(7)]], packed_float4 device* chunks_27 [[buffer(1)]], Record_natural_0 device* manifolds_27 [[buffer(10)]], packed_uint4 device* bonds_27 [[buffer(2)]], uint device* args_27 [[buffer(13)]], uint device* info_27 [[buffer(15)]], ScanParams_0 constant* scan_27 [[buffer(14)]], packed_float4 device* parts_27 [[buffer(3)]], packed_float4 device* colliders_27 [[buffer(8)]], packed_uint4 device* collider_info_27 [[buffer(9)]], packed_float4 device* view_chunks_27 [[buffer(17)]], ViewParams_0 constant* view_27 [[buffer(16)]], packed_float4 device* objects_27 [[buffer(18)]], uint device* shot_bodies_27 [[buffer(20)]], float device* lines_27 [[buffer(19)]], packed_float4 device* geometry_27 [[buffer(21)]], packed_float4 device* shots_27 [[buffer(22)]], packed_float4 device* lp_27 [[buffer(24)]], packed_float4 device* ext_28 [[buffer(23)]], packed_float4 device* engine_contacts_27 [[buffer(25)]], CrushParams_0 constant* crush_27 [[buffer(28)]], packed_float4 device* crush_rw_27 [[buffer(27)]], packed_float4 device* crush_tab_27 [[buffer(26)]], packed_float4 device* sw_27 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_134;
    (&kernelContext_134)->params_0 = params_27;
    (&kernelContext_134)->atom_0 = atom_27;
    (&kernelContext_134)->work_0 = work_27;
    (&kernelContext_134)->sort_0 = sort_27;
    (&kernelContext_134)->loads_0 = loads_27;
    (&kernelContext_134)->frames_0 = frames_27;
    (&kernelContext_134)->bodies_0 = bodies_27;
    (&kernelContext_134)->chunks_0 = chunks_27;
    (&kernelContext_134)->manifolds_0 = manifolds_27;
    (&kernelContext_134)->bonds_0 = bonds_27;
    (&kernelContext_134)->args_0 = args_27;
    (&kernelContext_134)->info_0 = info_27;
    (&kernelContext_134)->scan_0 = scan_27;
    (&kernelContext_134)->parts_0 = parts_27;
    (&kernelContext_134)->colliders_0 = colliders_27;
    (&kernelContext_134)->collider_info_0 = collider_info_27;
    (&kernelContext_134)->view_chunks_0 = view_chunks_27;
    (&kernelContext_134)->view_0 = view_27;
    (&kernelContext_134)->objects_0 = objects_27;
    (&kernelContext_134)->shot_bodies_0 = shot_bodies_27;
    (&kernelContext_134)->lines_0 = lines_27;
    (&kernelContext_134)->geometry_0 = geometry_27;
    (&kernelContext_134)->shots_0 = shots_27;
    (&kernelContext_134)->lp_0 = lp_27;
    (&kernelContext_134)->ext_0 = ext_28;
    (&kernelContext_134)->engine_contacts_0 = engine_contacts_27;
    (&kernelContext_134)->crush_0 = crush_27;
    (&kernelContext_134)->crush_rw_0 = crush_rw_27;
    (&kernelContext_134)->crush_tab_0 = crush_tab_27;
    (&kernelContext_134)->sw_0 = sw_27;
    threadgroup array<uint, int(1024)> g_scan_27;
    (&kernelContext_134)->g_scan_0 = &g_scan_27;
    threadgroup array<float, int(64)> g_il_best_27;
    (&kernelContext_134)->g_il_best_0 = &g_il_best_27;
    threadgroup array<float, int(256)> g_gi_x_27;
    (&kernelContext_134)->g_gi_x_0 = &g_gi_x_27;
    threadgroup array<float, int(256)> g_gi_m_27;
    (&kernelContext_134)->g_gi_m_0 = &g_gi_m_27;
    threadgroup array<uint, int(1280)> g_gi_lo_27;
    (&kernelContext_134)->g_gi_lo_0 = &g_gi_lo_27;
    threadgroup array<uint, int(1280)> g_gi_hi_27;
    (&kernelContext_134)->g_gi_hi_0 = &g_gi_hi_27;
    uint i_14 = id_24.x;
    if(i_14 >= (view_27->shot_count_1))
    {
        return;
    }
    uint b_38 = 7U * (&kernelContext_134)->shot_bodies_0[i_14];
    uint o_5 = (&kernelContext_134)->view_0->impactor_base_0 + i_14;
    if(((float4(*((&kernelContext_134)->bodies_0+b_38)) ).w) == 0.0f)
    {
        uint w_5 = 0U;
        for(;;)
        {
            if(w_5 < 4U)
            {
            }
            else
            {
                break;
            }
            *((&kernelContext_134)->objects_0+(4U * o_5 + w_5)) = packed_float4(float4(0.0f) ) ;
            w_5 = w_5 + 1U;
        }
        return;
    }
    thread Quat_0 _S924 = quat_of_0(float4(*((&kernelContext_134)->bodies_0+(b_38 + 1U))) );
    Quat_0 _S925 = rot_from_rubble_0(&_S924);
    float3 _S926 = from_rubble_0((float4(*((&kernelContext_134)->bodies_0+b_38)) ).xyz);
    float4 _S927 = float4(0.30000001192092896f, 0.31000000238418579f, 0.34000000357627869f, 4.0f);
    thread Quat_0 _S928 = _S925;
    write_object_0(o_5, &_S928, _S926, _S927, &kernelContext_134);
    return;
}

float3 chunk_world_0(uint k_27, KernelContext_0 thread* kernelContext_135)
{
    uint _S929 = body_of_0(k_27, kernelContext_135);
    thread Quat_0 q_23;
    thread float3 origin_6;
    structure_pose_0(_S929, 7U * _S929, &q_23, &origin_6, kernelContext_135);
    float3 _S930 = (float4(*(kernelContext_135->view_chunks_0+3U * k_27)) ).xyz;
    thread Quat_0 _S931 = q_23;
    float3 _S932 = rotate_0(&_S931, _S930);
    return origin_6 + _S932;
}

void write_line_vertex_0(uint v_15, float3 p_14, KernelContext_0 thread* kernelContext_136)
{
    uint _S933 = 7U * v_15;
    *(kernelContext_136->lines_0+_S933) = p_14.x;
    *(kernelContext_136->lines_0+(_S933 + 1U)) = p_14.y;
    *(kernelContext_136->lines_0+(_S933 + 2U)) = p_14.z;
    *(kernelContext_136->lines_0+(_S933 + 3U)) = 1.0f;
    *(kernelContext_136->lines_0+(_S933 + 4U)) = 0.86000001430511475f;
    *(kernelContext_136->lines_0+(_S933 + 5U)) = 0.25f;
    *(kernelContext_136->lines_0+(_S933 + 6U)) = 1.0f;
    return;
}

[[kernel]] void fr_view_bonds(uint3 id_25 [[thread_position_in_grid]], FractureParams_0 constant* params_28 [[buffer(0)]], atomic<uint> device* atom_28 [[buffer(5)]], uint device* work_28 [[buffer(4)]], uint device* sort_28 [[buffer(11)]], packed_float4 device* loads_28 [[buffer(12)]], packed_float4 device* frames_28 [[buffer(6)]], packed_float4 device* bodies_28 [[buffer(7)]], packed_float4 device* chunks_28 [[buffer(1)]], Record_natural_0 device* manifolds_28 [[buffer(10)]], packed_uint4 device* bonds_28 [[buffer(2)]], uint device* args_28 [[buffer(13)]], uint device* info_28 [[buffer(15)]], ScanParams_0 constant* scan_28 [[buffer(14)]], packed_float4 device* parts_28 [[buffer(3)]], packed_float4 device* colliders_28 [[buffer(8)]], packed_uint4 device* collider_info_28 [[buffer(9)]], packed_float4 device* view_chunks_28 [[buffer(17)]], ViewParams_0 constant* view_28 [[buffer(16)]], packed_float4 device* objects_28 [[buffer(18)]], uint device* shot_bodies_28 [[buffer(20)]], float device* lines_28 [[buffer(19)]], packed_float4 device* geometry_28 [[buffer(21)]], packed_float4 device* shots_28 [[buffer(22)]], packed_float4 device* lp_28 [[buffer(24)]], packed_float4 device* ext_29 [[buffer(23)]], packed_float4 device* engine_contacts_28 [[buffer(25)]], CrushParams_0 constant* crush_28 [[buffer(28)]], packed_float4 device* crush_rw_28 [[buffer(27)]], packed_float4 device* crush_tab_28 [[buffer(26)]], packed_float4 device* sw_28 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_137;
    (&kernelContext_137)->params_0 = params_28;
    (&kernelContext_137)->atom_0 = atom_28;
    (&kernelContext_137)->work_0 = work_28;
    (&kernelContext_137)->sort_0 = sort_28;
    (&kernelContext_137)->loads_0 = loads_28;
    (&kernelContext_137)->frames_0 = frames_28;
    (&kernelContext_137)->bodies_0 = bodies_28;
    (&kernelContext_137)->chunks_0 = chunks_28;
    (&kernelContext_137)->manifolds_0 = manifolds_28;
    (&kernelContext_137)->bonds_0 = bonds_28;
    (&kernelContext_137)->args_0 = args_28;
    (&kernelContext_137)->info_0 = info_28;
    (&kernelContext_137)->scan_0 = scan_28;
    (&kernelContext_137)->parts_0 = parts_28;
    (&kernelContext_137)->colliders_0 = colliders_28;
    (&kernelContext_137)->collider_info_0 = collider_info_28;
    (&kernelContext_137)->view_chunks_0 = view_chunks_28;
    (&kernelContext_137)->view_0 = view_28;
    (&kernelContext_137)->objects_0 = objects_28;
    (&kernelContext_137)->shot_bodies_0 = shot_bodies_28;
    (&kernelContext_137)->lines_0 = lines_28;
    (&kernelContext_137)->geometry_0 = geometry_28;
    (&kernelContext_137)->shots_0 = shots_28;
    (&kernelContext_137)->lp_0 = lp_28;
    (&kernelContext_137)->ext_0 = ext_29;
    (&kernelContext_137)->engine_contacts_0 = engine_contacts_28;
    (&kernelContext_137)->crush_0 = crush_28;
    (&kernelContext_137)->crush_rw_0 = crush_rw_28;
    (&kernelContext_137)->crush_tab_0 = crush_tab_28;
    (&kernelContext_137)->sw_0 = sw_28;
    threadgroup array<uint, int(1024)> g_scan_28;
    (&kernelContext_137)->g_scan_0 = &g_scan_28;
    threadgroup array<float, int(64)> g_il_best_28;
    (&kernelContext_137)->g_il_best_0 = &g_il_best_28;
    threadgroup array<float, int(256)> g_gi_x_28;
    (&kernelContext_137)->g_gi_x_0 = &g_gi_x_28;
    threadgroup array<float, int(256)> g_gi_m_28;
    (&kernelContext_137)->g_gi_m_0 = &g_gi_m_28;
    threadgroup array<uint, int(1280)> g_gi_lo_28;
    (&kernelContext_137)->g_gi_lo_0 = &g_gi_lo_28;
    threadgroup array<uint, int(1280)> g_gi_hi_28;
    (&kernelContext_137)->g_gi_hi_0 = &g_gi_hi_28;
    uint i_15 = id_25.x;
    if(i_15 >= (params_28->bond_used_0))
    {
        return;
    }
    uint4 _S934 = uint4(*((&kernelContext_137)->bonds_0+i_15)) ;
    float3 _S935 = chunk_world_0(_S934.x, &kernelContext_137);
    uint _S936 = w_alive_0(&kernelContext_137);
    float3 b_39;
    if((*((&kernelContext_137)->work_0+(_S936 + i_15))) != 0U)
    {
        float3 _S937 = chunk_world_0(_S934.y, &kernelContext_137);
        b_39 = _S937;
    }
    else
    {
        b_39 = _S935;
    }
    uint _S938 = 2U * i_15;
    write_line_vertex_0(_S938, _S935, &kernelContext_137);
    write_line_vertex_0(_S938 + 1U, b_39, &kernelContext_137);
    return;
}

[[kernel]] void fr_strike_reset(uint3 id_26 [[thread_position_in_grid]], FractureParams_0 constant* params_29 [[buffer(0)]], atomic<uint> device* atom_29 [[buffer(5)]], uint device* work_29 [[buffer(4)]], uint device* sort_29 [[buffer(11)]], packed_float4 device* loads_29 [[buffer(12)]], packed_float4 device* frames_29 [[buffer(6)]], packed_float4 device* bodies_29 [[buffer(7)]], packed_float4 device* chunks_29 [[buffer(1)]], Record_natural_0 device* manifolds_29 [[buffer(10)]], packed_uint4 device* bonds_29 [[buffer(2)]], uint device* args_29 [[buffer(13)]], uint device* info_29 [[buffer(15)]], ScanParams_0 constant* scan_29 [[buffer(14)]], packed_float4 device* parts_29 [[buffer(3)]], packed_float4 device* colliders_29 [[buffer(8)]], packed_uint4 device* collider_info_29 [[buffer(9)]], packed_float4 device* view_chunks_29 [[buffer(17)]], ViewParams_0 constant* view_29 [[buffer(16)]], packed_float4 device* objects_29 [[buffer(18)]], uint device* shot_bodies_29 [[buffer(20)]], float device* lines_29 [[buffer(19)]], packed_float4 device* geometry_29 [[buffer(21)]], packed_float4 device* shots_29 [[buffer(22)]], packed_float4 device* lp_29 [[buffer(24)]], packed_float4 device* ext_30 [[buffer(23)]], packed_float4 device* engine_contacts_29 [[buffer(25)]], CrushParams_0 constant* crush_29 [[buffer(28)]], packed_float4 device* crush_rw_29 [[buffer(27)]], packed_float4 device* crush_tab_29 [[buffer(26)]], packed_float4 device* sw_29 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_138;
    (&kernelContext_138)->params_0 = params_29;
    (&kernelContext_138)->atom_0 = atom_29;
    (&kernelContext_138)->work_0 = work_29;
    (&kernelContext_138)->sort_0 = sort_29;
    (&kernelContext_138)->loads_0 = loads_29;
    (&kernelContext_138)->frames_0 = frames_29;
    (&kernelContext_138)->bodies_0 = bodies_29;
    (&kernelContext_138)->chunks_0 = chunks_29;
    (&kernelContext_138)->manifolds_0 = manifolds_29;
    (&kernelContext_138)->bonds_0 = bonds_29;
    (&kernelContext_138)->args_0 = args_29;
    (&kernelContext_138)->info_0 = info_29;
    (&kernelContext_138)->scan_0 = scan_29;
    (&kernelContext_138)->parts_0 = parts_29;
    (&kernelContext_138)->colliders_0 = colliders_29;
    (&kernelContext_138)->collider_info_0 = collider_info_29;
    (&kernelContext_138)->view_chunks_0 = view_chunks_29;
    (&kernelContext_138)->view_0 = view_29;
    (&kernelContext_138)->objects_0 = objects_29;
    (&kernelContext_138)->shot_bodies_0 = shot_bodies_29;
    (&kernelContext_138)->lines_0 = lines_29;
    (&kernelContext_138)->geometry_0 = geometry_29;
    (&kernelContext_138)->shots_0 = shots_29;
    (&kernelContext_138)->lp_0 = lp_29;
    (&kernelContext_138)->ext_0 = ext_30;
    (&kernelContext_138)->engine_contacts_0 = engine_contacts_29;
    (&kernelContext_138)->crush_0 = crush_29;
    (&kernelContext_138)->crush_rw_0 = crush_rw_29;
    (&kernelContext_138)->crush_tab_0 = crush_tab_29;
    (&kernelContext_138)->sw_0 = sw_29;
    threadgroup array<uint, int(1024)> g_scan_29;
    (&kernelContext_138)->g_scan_0 = &g_scan_29;
    threadgroup array<float, int(64)> g_il_best_29;
    (&kernelContext_138)->g_il_best_0 = &g_il_best_29;
    threadgroup array<float, int(256)> g_gi_x_29;
    (&kernelContext_138)->g_gi_x_0 = &g_gi_x_29;
    threadgroup array<float, int(256)> g_gi_m_29;
    (&kernelContext_138)->g_gi_m_0 = &g_gi_m_29;
    threadgroup array<uint, int(1280)> g_gi_lo_29;
    (&kernelContext_138)->g_gi_lo_0 = &g_gi_lo_29;
    threadgroup array<uint, int(1280)> g_gi_hi_29;
    (&kernelContext_138)->g_gi_hi_0 = &g_gi_hi_29;
    uint b_40 = id_26.x;
    if(b_40 >= (params_29->body_count_0))
    {
        return;
    }
    uint _S939 = a_strike_0(&kernelContext_138);
    uint at_13 = _S939 + 9U * b_40;
    uint w_6 = 0U;
    for(;;)
    {
        if(w_6 < 3U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + w_6), 4294967295U, memory_order_relaxed);
        atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 3U + w_6), 0U, memory_order_relaxed);
        w_6 = w_6 + 1U;
    }
    atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 6U), 2139095040U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 7U), 2139095040U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_138)->atom_0+(at_13 + 8U), 4294967295U, memory_order_relaxed);
    uint _S940 = strike_at_0(b_40, &kernelContext_138);
    (*((&kernelContext_138)->frames_0+_S940))[int(3)] = 0.0f;
    return;
}

uint ordered_0(float f_9)
{
    uint u_7 = (as_type<uint>((f_9)));
    uint _S941;
    if((u_7 & 2147483648U) != 0U)
    {
        _S941 = ~u_7;
    }
    else
    {
        _S941 = u_7 | 2147483648U;
    }
    return _S941;
}

[[kernel]] void fr_strike_bounds(uint3 id_27 [[thread_position_in_grid]], FractureParams_0 constant* params_30 [[buffer(0)]], atomic<uint> device* atom_30 [[buffer(5)]], uint device* work_30 [[buffer(4)]], uint device* sort_30 [[buffer(11)]], packed_float4 device* loads_30 [[buffer(12)]], packed_float4 device* frames_30 [[buffer(6)]], packed_float4 device* bodies_30 [[buffer(7)]], packed_float4 device* chunks_30 [[buffer(1)]], Record_natural_0 device* manifolds_30 [[buffer(10)]], packed_uint4 device* bonds_30 [[buffer(2)]], uint device* args_30 [[buffer(13)]], uint device* info_30 [[buffer(15)]], ScanParams_0 constant* scan_30 [[buffer(14)]], packed_float4 device* parts_30 [[buffer(3)]], packed_float4 device* colliders_30 [[buffer(8)]], packed_uint4 device* collider_info_30 [[buffer(9)]], packed_float4 device* view_chunks_30 [[buffer(17)]], ViewParams_0 constant* view_30 [[buffer(16)]], packed_float4 device* objects_30 [[buffer(18)]], uint device* shot_bodies_30 [[buffer(20)]], float device* lines_30 [[buffer(19)]], packed_float4 device* geometry_30 [[buffer(21)]], packed_float4 device* shots_30 [[buffer(22)]], packed_float4 device* lp_30 [[buffer(24)]], packed_float4 device* ext_31 [[buffer(23)]], packed_float4 device* engine_contacts_30 [[buffer(25)]], CrushParams_0 constant* crush_30 [[buffer(28)]], packed_float4 device* crush_rw_30 [[buffer(27)]], packed_float4 device* crush_tab_30 [[buffer(26)]], packed_float4 device* sw_30 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_139;
    (&kernelContext_139)->params_0 = params_30;
    (&kernelContext_139)->atom_0 = atom_30;
    (&kernelContext_139)->work_0 = work_30;
    (&kernelContext_139)->sort_0 = sort_30;
    (&kernelContext_139)->loads_0 = loads_30;
    (&kernelContext_139)->frames_0 = frames_30;
    (&kernelContext_139)->bodies_0 = bodies_30;
    (&kernelContext_139)->chunks_0 = chunks_30;
    (&kernelContext_139)->manifolds_0 = manifolds_30;
    (&kernelContext_139)->bonds_0 = bonds_30;
    (&kernelContext_139)->args_0 = args_30;
    (&kernelContext_139)->info_0 = info_30;
    (&kernelContext_139)->scan_0 = scan_30;
    (&kernelContext_139)->parts_0 = parts_30;
    (&kernelContext_139)->colliders_0 = colliders_30;
    (&kernelContext_139)->collider_info_0 = collider_info_30;
    (&kernelContext_139)->view_chunks_0 = view_chunks_30;
    (&kernelContext_139)->view_0 = view_30;
    (&kernelContext_139)->objects_0 = objects_30;
    (&kernelContext_139)->shot_bodies_0 = shot_bodies_30;
    (&kernelContext_139)->lines_0 = lines_30;
    (&kernelContext_139)->geometry_0 = geometry_30;
    (&kernelContext_139)->shots_0 = shots_30;
    (&kernelContext_139)->lp_0 = lp_30;
    (&kernelContext_139)->ext_0 = ext_31;
    (&kernelContext_139)->engine_contacts_0 = engine_contacts_30;
    (&kernelContext_139)->crush_0 = crush_30;
    (&kernelContext_139)->crush_rw_0 = crush_rw_30;
    (&kernelContext_139)->crush_tab_0 = crush_tab_30;
    (&kernelContext_139)->sw_0 = sw_30;
    threadgroup array<uint, int(1024)> g_scan_30;
    (&kernelContext_139)->g_scan_0 = &g_scan_30;
    threadgroup array<float, int(64)> g_il_best_30;
    (&kernelContext_139)->g_il_best_0 = &g_il_best_30;
    threadgroup array<float, int(256)> g_gi_x_30;
    (&kernelContext_139)->g_gi_x_0 = &g_gi_x_30;
    threadgroup array<float, int(256)> g_gi_m_30;
    (&kernelContext_139)->g_gi_m_0 = &g_gi_m_30;
    threadgroup array<uint, int(1280)> g_gi_lo_30;
    (&kernelContext_139)->g_gi_lo_0 = &g_gi_lo_30;
    threadgroup array<uint, int(1280)> g_gi_hi_30;
    (&kernelContext_139)->g_gi_hi_0 = &g_gi_hi_30;
    uint k_28 = id_27.x;
    bool _S942 = live_0(k_28, &kernelContext_139);
    bool _S943;
    if(!_S942)
    {
        _S943 = true;
    }
    else
    {
        _S943 = ((&kernelContext_139)->params_0->shot_count_0) == 0U;
    }
    if(_S943)
    {
        return;
    }
    thread Quat_0 q_24;
    float3 _S944 = chunk_box_world_0(k_28, &q_24, &kernelContext_139);
    float _S945 = (float4(*((&kernelContext_139)->geometry_0+3U * k_28)) ).w;
    uint _S946 = a_strike_0(&kernelContext_139);
    uint _S947 = body_of_0(k_28, &kernelContext_139);
    uint _S948 = _S946 + 9U * _S947;
    uint ax_1 = 0U;
    for(;;)
    {
        if(ax_1 < 3U)
        {
        }
        else
        {
            break;
        }
        uint _S949 = ax_1;
        uint _S950 = atomic_fetch_min_explicit((&kernelContext_139)->atom_0+(_S948 + ax_1), ordered_0(_S944[ax_1] - _S945), memory_order_relaxed);
        uint _S951 = atomic_fetch_max_explicit((&kernelContext_139)->atom_0+(_S948 + 3U + ax_1), ordered_0(_S944[_S949] + _S945), memory_order_relaxed);
        ax_1 = ax_1 + 1U;
    }
    return;
}

float unordered_0(uint u_8)
{
    uint _S952;
    if((u_8 & 2147483648U) != 0U)
    {
        _S952 = u_8 & 2147483647U;
    }
    else
    {
        _S952 = ~u_8;
    }
    return (as_type<float>((_S952)));
}

void shot_motion_0(uint k_29, float3 thread* c_19, float3 thread* vs_0, Quat_0 thread* q_25, KernelContext_0 thread* kernelContext_140)
{
    uint _S953 = 5U * k_29;
    uint slot_6 = (as_type<uint>(((float4(*(kernelContext_140->shots_0+_S953)) ).x)));
    uint sb_1 = 7U * slot_6;
    *c_19 = from_rubble_0((float4(*(kernelContext_140->bodies_0+sb_1)) ).xyz);
    *vs_0 = from_rubble_0((float4(*(kernelContext_140->bodies_0+(sb_1 + 3U))) ).xyz);
    uint _S954 = sb_1 + 1U;
    thread Quat_0 _S955 = quat_of_0(float4(*(kernelContext_140->bodies_0+_S954)) );
    Quat_0 _S956 = rot_from_rubble_0(&_S955);
    *q_25 = _S956;
    float4 _S957 = float4(*(kernelContext_140->shots_0+(_S953 + 2U))) ;
    float _S958 = _S957.w;
    if(_S958 == 0.0f)
    {
        return;
    }
    float3 p_15;
    if(_S958 == 1.0f)
    {
        thread Quat_0 qs_0;
        thread float3 os_0;
        structure_pose_0(slot_6, sb_1, &qs_0, &os_0, kernelContext_140);
        float3 _S959 = _S957.xyz;
        thread Quat_0 _S960 = qs_0;
        float3 _S961 = rotate_0(&_S960, _S959);
        p_15 = os_0 + _S961;
    }
    else
    {
        Quat_0 qb_0 = quat_of_0(float4(*(kernelContext_140->bodies_0+_S954)) );
        float3 _S962 = (float4(*(kernelContext_140->bodies_0+sb_1)) ).xyz;
        float3 _S963 = _S957.xyz;
        thread Quat_0 _S964 = qb_0;
        float3 _S965 = rotate_0(&_S964, _S963);
        float3 _S966 = from_rubble_0(_S962 + _S965);
        Quat_0 _S967 = quat_of_0(float4(*(kernelContext_140->shots_0+(_S953 + 3U))) );
        thread Quat_0 _S968 = qb_0;
        thread Quat_0 _S969 = _S967;
        Quat_0 _S970 = quat_mul_0(&_S968, &_S969);
        thread Quat_0 _S971 = _S970;
        Quat_0 _S972 = rot_from_rubble_0(&_S971);
        thread Quat_0 _S973 = _S972;
        Quat_0 _S974 = normalized_0(&_S973);
        *q_25 = _S974;
        p_15 = _S966;
    }
    *vs_0 = *vs_0 + cross(from_rubble_0((float4(*(kernelContext_140->bodies_0+(sb_1 + 4U))) ).xyz), p_15 - *c_19);
    *c_19 = p_15;
    return;
}

[[kernel]] void fr_strike_find(uint3 id_28 [[thread_position_in_grid]], FractureParams_0 constant* params_31 [[buffer(0)]], atomic<uint> device* atom_31 [[buffer(5)]], uint device* work_31 [[buffer(4)]], uint device* sort_31 [[buffer(11)]], packed_float4 device* loads_31 [[buffer(12)]], packed_float4 device* frames_31 [[buffer(6)]], packed_float4 device* bodies_31 [[buffer(7)]], packed_float4 device* chunks_31 [[buffer(1)]], Record_natural_0 device* manifolds_31 [[buffer(10)]], packed_uint4 device* bonds_31 [[buffer(2)]], uint device* args_31 [[buffer(13)]], uint device* info_31 [[buffer(15)]], ScanParams_0 constant* scan_31 [[buffer(14)]], packed_float4 device* parts_31 [[buffer(3)]], packed_float4 device* colliders_31 [[buffer(8)]], packed_uint4 device* collider_info_31 [[buffer(9)]], packed_float4 device* view_chunks_31 [[buffer(17)]], ViewParams_0 constant* view_31 [[buffer(16)]], packed_float4 device* objects_31 [[buffer(18)]], uint device* shot_bodies_31 [[buffer(20)]], float device* lines_31 [[buffer(19)]], packed_float4 device* geometry_31 [[buffer(21)]], packed_float4 device* shots_31 [[buffer(22)]], packed_float4 device* lp_31 [[buffer(24)]], packed_float4 device* ext_32 [[buffer(23)]], packed_float4 device* engine_contacts_31 [[buffer(25)]], CrushParams_0 constant* crush_31 [[buffer(28)]], packed_float4 device* crush_rw_31 [[buffer(27)]], packed_float4 device* crush_tab_31 [[buffer(26)]], packed_float4 device* sw_31 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_141;
    (&kernelContext_141)->params_0 = params_31;
    (&kernelContext_141)->atom_0 = atom_31;
    (&kernelContext_141)->work_0 = work_31;
    (&kernelContext_141)->sort_0 = sort_31;
    (&kernelContext_141)->loads_0 = loads_31;
    (&kernelContext_141)->frames_0 = frames_31;
    (&kernelContext_141)->bodies_0 = bodies_31;
    (&kernelContext_141)->chunks_0 = chunks_31;
    (&kernelContext_141)->manifolds_0 = manifolds_31;
    (&kernelContext_141)->bonds_0 = bonds_31;
    (&kernelContext_141)->args_0 = args_31;
    (&kernelContext_141)->info_0 = info_31;
    (&kernelContext_141)->scan_0 = scan_31;
    (&kernelContext_141)->parts_0 = parts_31;
    (&kernelContext_141)->colliders_0 = colliders_31;
    (&kernelContext_141)->collider_info_0 = collider_info_31;
    (&kernelContext_141)->view_chunks_0 = view_chunks_31;
    (&kernelContext_141)->view_0 = view_31;
    (&kernelContext_141)->objects_0 = objects_31;
    (&kernelContext_141)->shot_bodies_0 = shot_bodies_31;
    (&kernelContext_141)->lines_0 = lines_31;
    (&kernelContext_141)->geometry_0 = geometry_31;
    (&kernelContext_141)->shots_0 = shots_31;
    (&kernelContext_141)->lp_0 = lp_31;
    (&kernelContext_141)->ext_0 = ext_32;
    (&kernelContext_141)->engine_contacts_0 = engine_contacts_31;
    (&kernelContext_141)->crush_0 = crush_31;
    (&kernelContext_141)->crush_rw_0 = crush_rw_31;
    (&kernelContext_141)->crush_tab_0 = crush_tab_31;
    (&kernelContext_141)->sw_0 = sw_31;
    threadgroup array<uint, int(1024)> g_scan_31;
    (&kernelContext_141)->g_scan_0 = &g_scan_31;
    threadgroup array<float, int(64)> g_il_best_31;
    (&kernelContext_141)->g_il_best_0 = &g_il_best_31;
    threadgroup array<float, int(256)> g_gi_x_31;
    (&kernelContext_141)->g_gi_x_0 = &g_gi_x_31;
    threadgroup array<float, int(256)> g_gi_m_31;
    (&kernelContext_141)->g_gi_m_0 = &g_gi_m_31;
    threadgroup array<uint, int(1280)> g_gi_lo_31;
    (&kernelContext_141)->g_gi_lo_0 = &g_gi_lo_31;
    threadgroup array<uint, int(1280)> g_gi_hi_31;
    (&kernelContext_141)->g_gi_hi_0 = &g_gi_hi_31;
    uint b_41 = id_28.x;
    bool _S975;
    if(b_41 >= (params_31->body_count_0))
    {
        _S975 = true;
    }
    else
    {
        _S975 = ((&kernelContext_141)->params_0->shot_count_0) == 0U;
    }
    if(_S975)
    {
        return;
    }
    uint _S976 = a_strike_0(&kernelContext_141);
    uint at_14 = _S976 + 9U * b_41;
    uint _S977 = atomic_load_explicit((&kernelContext_141)->atom_0+at_14, memory_order_relaxed);
    if(_S977 == 4294967295U)
    {
        return;
    }
    uint _S978 = atomic_load_explicit((&kernelContext_141)->atom_0+at_14, memory_order_relaxed);
    float _S979 = unordered_0(_S978);
    uint _S980 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 1U), memory_order_relaxed);
    float _S981 = unordered_0(_S980);
    uint _S982 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 2U), memory_order_relaxed);
    float3 _S983 = float3(_S979, _S981, unordered_0(_S982));
    uint _S984 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 3U), memory_order_relaxed);
    float _S985 = unordered_0(_S984);
    uint _S986 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 4U), memory_order_relaxed);
    float _S987 = unordered_0(_S986);
    uint _S988 = atomic_load_explicit((&kernelContext_141)->atom_0+(at_14 + 5U), memory_order_relaxed);
    float3 _S989 = float3(_S985, _S987, unordered_0(_S988));
    float3 _S990 = from_rubble_0((float4(*((&kernelContext_141)->bodies_0+(7U * b_41 + 3U))) ).xyz);
    float _S991 = float_bits_0(2139095040U);
    uint k_30 = 0U;
    for(;;)
    {
        if(k_30 < ((&kernelContext_141)->params_0->shot_count_0))
        {
        }
        else
        {
            break;
        }
        float4 _S992 = float4(*((&kernelContext_141)->shots_0+5U * k_30)) ;
        uint slot_7 = (as_type<uint>((_S992.x)));
        if(((float4(*((&kernelContext_141)->bodies_0+7U * slot_7)) ).w) == 0.0f)
        {
            _S975 = true;
        }
        else
        {
            _S975 = slot_7 == b_41;
        }
        if(_S975)
        {
            k_30 = k_30 + 1U;
            continue;
        }
        thread float3 c_20;
        thread float3 vs_1;
        thread Quat_0 qs_1;
        shot_motion_0(k_30, &c_20, &vs_1, &qs_1, &kernelContext_141);
        float3 rel_2 = vs_1 - _S990;
        if(!((length(rel_2)) > ((&kernelContext_141)->params_0->strike_speed_0)))
        {
            k_30 = k_30 + 1U;
            continue;
        }
        float3 _S993 = float3(_S992.y) ;
        float3 _S994 = _S983 - _S993;
        float3 _S995 = _S989 + _S993;
        float _S996 = (&kernelContext_141)->params_0->dt_0;
        float t0_1 = 0.0f;
        float t1_1 = _S996;
        uint ax_2 = 0U;
        for(;;)
        {
            if(ax_2 < 3U)
            {
            }
            else
            {
                break;
            }
            uint _S997 = ax_2;
            if((abs(rel_2[ax_2])) < 9.999999960041972e-13f)
            {
                bool _S998;
                if((c_20[ax_2]) < (_S994[ax_2]))
                {
                    _S998 = true;
                }
                else
                {
                    _S998 = (c_20[ax_2]) > (_S995[ax_2]);
                }
                float t0_2;
                if(_S998)
                {
                    t0_2 = _S991;
                }
                else
                {
                    t0_2 = t0_1;
                }
                t0_1 = t0_2;
                ax_2 = ax_2 + 1U;
                continue;
            }
            float ta_1 = (_S994[ax_2] - c_20[ax_2]) / rel_2[_S997];
            float tb_1 = (_S995[ax_2] - c_20[ax_2]) / rel_2[_S997];
            float _S999 = min(t1_1, max(ta_1, tb_1));
            t0_1 = max(t0_1, min(ta_1, tb_1));
            t1_1 = _S999;
            ax_2 = ax_2 + 1U;
        }
        if(t0_1 <= t1_1)
        {
            uint _S1000 = strike_at_0(b_41, &kernelContext_141);
            *((&kernelContext_141)->frames_0+_S1000) = packed_float4(float4(c_20, float(k_30 + 1U))) ;
            *((&kernelContext_141)->frames_0+(_S1000 + 1U)) = packed_float4(float4(rel_2, t0_1)) ;
            uint _S1001 = a_counters_1(&kernelContext_141);
            uint _S1002 = atomic_fetch_add_explicit((&kernelContext_141)->atom_0+(_S1001 + 23U), 1U, memory_order_relaxed);
            return;
        }
        k_30 = k_30 + 1U;
    }
    return;
}

[[kernel]] void fr_strike_gate(uint3 id_29 [[thread_position_in_grid]], FractureParams_0 constant* params_32 [[buffer(0)]], atomic<uint> device* atom_32 [[buffer(5)]], uint device* work_32 [[buffer(4)]], uint device* sort_32 [[buffer(11)]], packed_float4 device* loads_32 [[buffer(12)]], packed_float4 device* frames_32 [[buffer(6)]], packed_float4 device* bodies_32 [[buffer(7)]], packed_float4 device* chunks_32 [[buffer(1)]], Record_natural_0 device* manifolds_32 [[buffer(10)]], packed_uint4 device* bonds_32 [[buffer(2)]], uint device* args_32 [[buffer(13)]], uint device* info_32 [[buffer(15)]], ScanParams_0 constant* scan_32 [[buffer(14)]], packed_float4 device* parts_32 [[buffer(3)]], packed_float4 device* colliders_32 [[buffer(8)]], packed_uint4 device* collider_info_32 [[buffer(9)]], packed_float4 device* view_chunks_32 [[buffer(17)]], ViewParams_0 constant* view_32 [[buffer(16)]], packed_float4 device* objects_32 [[buffer(18)]], uint device* shot_bodies_32 [[buffer(20)]], float device* lines_32 [[buffer(19)]], packed_float4 device* geometry_32 [[buffer(21)]], packed_float4 device* shots_32 [[buffer(22)]], packed_float4 device* lp_32 [[buffer(24)]], packed_float4 device* ext_33 [[buffer(23)]], packed_float4 device* engine_contacts_32 [[buffer(25)]], CrushParams_0 constant* crush_32 [[buffer(28)]], packed_float4 device* crush_rw_32 [[buffer(27)]], packed_float4 device* crush_tab_32 [[buffer(26)]], packed_float4 device* sw_32 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_142;
    (&kernelContext_142)->params_0 = params_32;
    (&kernelContext_142)->atom_0 = atom_32;
    (&kernelContext_142)->work_0 = work_32;
    (&kernelContext_142)->sort_0 = sort_32;
    (&kernelContext_142)->loads_0 = loads_32;
    (&kernelContext_142)->frames_0 = frames_32;
    (&kernelContext_142)->bodies_0 = bodies_32;
    (&kernelContext_142)->chunks_0 = chunks_32;
    (&kernelContext_142)->manifolds_0 = manifolds_32;
    (&kernelContext_142)->bonds_0 = bonds_32;
    (&kernelContext_142)->args_0 = args_32;
    (&kernelContext_142)->info_0 = info_32;
    (&kernelContext_142)->scan_0 = scan_32;
    (&kernelContext_142)->parts_0 = parts_32;
    (&kernelContext_142)->colliders_0 = colliders_32;
    (&kernelContext_142)->collider_info_0 = collider_info_32;
    (&kernelContext_142)->view_chunks_0 = view_chunks_32;
    (&kernelContext_142)->view_0 = view_32;
    (&kernelContext_142)->objects_0 = objects_32;
    (&kernelContext_142)->shot_bodies_0 = shot_bodies_32;
    (&kernelContext_142)->lines_0 = lines_32;
    (&kernelContext_142)->geometry_0 = geometry_32;
    (&kernelContext_142)->shots_0 = shots_32;
    (&kernelContext_142)->lp_0 = lp_32;
    (&kernelContext_142)->ext_0 = ext_33;
    (&kernelContext_142)->engine_contacts_0 = engine_contacts_32;
    (&kernelContext_142)->crush_0 = crush_32;
    (&kernelContext_142)->crush_rw_0 = crush_rw_32;
    (&kernelContext_142)->crush_tab_0 = crush_tab_32;
    (&kernelContext_142)->sw_0 = sw_32;
    threadgroup array<uint, int(1024)> g_scan_32;
    (&kernelContext_142)->g_scan_0 = &g_scan_32;
    threadgroup array<float, int(64)> g_il_best_32;
    (&kernelContext_142)->g_il_best_0 = &g_il_best_32;
    threadgroup array<float, int(256)> g_gi_x_32;
    (&kernelContext_142)->g_gi_x_0 = &g_gi_x_32;
    threadgroup array<float, int(256)> g_gi_m_32;
    (&kernelContext_142)->g_gi_m_0 = &g_gi_m_32;
    threadgroup array<uint, int(1280)> g_gi_lo_32;
    (&kernelContext_142)->g_gi_lo_0 = &g_gi_lo_32;
    threadgroup array<uint, int(1280)> g_gi_hi_32;
    (&kernelContext_142)->g_gi_hi_0 = &g_gi_hi_32;
    uint _S1003 = a_counters_1(&kernelContext_142);
    uint _S1004 = _S1003 + 23U;
    uint _S1005 = atomic_load_explicit((&kernelContext_142)->atom_0+_S1004, memory_order_relaxed);
    bool hit_0 = _S1005 != 0U;
    atomic_store_explicit((&kernelContext_142)->atom_0+_S1004, 0U, memory_order_relaxed);
    uint il_x_0;
    if(hit_0)
    {
        uint _S1006 = groups_of_0((&kernelContext_142)->params_0->chunk_used_0, 64U);
        il_x_0 = _S1006;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(25U, il_x_0, &kernelContext_142);
    if(hit_0)
    {
        uint _S1007 = groups_of_0((&kernelContext_142)->params_0->bond_used_0, 64U);
        il_x_0 = _S1007;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(26U, il_x_0, &kernelContext_142);
    if(hit_0)
    {
        uint _S1008 = groups_of_0((&kernelContext_142)->params_0->body_count_0, 64U);
        il_x_0 = _S1008;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(27U, il_x_0, &kernelContext_142);
    if(hit_0)
    {
        uint _S1009 = groups_of_0((&kernelContext_142)->params_0->shot_count_0, 64U);
        il_x_0 = _S1009;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(28U, il_x_0, &kernelContext_142);
    int _S1010;
    if(hit_0)
    {
        _S1010 = int(1);
    }
    else
    {
        _S1010 = int(0);
    }
    set_args_0(29U, uint(_S1010), &kernelContext_142);
    uint b_42 = (&kernelContext_142)->params_0->body_count_0;
    bool _S1011;
    if(hit_0)
    {
        _S1011 = b_42 > 0U;
    }
    else
    {
        _S1011 = false;
    }
    if(_S1011)
    {
        il_x_0 = min(b_42, 65535U);
    }
    else
    {
        il_x_0 = 0U;
    }
    if(hit_0)
    {
        _S1011 = b_42 > 0U;
    }
    else
    {
        _S1011 = false;
    }
    uint il_y_0;
    if(_S1011)
    {
        il_y_0 = (b_42 + 65535U - 1U) / 65535U;
    }
    else
    {
        il_y_0 = 1U;
    }
    *((&kernelContext_142)->args_0+90U) = il_x_0;
    *((&kernelContext_142)->args_0+91U) = il_y_0;
    *((&kernelContext_142)->args_0+92U) = 1U;
    uint _S1012 = min((&kernelContext_142)->params_0->shot_count_0, 1024U);
    if(hit_0)
    {
        il_x_0 = _S1012;
    }
    else
    {
        il_x_0 = 0U;
    }
    set_args_0(31U, il_x_0, &kernelContext_142);
    return;
}

bool shot_is_box_0(uint k_31, KernelContext_0 thread* kernelContext_143)
{
    return ((float4(*(kernelContext_143->shots_0+(5U * k_31 + 2U))) ).w) == 2.0f;
}

float box_extent_0(const Quat_0 thread* q_26, float3 half_2, float3 axis_0)
{
    float _S1013 = half_2.x;
    float3 _S1014 = rotate_1(q_26, float3(1.0f, 0.0f, 0.0f));
    float _S1015 = _S1013 * abs(dot(_S1014, axis_0));
    float _S1016 = half_2.y;
    float3 _S1017 = rotate_1(q_26, float3(0.0f, 1.0f, 0.0f));
    float _S1018 = _S1015 + _S1016 * abs(dot(_S1017, axis_0));
    float _S1019 = half_2.z;
    float3 _S1020 = rotate_1(q_26, float3(0.0f, 0.0f, 1.0f));
    return _S1018 + _S1019 * abs(dot(_S1020, axis_0));
}

void sweep_axis_0(float3 axis_1, float3 o_6, float3 rel_3, float ext_34, float thread* t_in_5, float thread* t_out_0)
{
    float inf_1 = float_bits_0(2139095040U);
    float p_16 = dot(o_6, axis_1);
    float dv_1 = dot(rel_3, axis_1);
    if((abs(dv_1)) < 9.999999960041972e-13f)
    {
        if((abs(p_16)) > ext_34)
        {
            *t_in_5 = inf_1;
        }
        return;
    }
    float ta_2 = (- ext_34 - p_16) / dv_1;
    float tb_2 = (ext_34 - p_16) / dv_1;
    *t_in_5 = max(*t_in_5, min(ta_2, tb_2));
    *t_out_0 = min(*t_out_0, max(ta_2, tb_2));
    return;
}

[[kernel]] void fr_strike_entry(uint3 id_30 [[thread_position_in_grid]], FractureParams_0 constant* params_33 [[buffer(0)]], atomic<uint> device* atom_33 [[buffer(5)]], uint device* work_33 [[buffer(4)]], uint device* sort_33 [[buffer(11)]], packed_float4 device* loads_33 [[buffer(12)]], packed_float4 device* frames_33 [[buffer(6)]], packed_float4 device* bodies_33 [[buffer(7)]], packed_float4 device* chunks_33 [[buffer(1)]], Record_natural_0 device* manifolds_33 [[buffer(10)]], packed_uint4 device* bonds_33 [[buffer(2)]], uint device* args_33 [[buffer(13)]], uint device* info_33 [[buffer(15)]], ScanParams_0 constant* scan_33 [[buffer(14)]], packed_float4 device* parts_33 [[buffer(3)]], packed_float4 device* colliders_33 [[buffer(8)]], packed_uint4 device* collider_info_33 [[buffer(9)]], packed_float4 device* view_chunks_33 [[buffer(17)]], ViewParams_0 constant* view_33 [[buffer(16)]], packed_float4 device* objects_33 [[buffer(18)]], uint device* shot_bodies_33 [[buffer(20)]], float device* lines_33 [[buffer(19)]], packed_float4 device* geometry_33 [[buffer(21)]], packed_float4 device* shots_33 [[buffer(22)]], packed_float4 device* lp_33 [[buffer(24)]], packed_float4 device* ext_35 [[buffer(23)]], packed_float4 device* engine_contacts_33 [[buffer(25)]], CrushParams_0 constant* crush_33 [[buffer(28)]], packed_float4 device* crush_rw_33 [[buffer(27)]], packed_float4 device* crush_tab_33 [[buffer(26)]], packed_float4 device* sw_33 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_144;
    (&kernelContext_144)->params_0 = params_33;
    (&kernelContext_144)->atom_0 = atom_33;
    (&kernelContext_144)->work_0 = work_33;
    (&kernelContext_144)->sort_0 = sort_33;
    (&kernelContext_144)->loads_0 = loads_33;
    (&kernelContext_144)->frames_0 = frames_33;
    (&kernelContext_144)->bodies_0 = bodies_33;
    (&kernelContext_144)->chunks_0 = chunks_33;
    (&kernelContext_144)->manifolds_0 = manifolds_33;
    (&kernelContext_144)->bonds_0 = bonds_33;
    (&kernelContext_144)->args_0 = args_33;
    (&kernelContext_144)->info_0 = info_33;
    (&kernelContext_144)->scan_0 = scan_33;
    (&kernelContext_144)->parts_0 = parts_33;
    (&kernelContext_144)->colliders_0 = colliders_33;
    (&kernelContext_144)->collider_info_0 = collider_info_33;
    (&kernelContext_144)->view_chunks_0 = view_chunks_33;
    (&kernelContext_144)->view_0 = view_33;
    (&kernelContext_144)->objects_0 = objects_33;
    (&kernelContext_144)->shot_bodies_0 = shot_bodies_33;
    (&kernelContext_144)->lines_0 = lines_33;
    (&kernelContext_144)->geometry_0 = geometry_33;
    (&kernelContext_144)->shots_0 = shots_33;
    (&kernelContext_144)->lp_0 = lp_33;
    (&kernelContext_144)->ext_0 = ext_35;
    (&kernelContext_144)->engine_contacts_0 = engine_contacts_33;
    (&kernelContext_144)->crush_0 = crush_33;
    (&kernelContext_144)->crush_rw_0 = crush_rw_33;
    (&kernelContext_144)->crush_tab_0 = crush_tab_33;
    (&kernelContext_144)->sw_0 = sw_33;
    threadgroup array<uint, int(1024)> g_scan_33;
    (&kernelContext_144)->g_scan_0 = &g_scan_33;
    threadgroup array<float, int(64)> g_il_best_33;
    (&kernelContext_144)->g_il_best_0 = &g_il_best_33;
    threadgroup array<float, int(256)> g_gi_x_33;
    (&kernelContext_144)->g_gi_x_0 = &g_gi_x_33;
    threadgroup array<float, int(256)> g_gi_m_33;
    (&kernelContext_144)->g_gi_m_0 = &g_gi_m_33;
    threadgroup array<uint, int(1280)> g_gi_lo_33;
    (&kernelContext_144)->g_gi_lo_0 = &g_gi_lo_33;
    threadgroup array<uint, int(1280)> g_gi_hi_33;
    (&kernelContext_144)->g_gi_hi_0 = &g_gi_hi_33;
    uint k_32 = id_30.x;
    bool _S1021 = live_0(k_32, &kernelContext_144);
    bool _S1022;
    if(!_S1021)
    {
        _S1022 = true;
    }
    else
    {
        _S1022 = ((&kernelContext_144)->params_0->shot_count_0) == 0U;
    }
    if(_S1022)
    {
        return;
    }
    uint _S1023 = body_of_0(k_32, &kernelContext_144);
    thread uint shot_5;
    bool _S1024 = struck_0(_S1023, &shot_5, &kernelContext_144);
    if(!_S1024)
    {
        return;
    }
    uint _S1025 = strike_at_0(_S1023, &kernelContext_144);
    float4 _S1026 = float4(*((&kernelContext_144)->frames_0+(_S1025 + 1U))) ;
    float3 from_0 = (float4(*((&kernelContext_144)->frames_0+_S1025)) ).xyz;
    float3 rel_4 = _S1026.xyz;
    float3 d_21 = rel_4 / float3(max(length(rel_4), 9.999999960041972e-13f)) ;
    float _S1027 = (float4(*((&kernelContext_144)->shots_0+5U * shot_5)) ).y;
    thread Quat_0 q_27;
    float3 _S1028 = chunk_box_world_0(k_32, &q_27, &kernelContext_144);
    uint _S1029 = 3U * k_32;
    Quat_0 _S1030 = quat_of_0(float4(*((&kernelContext_144)->geometry_0+(_S1029 + 2U))) );
    thread Quat_0 _S1031 = q_27;
    thread Quat_0 _S1032 = _S1030;
    Quat_0 _S1033 = quat_mul_0(&_S1031, &_S1032);
    thread Quat_0 _S1034 = _S1033;
    Quat_0 _S1035 = normalized_0(&_S1034);
    float3 _S1036 = (float4(*((&kernelContext_144)->geometry_0+(_S1029 + 1U))) ).xyz;
    float _S1037 = float_bits_0(2139095040U);
    thread float t_in_6 = 0.0f;
    thread float t_out_1 = (&kernelContext_144)->params_0->dt_0;
    bool _S1038 = shot_is_box_0(shot_5, &kernelContext_144);
    uint i_16;
    if(_S1038)
    {
        thread float3 c_21;
        thread float3 vs_2;
        thread Quat_0 qs_2;
        shot_motion_0(shot_5, &c_21, &vs_2, &qs_2, &kernelContext_144);
        float3 _S1039 = (float4(*((&kernelContext_144)->shots_0+(5U * shot_5 + 4U))) ).xyz;
        float3 _S1040 = from_0 - _S1028;
        i_16 = 0U;
        for(;;)
        {
            if(i_16 < 3U)
            {
            }
            else
            {
                break;
            }
            float3 _S1041 = float3(0.0f) ;
            thread float3 e_3 = _S1041;
            e_3[i_16] = 1.0f;
            thread Quat_0 _S1042 = _S1035;
            float3 _S1043 = rotate_0(&_S1042, e_3);
            thread Quat_0 _S1044 = qs_2;
            float3 _S1045 = rotate_0(&_S1044, e_3);
            thread Quat_0 _S1046 = qs_2;
            float _S1047 = box_extent_0(&_S1046, _S1039, _S1043);
            sweep_axis_0(_S1043, _S1040, rel_4, _S1036[i_16] + _S1047, &t_in_6, &t_out_1);
            thread Quat_0 _S1048 = _S1035;
            float _S1049 = box_extent_0(&_S1048, _S1036, _S1045);
            sweep_axis_0(_S1045, _S1040, rel_4, _S1049 + _S1039[i_16], &t_in_6, &t_out_1);
            uint j_7 = 0U;
            for(;;)
            {
                if(j_7 < 3U)
                {
                }
                else
                {
                    break;
                }
                thread float3 f_10 = _S1041;
                f_10[j_7] = 1.0f;
                thread Quat_0 _S1050 = qs_2;
                float3 _S1051 = rotate_0(&_S1050, f_10);
                float3 n_5 = cross(_S1043, _S1051);
                float len_0 = length(n_5);
                if(len_0 < 9.99999997475242708e-07f)
                {
                    j_7 = j_7 + 1U;
                    continue;
                }
                float3 n_6 = n_5 / float3(len_0) ;
                thread Quat_0 _S1052 = _S1035;
                float _S1053 = box_extent_0(&_S1052, _S1036, n_6);
                thread Quat_0 _S1054 = qs_2;
                float _S1055 = box_extent_0(&_S1054, _S1039, n_6);
                sweep_axis_0(n_6, _S1040, rel_4, _S1053 + _S1055, &t_in_6, &t_out_1);
                j_7 = j_7 + 1U;
            }
            i_16 = i_16 + 1U;
        }
    }
    else
    {
        i_16 = 0U;
        for(;;)
        {
            if(i_16 < 3U)
            {
            }
            else
            {
                break;
            }
            thread float3 e_4 = float3(0.0f) ;
            e_4[i_16] = 1.0f;
            thread Quat_0 _S1056 = _S1035;
            float3 _S1057 = rotate_0(&_S1056, e_4);
            float o_7 = dot(from_0 - _S1028, _S1057);
            float dv_2 = dot(rel_4, _S1057);
            float ext_36 = _S1036[i_16] + _S1027;
            if((abs(dv_2)) < 9.999999960041972e-13f)
            {
                if((abs(o_7)) > ext_36)
                {
                    t_in_6 = _S1037;
                }
                i_16 = i_16 + 1U;
                continue;
            }
            float ta_3 = (- ext_36 - o_7) / dv_2;
            float tb_3 = (ext_36 - o_7) / dv_2;
            t_in_6 = max(t_in_6, min(ta_3, tb_3));
            t_out_1 = min(t_out_1, max(ta_3, tb_3));
            i_16 = i_16 + 1U;
        }
    }
    uint _S1058 = a_strike_0(&kernelContext_144);
    uint at_15 = _S1058 + 9U * _S1023;
    if(t_in_6 <= t_out_1)
    {
        uint _S1059 = atomic_fetch_min_explicit((&kernelContext_144)->atom_0+(at_15 + 6U), (as_type<uint>((t_in_6))), memory_order_relaxed);
    }
    float3 r_25 = _S1028 - (from_0 + rel_4 * float3(_S1026.w) );
    float along_1 = dot(r_25, d_21);
    float dist_0 = length(r_25 - d_21 * float3(along_1) ) + abs(along_1) * 0.00100000004749745f;
    uint _S1060 = a_strike_dist_0(&kernelContext_144);
    uint _S1061 = (as_type<uint>((dist_0)));
    atomic_store_explicit((&kernelContext_144)->atom_0+(_S1060 + k_32), _S1061, memory_order_relaxed);
    uint _S1062 = atomic_fetch_min_explicit((&kernelContext_144)->atom_0+(at_15 + 7U), _S1061, memory_order_relaxed);
    return;
}

[[kernel]] void fr_strike_nearest(uint3 id_31 [[thread_position_in_grid]], FractureParams_0 constant* params_34 [[buffer(0)]], atomic<uint> device* atom_34 [[buffer(5)]], uint device* work_34 [[buffer(4)]], uint device* sort_34 [[buffer(11)]], packed_float4 device* loads_34 [[buffer(12)]], packed_float4 device* frames_34 [[buffer(6)]], packed_float4 device* bodies_34 [[buffer(7)]], packed_float4 device* chunks_34 [[buffer(1)]], Record_natural_0 device* manifolds_34 [[buffer(10)]], packed_uint4 device* bonds_34 [[buffer(2)]], uint device* args_34 [[buffer(13)]], uint device* info_34 [[buffer(15)]], ScanParams_0 constant* scan_34 [[buffer(14)]], packed_float4 device* parts_34 [[buffer(3)]], packed_float4 device* colliders_34 [[buffer(8)]], packed_uint4 device* collider_info_34 [[buffer(9)]], packed_float4 device* view_chunks_34 [[buffer(17)]], ViewParams_0 constant* view_34 [[buffer(16)]], packed_float4 device* objects_34 [[buffer(18)]], uint device* shot_bodies_34 [[buffer(20)]], float device* lines_34 [[buffer(19)]], packed_float4 device* geometry_34 [[buffer(21)]], packed_float4 device* shots_34 [[buffer(22)]], packed_float4 device* lp_34 [[buffer(24)]], packed_float4 device* ext_37 [[buffer(23)]], packed_float4 device* engine_contacts_34 [[buffer(25)]], CrushParams_0 constant* crush_34 [[buffer(28)]], packed_float4 device* crush_rw_34 [[buffer(27)]], packed_float4 device* crush_tab_34 [[buffer(26)]], packed_float4 device* sw_34 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_145;
    (&kernelContext_145)->params_0 = params_34;
    (&kernelContext_145)->atom_0 = atom_34;
    (&kernelContext_145)->work_0 = work_34;
    (&kernelContext_145)->sort_0 = sort_34;
    (&kernelContext_145)->loads_0 = loads_34;
    (&kernelContext_145)->frames_0 = frames_34;
    (&kernelContext_145)->bodies_0 = bodies_34;
    (&kernelContext_145)->chunks_0 = chunks_34;
    (&kernelContext_145)->manifolds_0 = manifolds_34;
    (&kernelContext_145)->bonds_0 = bonds_34;
    (&kernelContext_145)->args_0 = args_34;
    (&kernelContext_145)->info_0 = info_34;
    (&kernelContext_145)->scan_0 = scan_34;
    (&kernelContext_145)->parts_0 = parts_34;
    (&kernelContext_145)->colliders_0 = colliders_34;
    (&kernelContext_145)->collider_info_0 = collider_info_34;
    (&kernelContext_145)->view_chunks_0 = view_chunks_34;
    (&kernelContext_145)->view_0 = view_34;
    (&kernelContext_145)->objects_0 = objects_34;
    (&kernelContext_145)->shot_bodies_0 = shot_bodies_34;
    (&kernelContext_145)->lines_0 = lines_34;
    (&kernelContext_145)->geometry_0 = geometry_34;
    (&kernelContext_145)->shots_0 = shots_34;
    (&kernelContext_145)->lp_0 = lp_34;
    (&kernelContext_145)->ext_0 = ext_37;
    (&kernelContext_145)->engine_contacts_0 = engine_contacts_34;
    (&kernelContext_145)->crush_0 = crush_34;
    (&kernelContext_145)->crush_rw_0 = crush_rw_34;
    (&kernelContext_145)->crush_tab_0 = crush_tab_34;
    (&kernelContext_145)->sw_0 = sw_34;
    threadgroup array<uint, int(1024)> g_scan_34;
    (&kernelContext_145)->g_scan_0 = &g_scan_34;
    threadgroup array<float, int(64)> g_il_best_34;
    (&kernelContext_145)->g_il_best_0 = &g_il_best_34;
    threadgroup array<float, int(256)> g_gi_x_34;
    (&kernelContext_145)->g_gi_x_0 = &g_gi_x_34;
    threadgroup array<float, int(256)> g_gi_m_34;
    (&kernelContext_145)->g_gi_m_0 = &g_gi_m_34;
    threadgroup array<uint, int(1280)> g_gi_lo_34;
    (&kernelContext_145)->g_gi_lo_0 = &g_gi_lo_34;
    threadgroup array<uint, int(1280)> g_gi_hi_34;
    (&kernelContext_145)->g_gi_hi_0 = &g_gi_hi_34;
    uint k_33 = id_31.x;
    bool _S1063 = live_0(k_33, &kernelContext_145);
    bool _S1064;
    if(!_S1063)
    {
        _S1064 = true;
    }
    else
    {
        _S1064 = ((&kernelContext_145)->params_0->shot_count_0) == 0U;
    }
    if(_S1064)
    {
        return;
    }
    uint _S1065 = body_of_0(k_33, &kernelContext_145);
    thread uint shot_6;
    bool _S1066 = struck_0(_S1065, &shot_6, &kernelContext_145);
    if(!_S1066)
    {
        return;
    }
    uint _S1067 = a_strike_0(&kernelContext_145);
    uint at_16 = _S1067 + 9U * _S1065;
    uint _S1068 = a_strike_dist_0(&kernelContext_145);
    uint _S1069 = atomic_load_explicit((&kernelContext_145)->atom_0+(_S1068 + k_33), memory_order_relaxed);
    uint _S1070 = atomic_load_explicit((&kernelContext_145)->atom_0+(at_16 + 7U), memory_order_relaxed);
    if(_S1069 == _S1070)
    {
        uint _S1071 = atomic_fetch_min_explicit((&kernelContext_145)->atom_0+(at_16 + 8U), k_33, memory_order_relaxed);
    }
    return;
}

float shot_lead_0(uint k_34, float3 d_22, KernelContext_0 thread* kernelContext_146)
{
    bool _S1072 = shot_is_box_0(k_34, kernelContext_146);
    if(!_S1072)
    {
        return (float4(*(kernelContext_146->shots_0+5U * k_34)) ).y;
    }
    thread float3 c_22;
    thread float3 vs_3;
    thread Quat_0 qs_3;
    shot_motion_0(k_34, &c_22, &vs_3, &qs_3, kernelContext_146);
    float3 _S1073 = (float4(*(kernelContext_146->shots_0+(5U * k_34 + 4U))) ).xyz;
    thread Quat_0 _S1074 = qs_3;
    float _S1075 = box_extent_0(&_S1074, _S1073, d_22);
    return _S1075;
}

[[kernel]] void fr_strike_force(uint3 id_32 [[thread_position_in_grid]], FractureParams_0 constant* params_35 [[buffer(0)]], atomic<uint> device* atom_35 [[buffer(5)]], uint device* work_35 [[buffer(4)]], uint device* sort_35 [[buffer(11)]], packed_float4 device* loads_35 [[buffer(12)]], packed_float4 device* frames_35 [[buffer(6)]], packed_float4 device* bodies_35 [[buffer(7)]], packed_float4 device* chunks_35 [[buffer(1)]], Record_natural_0 device* manifolds_35 [[buffer(10)]], packed_uint4 device* bonds_35 [[buffer(2)]], uint device* args_35 [[buffer(13)]], uint device* info_35 [[buffer(15)]], ScanParams_0 constant* scan_35 [[buffer(14)]], packed_float4 device* parts_35 [[buffer(3)]], packed_float4 device* colliders_35 [[buffer(8)]], packed_uint4 device* collider_info_35 [[buffer(9)]], packed_float4 device* view_chunks_35 [[buffer(17)]], ViewParams_0 constant* view_35 [[buffer(16)]], packed_float4 device* objects_35 [[buffer(18)]], uint device* shot_bodies_35 [[buffer(20)]], float device* lines_35 [[buffer(19)]], packed_float4 device* geometry_35 [[buffer(21)]], packed_float4 device* shots_35 [[buffer(22)]], packed_float4 device* lp_35 [[buffer(24)]], packed_float4 device* ext_38 [[buffer(23)]], packed_float4 device* engine_contacts_35 [[buffer(25)]], CrushParams_0 constant* crush_35 [[buffer(28)]], packed_float4 device* crush_rw_35 [[buffer(27)]], packed_float4 device* crush_tab_35 [[buffer(26)]], packed_float4 device* sw_35 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_147;
    (&kernelContext_147)->params_0 = params_35;
    (&kernelContext_147)->atom_0 = atom_35;
    (&kernelContext_147)->work_0 = work_35;
    (&kernelContext_147)->sort_0 = sort_35;
    (&kernelContext_147)->loads_0 = loads_35;
    (&kernelContext_147)->frames_0 = frames_35;
    (&kernelContext_147)->bodies_0 = bodies_35;
    (&kernelContext_147)->chunks_0 = chunks_35;
    (&kernelContext_147)->manifolds_0 = manifolds_35;
    (&kernelContext_147)->bonds_0 = bonds_35;
    (&kernelContext_147)->args_0 = args_35;
    (&kernelContext_147)->info_0 = info_35;
    (&kernelContext_147)->scan_0 = scan_35;
    (&kernelContext_147)->parts_0 = parts_35;
    (&kernelContext_147)->colliders_0 = colliders_35;
    (&kernelContext_147)->collider_info_0 = collider_info_35;
    (&kernelContext_147)->view_chunks_0 = view_chunks_35;
    (&kernelContext_147)->view_0 = view_35;
    (&kernelContext_147)->objects_0 = objects_35;
    (&kernelContext_147)->shot_bodies_0 = shot_bodies_35;
    (&kernelContext_147)->lines_0 = lines_35;
    (&kernelContext_147)->geometry_0 = geometry_35;
    (&kernelContext_147)->shots_0 = shots_35;
    (&kernelContext_147)->lp_0 = lp_35;
    (&kernelContext_147)->ext_0 = ext_38;
    (&kernelContext_147)->engine_contacts_0 = engine_contacts_35;
    (&kernelContext_147)->crush_0 = crush_35;
    (&kernelContext_147)->crush_rw_0 = crush_rw_35;
    (&kernelContext_147)->crush_tab_0 = crush_tab_35;
    (&kernelContext_147)->sw_0 = sw_35;
    threadgroup array<uint, int(1024)> g_scan_35;
    (&kernelContext_147)->g_scan_0 = &g_scan_35;
    threadgroup array<float, int(64)> g_il_best_35;
    (&kernelContext_147)->g_il_best_0 = &g_il_best_35;
    threadgroup array<float, int(256)> g_gi_x_35;
    (&kernelContext_147)->g_gi_x_0 = &g_gi_x_35;
    threadgroup array<float, int(256)> g_gi_m_35;
    (&kernelContext_147)->g_gi_m_0 = &g_gi_m_35;
    threadgroup array<uint, int(1280)> g_gi_lo_35;
    (&kernelContext_147)->g_gi_lo_0 = &g_gi_lo_35;
    threadgroup array<uint, int(1280)> g_gi_hi_35;
    (&kernelContext_147)->g_gi_hi_0 = &g_gi_hi_35;
    uint b_43 = id_32.x;
    bool _S1076;
    if(b_43 >= (params_35->body_count_0))
    {
        _S1076 = true;
    }
    else
    {
        _S1076 = ((&kernelContext_147)->params_0->shot_count_0) == 0U;
    }
    if(_S1076)
    {
        return;
    }
    thread uint shot_7;
    bool _S1077 = struck_0(b_43, &shot_7, &kernelContext_147);
    if(!_S1077)
    {
        return;
    }
    uint _S1078 = a_strike_0(&kernelContext_147);
    uint at_17 = _S1078 + 9U * b_43;
    uint _S1079 = atomic_load_explicit((&kernelContext_147)->atom_0+(at_17 + 6U), memory_order_relaxed);
    float t_in_7 = (as_type<float>((_S1079)));
    uint entry_3 = atomic_load_explicit((&kernelContext_147)->atom_0+(at_17 + 8U), memory_order_relaxed);
    uint _S1080 = strike_at_0(b_43, &kernelContext_147);
    if(!(t_in_7 <= ((&kernelContext_147)->params_0->dt_0)))
    {
        _S1076 = true;
    }
    else
    {
        _S1076 = entry_3 == 4294967295U;
    }
    if(_S1076)
    {
        (*((&kernelContext_147)->frames_0+_S1080))[int(3)] = 0.0f;
        return;
    }
    float4 _S1081 = float4(*((&kernelContext_147)->frames_0+_S1080)) ;
    float3 rel_5 = (float4(*((&kernelContext_147)->frames_0+(_S1080 + 1U))) ).xyz;
    float speed_14 = length(rel_5);
    float3 d_23 = rel_5 / float3(max(speed_14, 9.999999960041972e-13f)) ;
    float4 _S1082 = float4(*((&kernelContext_147)->shots_0+5U * shot_7)) ;
    float _S1083 = shot_lead_0(shot_7, d_23, &kernelContext_147);
    float _S1084 = max(_S1082.z, 0.00100000004749745f);
    float m_imp_0 = _S1082.w;
    float e_imp_0 = (float4(*((&kernelContext_147)->shots_0+(5U * shot_7 + 1U))) ).x;
    float3 contact_17 = _S1081.xyz + rel_5 * float3(t_in_7)  + d_23 * float3(_S1083) ;
    float inv_mass_5 = (float4(*((&kernelContext_147)->bodies_0+7U * b_43)) ).w;
    bool anchored_1 = inv_mass_5 == 0.0f;
    float m_body_1;
    if(anchored_1)
    {
        m_body_1 = 0.0f;
    }
    else
    {
        m_body_1 = 1.0f / inv_mass_5;
    }
    float m_eff_6;
    if(anchored_1)
    {
        m_eff_6 = m_imp_0;
    }
    else
    {
        m_eff_6 = m_imp_0 * m_body_1 / (m_imp_0 + m_body_1);
    }
    float modulus_1 = 1.0f / (1.0f / e_imp_0 + 1.0f / (float4(*((&kernelContext_147)->geometry_0+(3U * entry_3 + 1U))) ).w);
    *((&kernelContext_147)->frames_0+(_S1080 + 2U)) = packed_float4(float4(contact_17, m_eff_6 * speed_14 / (2.86999988555908203f * pow(m_eff_6 * m_eff_6 / (_S1084 * modulus_1 * modulus_1 * max(speed_14, 0.00100000004749745f)), 0.20000000298023224f)))) ;
    return;
}

bool strike_share_breaks_0(uint4 bond_1, float3 contact_18, float force_2, KernelContext_0 thread* kernelContext_148)
{
    thread Quat_0 q_28;
    float3 _S1085 = chunk_box_world_0(bond_1.x, &q_28, kernelContext_148);
    float3 _S1086 = chunk_box_world_0(bond_1.y, &q_28, kernelContext_148);
    float dist_1 = length(float3(0.5f)  * (_S1085 + _S1086) - contact_18);
    return (force_2 * min(1.0f, (as_type<float>((bond_1.w))) / (6.28318548202514648f * max(dist_1 * dist_1, 9.999999960041972e-13f)))) > (as_type<float>((bond_1.z)));
}

[[kernel]] void fr_strike_breaks(uint3 id_33 [[thread_position_in_grid]], FractureParams_0 constant* params_36 [[buffer(0)]], atomic<uint> device* atom_36 [[buffer(5)]], uint device* work_36 [[buffer(4)]], uint device* sort_36 [[buffer(11)]], packed_float4 device* loads_36 [[buffer(12)]], packed_float4 device* frames_36 [[buffer(6)]], packed_float4 device* bodies_36 [[buffer(7)]], packed_float4 device* chunks_36 [[buffer(1)]], Record_natural_0 device* manifolds_36 [[buffer(10)]], packed_uint4 device* bonds_36 [[buffer(2)]], uint device* args_36 [[buffer(13)]], uint device* info_36 [[buffer(15)]], ScanParams_0 constant* scan_36 [[buffer(14)]], packed_float4 device* parts_36 [[buffer(3)]], packed_float4 device* colliders_36 [[buffer(8)]], packed_uint4 device* collider_info_36 [[buffer(9)]], packed_float4 device* view_chunks_36 [[buffer(17)]], ViewParams_0 constant* view_36 [[buffer(16)]], packed_float4 device* objects_36 [[buffer(18)]], uint device* shot_bodies_36 [[buffer(20)]], float device* lines_36 [[buffer(19)]], packed_float4 device* geometry_36 [[buffer(21)]], packed_float4 device* shots_36 [[buffer(22)]], packed_float4 device* lp_36 [[buffer(24)]], packed_float4 device* ext_39 [[buffer(23)]], packed_float4 device* engine_contacts_36 [[buffer(25)]], CrushParams_0 constant* crush_36 [[buffer(28)]], packed_float4 device* crush_rw_36 [[buffer(27)]], packed_float4 device* crush_tab_36 [[buffer(26)]], packed_float4 device* sw_36 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_149;
    (&kernelContext_149)->params_0 = params_36;
    (&kernelContext_149)->atom_0 = atom_36;
    (&kernelContext_149)->work_0 = work_36;
    (&kernelContext_149)->sort_0 = sort_36;
    (&kernelContext_149)->loads_0 = loads_36;
    (&kernelContext_149)->frames_0 = frames_36;
    (&kernelContext_149)->bodies_0 = bodies_36;
    (&kernelContext_149)->chunks_0 = chunks_36;
    (&kernelContext_149)->manifolds_0 = manifolds_36;
    (&kernelContext_149)->bonds_0 = bonds_36;
    (&kernelContext_149)->args_0 = args_36;
    (&kernelContext_149)->info_0 = info_36;
    (&kernelContext_149)->scan_0 = scan_36;
    (&kernelContext_149)->parts_0 = parts_36;
    (&kernelContext_149)->colliders_0 = colliders_36;
    (&kernelContext_149)->collider_info_0 = collider_info_36;
    (&kernelContext_149)->view_chunks_0 = view_chunks_36;
    (&kernelContext_149)->view_0 = view_36;
    (&kernelContext_149)->objects_0 = objects_36;
    (&kernelContext_149)->shot_bodies_0 = shot_bodies_36;
    (&kernelContext_149)->lines_0 = lines_36;
    (&kernelContext_149)->geometry_0 = geometry_36;
    (&kernelContext_149)->shots_0 = shots_36;
    (&kernelContext_149)->lp_0 = lp_36;
    (&kernelContext_149)->ext_0 = ext_39;
    (&kernelContext_149)->engine_contacts_0 = engine_contacts_36;
    (&kernelContext_149)->crush_0 = crush_36;
    (&kernelContext_149)->crush_rw_0 = crush_rw_36;
    (&kernelContext_149)->crush_tab_0 = crush_tab_36;
    (&kernelContext_149)->sw_0 = sw_36;
    threadgroup array<uint, int(1024)> g_scan_36;
    (&kernelContext_149)->g_scan_0 = &g_scan_36;
    threadgroup array<float, int(64)> g_il_best_36;
    (&kernelContext_149)->g_il_best_0 = &g_il_best_36;
    threadgroup array<float, int(256)> g_gi_x_36;
    (&kernelContext_149)->g_gi_x_0 = &g_gi_x_36;
    threadgroup array<float, int(256)> g_gi_m_36;
    (&kernelContext_149)->g_gi_m_0 = &g_gi_m_36;
    threadgroup array<uint, int(1280)> g_gi_lo_36;
    (&kernelContext_149)->g_gi_lo_0 = &g_gi_lo_36;
    threadgroup array<uint, int(1280)> g_gi_hi_36;
    (&kernelContext_149)->g_gi_hi_0 = &g_gi_hi_36;
    uint i_17 = id_33.x;
    bool _S1087;
    if(i_17 >= (params_36->bond_used_0))
    {
        _S1087 = true;
    }
    else
    {
        _S1087 = ((&kernelContext_149)->params_0->shot_count_0) == 0U;
    }
    if(_S1087)
    {
        _S1087 = true;
    }
    else
    {
        uint _S1088 = w_alive_0(&kernelContext_149);
        _S1087 = (*((&kernelContext_149)->work_0+(_S1088 + i_17))) == 0U;
    }
    if(_S1087)
    {
        return;
    }
    uint4 _S1089 = uint4(*((&kernelContext_149)->bonds_0+i_17)) ;
    uint _S1090 = body_of_0(_S1089.x, &kernelContext_149);
    thread uint shot_8;
    bool _S1091 = struck_0(_S1090, &shot_8, &kernelContext_149);
    if(!_S1091)
    {
        return;
    }
    uint _S1092 = strike_at_0(_S1090, &kernelContext_149);
    float4 _S1093 = float4(*((&kernelContext_149)->frames_0+(_S1092 + 2U))) ;
    bool _S1094 = strike_share_breaks_0(_S1089, _S1093.xyz, _S1093.w, &kernelContext_149);
    if(_S1094)
    {
        uint _S1095 = w_alive_0(&kernelContext_149);
        *((&kernelContext_149)->work_0+(_S1095 + i_17)) = 0U;
        uint _S1096 = a_dirty_0(&kernelContext_149);
        uint _S1097 = atomic_fetch_or_explicit((&kernelContext_149)->atom_0+(_S1096 + _S1090), 1U, memory_order_relaxed);
        uint _S1098 = a_counters_1(&kernelContext_149);
        uint _S1099 = atomic_fetch_add_explicit((&kernelContext_149)->atom_0+_S1098, 1U, memory_order_relaxed);
        uint _S1100 = atomic_fetch_add_explicit((&kernelContext_149)->atom_0+(_S1098 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_17, &kernelContext_149);
    }
    return;
}

[[kernel]] void fr_strike_radial(uint3 id_34 [[thread_position_in_grid]], FractureParams_0 constant* params_37 [[buffer(0)]], atomic<uint> device* atom_37 [[buffer(5)]], uint device* work_37 [[buffer(4)]], uint device* sort_37 [[buffer(11)]], packed_float4 device* loads_37 [[buffer(12)]], packed_float4 device* frames_37 [[buffer(6)]], packed_float4 device* bodies_37 [[buffer(7)]], packed_float4 device* chunks_37 [[buffer(1)]], Record_natural_0 device* manifolds_37 [[buffer(10)]], packed_uint4 device* bonds_37 [[buffer(2)]], uint device* args_37 [[buffer(13)]], uint device* info_37 [[buffer(15)]], ScanParams_0 constant* scan_37 [[buffer(14)]], packed_float4 device* parts_37 [[buffer(3)]], packed_float4 device* colliders_37 [[buffer(8)]], packed_uint4 device* collider_info_37 [[buffer(9)]], packed_float4 device* view_chunks_37 [[buffer(17)]], ViewParams_0 constant* view_37 [[buffer(16)]], packed_float4 device* objects_37 [[buffer(18)]], uint device* shot_bodies_37 [[buffer(20)]], float device* lines_37 [[buffer(19)]], packed_float4 device* geometry_37 [[buffer(21)]], packed_float4 device* shots_37 [[buffer(22)]], packed_float4 device* lp_37 [[buffer(24)]], packed_float4 device* ext_40 [[buffer(23)]], packed_float4 device* engine_contacts_37 [[buffer(25)]], CrushParams_0 constant* crush_37 [[buffer(28)]], packed_float4 device* crush_rw_37 [[buffer(27)]], packed_float4 device* crush_tab_37 [[buffer(26)]], packed_float4 device* sw_37 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_150;
    (&kernelContext_150)->params_0 = params_37;
    (&kernelContext_150)->atom_0 = atom_37;
    (&kernelContext_150)->work_0 = work_37;
    (&kernelContext_150)->sort_0 = sort_37;
    (&kernelContext_150)->loads_0 = loads_37;
    (&kernelContext_150)->frames_0 = frames_37;
    (&kernelContext_150)->bodies_0 = bodies_37;
    (&kernelContext_150)->chunks_0 = chunks_37;
    (&kernelContext_150)->manifolds_0 = manifolds_37;
    (&kernelContext_150)->bonds_0 = bonds_37;
    (&kernelContext_150)->args_0 = args_37;
    (&kernelContext_150)->info_0 = info_37;
    (&kernelContext_150)->scan_0 = scan_37;
    (&kernelContext_150)->parts_0 = parts_37;
    (&kernelContext_150)->colliders_0 = colliders_37;
    (&kernelContext_150)->collider_info_0 = collider_info_37;
    (&kernelContext_150)->view_chunks_0 = view_chunks_37;
    (&kernelContext_150)->view_0 = view_37;
    (&kernelContext_150)->objects_0 = objects_37;
    (&kernelContext_150)->shot_bodies_0 = shot_bodies_37;
    (&kernelContext_150)->lines_0 = lines_37;
    (&kernelContext_150)->geometry_0 = geometry_37;
    (&kernelContext_150)->shots_0 = shots_37;
    (&kernelContext_150)->lp_0 = lp_37;
    (&kernelContext_150)->ext_0 = ext_40;
    (&kernelContext_150)->engine_contacts_0 = engine_contacts_37;
    (&kernelContext_150)->crush_0 = crush_37;
    (&kernelContext_150)->crush_rw_0 = crush_rw_37;
    (&kernelContext_150)->crush_tab_0 = crush_tab_37;
    (&kernelContext_150)->sw_0 = sw_37;
    threadgroup array<uint, int(1024)> g_scan_37;
    (&kernelContext_150)->g_scan_0 = &g_scan_37;
    threadgroup array<float, int(64)> g_il_best_37;
    (&kernelContext_150)->g_il_best_0 = &g_il_best_37;
    threadgroup array<float, int(256)> g_gi_x_37;
    (&kernelContext_150)->g_gi_x_0 = &g_gi_x_37;
    threadgroup array<float, int(256)> g_gi_m_37;
    (&kernelContext_150)->g_gi_m_0 = &g_gi_m_37;
    threadgroup array<uint, int(1280)> g_gi_lo_37;
    (&kernelContext_150)->g_gi_lo_0 = &g_gi_lo_37;
    threadgroup array<uint, int(1280)> g_gi_hi_37;
    (&kernelContext_150)->g_gi_hi_0 = &g_gi_hi_37;
    uint i_18 = id_34.x;
    bool _S1101;
    if(i_18 >= (params_37->bond_used_0))
    {
        _S1101 = true;
    }
    else
    {
        _S1101 = ((&kernelContext_150)->params_0->shot_count_0) == 0U;
    }
    if(_S1101)
    {
        _S1101 = true;
    }
    else
    {
        uint _S1102 = w_alive_0(&kernelContext_150);
        _S1101 = (*((&kernelContext_150)->work_0+(_S1102 + i_18))) == 0U;
    }
    if(_S1101)
    {
        return;
    }
    uint4 _S1103 = uint4(*((&kernelContext_150)->bonds_0+i_18)) ;
    uint _S1104 = _S1103.x;
    uint _S1105 = body_of_0(_S1104, &kernelContext_150);
    thread uint shot_9;
    bool _S1106 = struck_0(_S1105, &shot_9, &kernelContext_150);
    if(!_S1106)
    {
        return;
    }
    uint _S1107 = strike_at_0(_S1105, &kernelContext_150);
    float3 contact_19 = (float4(*((&kernelContext_150)->frames_0+(_S1107 + 2U))) ).xyz;
    thread Quat_0 q_29;
    float3 _S1108 = chunk_box_world_0(_S1104, &q_29, &kernelContext_150);
    float3 _S1109 = chunk_box_world_0(_S1103.y, &q_29, &kernelContext_150);
    if((length(float3(0.5f)  * (_S1108 + _S1109) - contact_19)) <= ((&kernelContext_150)->params_0->strike_radius_0))
    {
        uint _S1110 = w_alive_0(&kernelContext_150);
        *((&kernelContext_150)->work_0+(_S1110 + i_18)) = 0U;
        uint _S1111 = a_dirty_0(&kernelContext_150);
        uint _S1112 = atomic_fetch_or_explicit((&kernelContext_150)->atom_0+(_S1111 + _S1105), 1U, memory_order_relaxed);
        uint _S1113 = a_counters_1(&kernelContext_150);
        uint _S1114 = atomic_fetch_add_explicit((&kernelContext_150)->atom_0+_S1113, 1U, memory_order_relaxed);
        uint _S1115 = atomic_fetch_add_explicit((&kernelContext_150)->atom_0+(_S1113 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_18, &kernelContext_150);
    }
    return;
}

uint a_lp_0(uint b_44, KernelContext_0 thread* kernelContext_151)
{
    uint _S1116 = a_strike_0(kernelContext_151);
    return _S1116 + 9U * kernelContext_151->params_0->body_count_0 + 14U * b_44;
}

[[kernel]] void fr_lp_clear(uint3 id_35 [[thread_position_in_grid]], FractureParams_0 constant* params_38 [[buffer(0)]], atomic<uint> device* atom_38 [[buffer(5)]], uint device* work_38 [[buffer(4)]], uint device* sort_38 [[buffer(11)]], packed_float4 device* loads_38 [[buffer(12)]], packed_float4 device* frames_38 [[buffer(6)]], packed_float4 device* bodies_38 [[buffer(7)]], packed_float4 device* chunks_38 [[buffer(1)]], Record_natural_0 device* manifolds_38 [[buffer(10)]], packed_uint4 device* bonds_38 [[buffer(2)]], uint device* args_38 [[buffer(13)]], uint device* info_38 [[buffer(15)]], ScanParams_0 constant* scan_38 [[buffer(14)]], packed_float4 device* parts_38 [[buffer(3)]], packed_float4 device* colliders_38 [[buffer(8)]], packed_uint4 device* collider_info_38 [[buffer(9)]], packed_float4 device* view_chunks_38 [[buffer(17)]], ViewParams_0 constant* view_38 [[buffer(16)]], packed_float4 device* objects_38 [[buffer(18)]], uint device* shot_bodies_38 [[buffer(20)]], float device* lines_38 [[buffer(19)]], packed_float4 device* geometry_38 [[buffer(21)]], packed_float4 device* shots_38 [[buffer(22)]], packed_float4 device* lp_38 [[buffer(24)]], packed_float4 device* ext_41 [[buffer(23)]], packed_float4 device* engine_contacts_38 [[buffer(25)]], CrushParams_0 constant* crush_38 [[buffer(28)]], packed_float4 device* crush_rw_38 [[buffer(27)]], packed_float4 device* crush_tab_38 [[buffer(26)]], packed_float4 device* sw_38 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_152;
    (&kernelContext_152)->params_0 = params_38;
    (&kernelContext_152)->atom_0 = atom_38;
    (&kernelContext_152)->work_0 = work_38;
    (&kernelContext_152)->sort_0 = sort_38;
    (&kernelContext_152)->loads_0 = loads_38;
    (&kernelContext_152)->frames_0 = frames_38;
    (&kernelContext_152)->bodies_0 = bodies_38;
    (&kernelContext_152)->chunks_0 = chunks_38;
    (&kernelContext_152)->manifolds_0 = manifolds_38;
    (&kernelContext_152)->bonds_0 = bonds_38;
    (&kernelContext_152)->args_0 = args_38;
    (&kernelContext_152)->info_0 = info_38;
    (&kernelContext_152)->scan_0 = scan_38;
    (&kernelContext_152)->parts_0 = parts_38;
    (&kernelContext_152)->colliders_0 = colliders_38;
    (&kernelContext_152)->collider_info_0 = collider_info_38;
    (&kernelContext_152)->view_chunks_0 = view_chunks_38;
    (&kernelContext_152)->view_0 = view_38;
    (&kernelContext_152)->objects_0 = objects_38;
    (&kernelContext_152)->shot_bodies_0 = shot_bodies_38;
    (&kernelContext_152)->lines_0 = lines_38;
    (&kernelContext_152)->geometry_0 = geometry_38;
    (&kernelContext_152)->shots_0 = shots_38;
    (&kernelContext_152)->lp_0 = lp_38;
    (&kernelContext_152)->ext_0 = ext_41;
    (&kernelContext_152)->engine_contacts_0 = engine_contacts_38;
    (&kernelContext_152)->crush_0 = crush_38;
    (&kernelContext_152)->crush_rw_0 = crush_rw_38;
    (&kernelContext_152)->crush_tab_0 = crush_tab_38;
    (&kernelContext_152)->sw_0 = sw_38;
    threadgroup array<uint, int(1024)> g_scan_38;
    (&kernelContext_152)->g_scan_0 = &g_scan_38;
    threadgroup array<float, int(64)> g_il_best_38;
    (&kernelContext_152)->g_il_best_0 = &g_il_best_38;
    threadgroup array<float, int(256)> g_gi_x_38;
    (&kernelContext_152)->g_gi_x_0 = &g_gi_x_38;
    threadgroup array<float, int(256)> g_gi_m_38;
    (&kernelContext_152)->g_gi_m_0 = &g_gi_m_38;
    threadgroup array<uint, int(1280)> g_gi_lo_38;
    (&kernelContext_152)->g_gi_lo_0 = &g_gi_lo_38;
    threadgroup array<uint, int(1280)> g_gi_hi_38;
    (&kernelContext_152)->g_gi_hi_0 = &g_gi_hi_38;
    uint b_45 = id_35.x;
    if(b_45 >= (params_38->body_count_0))
    {
        return;
    }
    uint _S1117 = a_lp_0(b_45, &kernelContext_152);
    uint w_7 = 0U;
    for(;;)
    {
        if(w_7 < 12U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_152)->atom_0+(_S1117 + w_7), 0U, memory_order_relaxed);
        w_7 = w_7 + 1U;
    }
    atomic_store_explicit((&kernelContext_152)->atom_0+(_S1117 + 12U), 4294967295U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_152)->atom_0+(_S1117 + 13U), 0U, memory_order_relaxed);
    return;
}

uint st_f_0(uint k_35, uint state_0)
{
    return 22U * k_35 + state_0 + 6U;
}

uint lp_f_0(uint k_36)
{
    return st_f_0(k_36, 0U);
}

void add64w_0(uint at_18, float value_4, float scale_3, KernelContext_0 thread* kernelContext_153)
{
    float x_6 = round(value_4 * scale_3);
    float x_7;
    if(!((abs(x_6)) < 3.99999993722699776e+18f))
    {
        uint _S1118 = a_counters_1(kernelContext_153);
        uint _S1119 = atomic_fetch_or_explicit(kernelContext_153->atom_0+(_S1118 + 3U), 2U, memory_order_relaxed);
        x_7 = 0.0f;
    }
    else
    {
        x_7 = x_6;
    }
    float u_9 = abs(x_7);
    float h_6 = floor(u_9 * 2.32830643653869629e-10f);
    uint lo_4 = uint(u_9 - h_6 * 4.294967296e+09f);
    uint hi_4 = uint(h_6);
    uint lo_5;
    uint hi_5;
    if(x_7 < 0.0f)
    {
        uint lo_6 = ~lo_4 + 1U;
        uint _S1120 = ~hi_4;
        if(lo_6 == 0U)
        {
            lo_5 = 1U;
        }
        else
        {
            lo_5 = 0U;
        }
        uint _S1121 = _S1120 + lo_5;
        lo_5 = lo_6;
        hi_5 = _S1121;
    }
    else
    {
        lo_5 = lo_4;
        hi_5 = hi_4;
    }
    uint old_1 = atomic_fetch_add_explicit(kernelContext_153->atom_0+at_18, lo_5, memory_order_relaxed);
    uint carry_1;
    if((old_1 + lo_5) < old_1)
    {
        carry_1 = 1U;
    }
    else
    {
        carry_1 = 0U;
    }
    uint hi_6 = hi_5 + carry_1;
    if(hi_6 != 0U)
    {
        uint _S1122 = atomic_fetch_add_explicit(kernelContext_153->atom_0+(at_18 + 1U), hi_6, memory_order_relaxed);
    }
    return;
}

void add64w_1(uint at_19, float value_5, float scale_4, KernelContext_0 thread* kernelContext_154)
{
    float x_8 = round(value_5 * scale_4);
    float x_9;
    if(!((abs(x_8)) < 3.99999993722699776e+18f))
    {
        uint _S1123 = a_counters_1(kernelContext_154);
        uint _S1124 = atomic_fetch_or_explicit(kernelContext_154->atom_0+(_S1123 + 3U), 2U, memory_order_relaxed);
        x_9 = 0.0f;
    }
    else
    {
        x_9 = x_8;
    }
    float u_10 = abs(x_9);
    float h_7 = floor(u_10 * 2.32830643653869629e-10f);
    uint lo_7 = uint(u_10 - h_7 * 4.294967296e+09f);
    uint hi_7 = uint(h_7);
    uint lo_8;
    uint hi_8;
    if(x_9 < 0.0f)
    {
        uint lo_9 = ~lo_7 + 1U;
        uint _S1125 = ~hi_7;
        if(lo_9 == 0U)
        {
            lo_8 = 1U;
        }
        else
        {
            lo_8 = 0U;
        }
        uint _S1126 = _S1125 + lo_8;
        lo_8 = lo_9;
        hi_8 = _S1126;
    }
    else
    {
        lo_8 = lo_7;
        hi_8 = hi_7;
    }
    uint old_2 = atomic_fetch_add_explicit(kernelContext_154->atom_0+at_19, lo_8, memory_order_relaxed);
    uint carry_2;
    if((old_2 + lo_8) < old_2)
    {
        carry_2 = 1U;
    }
    else
    {
        carry_2 = 0U;
    }
    uint hi_9 = hi_8 + carry_2;
    if(hi_9 != 0U)
    {
        uint _S1127 = atomic_fetch_add_explicit(kernelContext_154->atom_0+(at_19 + 1U), hi_9, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_lp_sum(uint3 id_36 [[thread_position_in_grid]], FractureParams_0 constant* params_39 [[buffer(0)]], atomic<uint> device* atom_39 [[buffer(5)]], uint device* work_39 [[buffer(4)]], uint device* sort_39 [[buffer(11)]], packed_float4 device* loads_39 [[buffer(12)]], packed_float4 device* frames_39 [[buffer(6)]], packed_float4 device* bodies_39 [[buffer(7)]], packed_float4 device* chunks_39 [[buffer(1)]], Record_natural_0 device* manifolds_39 [[buffer(10)]], packed_uint4 device* bonds_39 [[buffer(2)]], uint device* args_39 [[buffer(13)]], uint device* info_39 [[buffer(15)]], ScanParams_0 constant* scan_39 [[buffer(14)]], packed_float4 device* parts_39 [[buffer(3)]], packed_float4 device* colliders_39 [[buffer(8)]], packed_uint4 device* collider_info_39 [[buffer(9)]], packed_float4 device* view_chunks_39 [[buffer(17)]], ViewParams_0 constant* view_39 [[buffer(16)]], packed_float4 device* objects_39 [[buffer(18)]], uint device* shot_bodies_39 [[buffer(20)]], float device* lines_39 [[buffer(19)]], packed_float4 device* geometry_39 [[buffer(21)]], packed_float4 device* shots_39 [[buffer(22)]], packed_float4 device* lp_39 [[buffer(24)]], packed_float4 device* ext_42 [[buffer(23)]], packed_float4 device* engine_contacts_39 [[buffer(25)]], CrushParams_0 constant* crush_39 [[buffer(28)]], packed_float4 device* crush_rw_39 [[buffer(27)]], packed_float4 device* crush_tab_39 [[buffer(26)]], packed_float4 device* sw_39 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_155;
    (&kernelContext_155)->params_0 = params_39;
    (&kernelContext_155)->atom_0 = atom_39;
    (&kernelContext_155)->work_0 = work_39;
    (&kernelContext_155)->sort_0 = sort_39;
    (&kernelContext_155)->loads_0 = loads_39;
    (&kernelContext_155)->frames_0 = frames_39;
    (&kernelContext_155)->bodies_0 = bodies_39;
    (&kernelContext_155)->chunks_0 = chunks_39;
    (&kernelContext_155)->manifolds_0 = manifolds_39;
    (&kernelContext_155)->bonds_0 = bonds_39;
    (&kernelContext_155)->args_0 = args_39;
    (&kernelContext_155)->info_0 = info_39;
    (&kernelContext_155)->scan_0 = scan_39;
    (&kernelContext_155)->parts_0 = parts_39;
    (&kernelContext_155)->colliders_0 = colliders_39;
    (&kernelContext_155)->collider_info_0 = collider_info_39;
    (&kernelContext_155)->view_chunks_0 = view_chunks_39;
    (&kernelContext_155)->view_0 = view_39;
    (&kernelContext_155)->objects_0 = objects_39;
    (&kernelContext_155)->shot_bodies_0 = shot_bodies_39;
    (&kernelContext_155)->lines_0 = lines_39;
    (&kernelContext_155)->geometry_0 = geometry_39;
    (&kernelContext_155)->shots_0 = shots_39;
    (&kernelContext_155)->lp_0 = lp_39;
    (&kernelContext_155)->ext_0 = ext_42;
    (&kernelContext_155)->engine_contacts_0 = engine_contacts_39;
    (&kernelContext_155)->crush_0 = crush_39;
    (&kernelContext_155)->crush_rw_0 = crush_rw_39;
    (&kernelContext_155)->crush_tab_0 = crush_tab_39;
    (&kernelContext_155)->sw_0 = sw_39;
    threadgroup array<uint, int(1024)> g_scan_39;
    (&kernelContext_155)->g_scan_0 = &g_scan_39;
    threadgroup array<float, int(64)> g_il_best_39;
    (&kernelContext_155)->g_il_best_0 = &g_il_best_39;
    threadgroup array<float, int(256)> g_gi_x_39;
    (&kernelContext_155)->g_gi_x_0 = &g_gi_x_39;
    threadgroup array<float, int(256)> g_gi_m_39;
    (&kernelContext_155)->g_gi_m_0 = &g_gi_m_39;
    threadgroup array<uint, int(1280)> g_gi_lo_39;
    (&kernelContext_155)->g_gi_lo_0 = &g_gi_lo_39;
    threadgroup array<uint, int(1280)> g_gi_hi_39;
    (&kernelContext_155)->g_gi_hi_0 = &g_gi_hi_39;
    uint k_37 = id_36.x;
    if(k_37 >= (params_39->chunk_count_0))
    {
        return;
    }
    uint _S1128 = body_of_0(k_37, &kernelContext_155);
    thread Quat_0 q_30;
    thread float3 origin_7;
    structure_pose_0(_S1128, 7U * _S1128, &q_30, &origin_7, &kernelContext_155);
    thread Quat_0 _S1129 = q_30;
    Quat_0 _S1130 = conj_0(&_S1129);
    float4 _S1131 = float4(*((&kernelContext_155)->chunks_0+4U * k_37)) ;
    uint _S1132 = l_vec_0(&kernelContext_155);
    uint _S1133 = _S1132 + 2U * k_37;
    float3 _S1134 = (float4(*((&kernelContext_155)->loads_0+_S1133)) ).xyz;
    thread Quat_0 _S1135 = _S1130;
    float3 _S1136 = rotate_0(&_S1135, _S1134);
    float _S1137 = _S1131.w;
    float3 _S1138 = float3((&kernelContext_155)->params_0->gx_0, (&kernelContext_155)->params_0->gy_0, (&kernelContext_155)->params_0->gz_0);
    thread Quat_0 _S1139 = _S1130;
    float3 _S1140 = rotate_0(&_S1139, _S1138);
    float3 f_11 = _S1136 + float3(_S1137)  * _S1140;
    float3 _S1141 = (float4(*((&kernelContext_155)->loads_0+(_S1133 + 1U))) ).xyz;
    thread Quat_0 _S1142 = _S1130;
    float3 _S1143 = rotate_0(&_S1142, _S1141);
    uint _S1144 = lp_f_0(k_37);
    *((&kernelContext_155)->lp_0+_S1144) = packed_float4(float4(f_11, 0.0f)) ;
    *((&kernelContext_155)->lp_0+(_S1144 + 1U)) = packed_float4(float4(_S1143, 0.0f)) ;
    float3 _S1145 = _S1143 + cross(_S1131.xyz - (float4(*((&kernelContext_155)->frames_0+2U * _S1128)) ).xyz, f_11);
    uint _S1146 = a_lp_0(_S1128, &kernelContext_155);
    uint a_8 = 0U;
    for(;;)
    {
        if(a_8 < 3U)
        {
        }
        else
        {
            break;
        }
        uint _S1147 = 2U * a_8;
        add64w_0(_S1146 + _S1147, f_11[a_8], (&kernelContext_155)->params_0->lp_scale_0, &kernelContext_155);
        add64w_0(_S1146 + 6U + _S1147, _S1145[a_8], (&kernelContext_155)->params_0->lp_scale_0, &kernelContext_155);
        a_8 = a_8 + 1U;
    }
    uint _S1148 = atomic_fetch_min_explicit((&kernelContext_155)->atom_0+(_S1146 + 12U), k_37, memory_order_relaxed);
    if(((&kernelContext_155)->info_0[k_37] & 1U) != 0U)
    {
        atomic_store_explicit((&kernelContext_155)->atom_0+(_S1146 + 13U), 1U, memory_order_relaxed);
    }
    return;
}

float3 read64w3_0(uint at_20, float scale_5, KernelContext_0 thread* kernelContext_156)
{
    float _S1149 = read64_1(at_20, scale_5, kernelContext_156);
    float _S1150 = read64_1(at_20 + 2U, scale_5, kernelContext_156);
    float _S1151 = read64_1(at_20 + 4U, scale_5, kernelContext_156);
    return float3(_S1149, _S1150, _S1151);
}

[[kernel]] void fr_lp_relief(uint3 id_37 [[thread_position_in_grid]], FractureParams_0 constant* params_40 [[buffer(0)]], atomic<uint> device* atom_40 [[buffer(5)]], uint device* work_40 [[buffer(4)]], uint device* sort_40 [[buffer(11)]], packed_float4 device* loads_40 [[buffer(12)]], packed_float4 device* frames_40 [[buffer(6)]], packed_float4 device* bodies_40 [[buffer(7)]], packed_float4 device* chunks_40 [[buffer(1)]], Record_natural_0 device* manifolds_40 [[buffer(10)]], packed_uint4 device* bonds_40 [[buffer(2)]], uint device* args_40 [[buffer(13)]], uint device* info_40 [[buffer(15)]], ScanParams_0 constant* scan_40 [[buffer(14)]], packed_float4 device* parts_40 [[buffer(3)]], packed_float4 device* colliders_40 [[buffer(8)]], packed_uint4 device* collider_info_40 [[buffer(9)]], packed_float4 device* view_chunks_40 [[buffer(17)]], ViewParams_0 constant* view_40 [[buffer(16)]], packed_float4 device* objects_40 [[buffer(18)]], uint device* shot_bodies_40 [[buffer(20)]], float device* lines_40 [[buffer(19)]], packed_float4 device* geometry_40 [[buffer(21)]], packed_float4 device* shots_40 [[buffer(22)]], packed_float4 device* lp_40 [[buffer(24)]], packed_float4 device* ext_43 [[buffer(23)]], packed_float4 device* engine_contacts_40 [[buffer(25)]], CrushParams_0 constant* crush_40 [[buffer(28)]], packed_float4 device* crush_rw_40 [[buffer(27)]], packed_float4 device* crush_tab_40 [[buffer(26)]], packed_float4 device* sw_40 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_157;
    (&kernelContext_157)->params_0 = params_40;
    (&kernelContext_157)->atom_0 = atom_40;
    (&kernelContext_157)->work_0 = work_40;
    (&kernelContext_157)->sort_0 = sort_40;
    (&kernelContext_157)->loads_0 = loads_40;
    (&kernelContext_157)->frames_0 = frames_40;
    (&kernelContext_157)->bodies_0 = bodies_40;
    (&kernelContext_157)->chunks_0 = chunks_40;
    (&kernelContext_157)->manifolds_0 = manifolds_40;
    (&kernelContext_157)->bonds_0 = bonds_40;
    (&kernelContext_157)->args_0 = args_40;
    (&kernelContext_157)->info_0 = info_40;
    (&kernelContext_157)->scan_0 = scan_40;
    (&kernelContext_157)->parts_0 = parts_40;
    (&kernelContext_157)->colliders_0 = colliders_40;
    (&kernelContext_157)->collider_info_0 = collider_info_40;
    (&kernelContext_157)->view_chunks_0 = view_chunks_40;
    (&kernelContext_157)->view_0 = view_40;
    (&kernelContext_157)->objects_0 = objects_40;
    (&kernelContext_157)->shot_bodies_0 = shot_bodies_40;
    (&kernelContext_157)->lines_0 = lines_40;
    (&kernelContext_157)->geometry_0 = geometry_40;
    (&kernelContext_157)->shots_0 = shots_40;
    (&kernelContext_157)->lp_0 = lp_40;
    (&kernelContext_157)->ext_0 = ext_43;
    (&kernelContext_157)->engine_contacts_0 = engine_contacts_40;
    (&kernelContext_157)->crush_0 = crush_40;
    (&kernelContext_157)->crush_rw_0 = crush_rw_40;
    (&kernelContext_157)->crush_tab_0 = crush_tab_40;
    (&kernelContext_157)->sw_0 = sw_40;
    threadgroup array<uint, int(1024)> g_scan_40;
    (&kernelContext_157)->g_scan_0 = &g_scan_40;
    threadgroup array<float, int(64)> g_il_best_40;
    (&kernelContext_157)->g_il_best_0 = &g_il_best_40;
    threadgroup array<float, int(256)> g_gi_x_40;
    (&kernelContext_157)->g_gi_x_0 = &g_gi_x_40;
    threadgroup array<float, int(256)> g_gi_m_40;
    (&kernelContext_157)->g_gi_m_0 = &g_gi_m_40;
    threadgroup array<uint, int(1280)> g_gi_lo_40;
    (&kernelContext_157)->g_gi_lo_0 = &g_gi_lo_40;
    threadgroup array<uint, int(1280)> g_gi_hi_40;
    (&kernelContext_157)->g_gi_hi_0 = &g_gi_hi_40;
    uint k_38 = id_37.x;
    if(k_38 >= (params_40->chunk_count_0))
    {
        return;
    }
    uint _S1152 = body_of_0(k_38, &kernelContext_157);
    uint _S1153 = a_lp_0(_S1152, &kernelContext_157);
    uint _S1154 = atomic_load_explicit((&kernelContext_157)->atom_0+(_S1153 + 13U), memory_order_relaxed);
    bool supported_0 = _S1154 != 0U;
    bool fixed_1;
    if(((&kernelContext_157)->info_0[k_38] & 1U) != 0U)
    {
        fixed_1 = true;
    }
    else
    {
        if(!supported_0)
        {
            uint _S1155 = atomic_load_explicit((&kernelContext_157)->atom_0+(_S1153 + 12U), memory_order_relaxed);
            fixed_1 = _S1155 == k_38;
        }
        else
        {
            fixed_1 = false;
        }
    }
    uint _S1156 = lp_f_0(k_38);
    thread float4 f_12 = float4(*((&kernelContext_157)->lp_0+_S1156)) ;
    uint _S1157 = _S1156 + 1U;
    thread float4 t_12 = float4(*((&kernelContext_157)->lp_0+_S1157)) ;
    uint b_46 = 7U * _S1152;
    float inv_mass_6 = (float4(*((&kernelContext_157)->bodies_0+b_46)) ).w;
    bool _S1158;
    if(!supported_0)
    {
        _S1158 = inv_mass_6 > 0.0f;
    }
    else
    {
        _S1158 = false;
    }
    if(_S1158)
    {
        float3 _S1159 = read64w3_0(_S1153, (&kernelContext_157)->params_0->lp_scale_0, &kernelContext_157);
        float3 _S1160 = read64w3_0(_S1153 + 6U, (&kernelContext_157)->params_0->lp_scale_0, &kernelContext_157);
        uint _S1161 = 2U * _S1152;
        Quat_0 p_17 = quat_of_0(float4(*((&kernelContext_157)->frames_0+(_S1161 + 1U))) );
        float3 _S1162 = (float4(*((&kernelContext_157)->bodies_0+(b_46 + 2U))) ).xyz;
        thread Quat_0 _S1163 = p_17;
        Quat_0 _S1164 = conj_0(&_S1163);
        thread Quat_0 _S1165 = _S1164;
        float3 _S1166 = rotate_0(&_S1165, _S1160);
        float3 _S1167 = _S1162 * _S1166;
        thread Quat_0 _S1168 = p_17;
        float3 _S1169 = rotate_0(&_S1168, _S1167);
        uint _S1170 = 4U * k_38;
        float4 _S1171 = float4(*((&kernelContext_157)->chunks_0+_S1170)) ;
        float4 _S1172 = float4(*((&kernelContext_157)->chunks_0+(_S1170 + 1U))) ;
        float4 _S1173 = float4(*((&kernelContext_157)->chunks_0+(_S1170 + 2U))) ;
        f_12.xyz = f_12.xyz - float3(_S1171.w)  * (_S1159 * float3(inv_mass_6)  + cross(_S1169, _S1171.xyz - (float4(*((&kernelContext_157)->frames_0+_S1161)) ).xyz));
        float _S1174 = _S1169.x;
        float _S1175 = _S1172.w;
        float _S1176 = _S1169.y;
        float _S1177 = _S1173.x;
        float _S1178 = _S1169.z;
        float _S1179 = _S1173.y;
        t_12.xyz = t_12.xyz - float3(_S1172.x * _S1174 + _S1175 * _S1176 + _S1177 * _S1178, _S1175 * _S1174 + _S1172.y * _S1176 + _S1179 * _S1178, _S1177 * _S1174 + _S1179 * _S1176 + _S1172.z * _S1178);
    }
    float _S1180;
    if(fixed_1)
    {
        _S1180 = 1.0f;
    }
    else
    {
        _S1180 = 0.0f;
    }
    f_12.w = _S1180;
    *((&kernelContext_157)->lp_0+_S1156) = packed_float4(f_12) ;
    *((&kernelContext_157)->lp_0+_S1157) = packed_float4(t_12) ;
    return;
}

uint adj_bond_0(uint at_21, KernelContext_0 thread* kernelContext_158)
{
    return (as_type<uint>(((float4(*(kernelContext_158->ext_0+(kernelContext_158->params_0->ext_adj_0 + at_21 / 4U))) )[at_21 % 4U])));
}

uint lp_intact_0(uint k_39, KernelContext_0 thread* kernelContext_159)
{
    float4 _S1181 = float4(*(kernelContext_159->ext_0+(kernelContext_159->params_0->ext_chunks_0 + 4U * k_39))) ;
    uint _S1182 = (as_type<uint>((_S1181.x)));
    uint _S1183 = (as_type<uint>((_S1181.y)));
    uint e_5 = 0U;
    uint intact_0 = 0U;
    for(;;)
    {
        if(e_5 < _S1183)
        {
        }
        else
        {
            break;
        }
        uint _S1184 = w_alive_0(kernelContext_159);
        uint _S1185 = adj_bond_0(_S1182 + e_5, kernelContext_159);
        uint _S1186;
        if((*(kernelContext_159->work_0+(_S1184 + _S1185))) != 0U)
        {
            _S1186 = 1U;
        }
        else
        {
            _S1186 = 0U;
        }
        uint intact_1 = intact_0 + _S1186;
        e_5 = e_5 + 1U;
        intact_0 = intact_1;
    }
    return intact_0;
}

uint lp_l_0(uint k_40)
{
    return 22U * k_40 + 8U;
}

struct JointBond_0
{
    float4 geom0_0;
    float4 geom1_0;
    float4 stiff0_0;
    float4 stiff1_0;
    float4 rebar0_0;
    float4 rebar1_0;
    uint4 ids_3;
};

struct LpBond_0
{
    float3 centroid_0;
    float3 n_7;
    float3 t1_2;
    float3 t2_0;
    JointBond_0 law_0;
};

LpBond_0 lp_bond_0(uint i_19, KernelContext_0 thread* kernelContext_160)
{
    uint o_8 = 10U * i_19;
    thread LpBond_0 b_47;
    (&b_47)->centroid_0 = (float4(*(kernelContext_160->ext_0+o_8)) ).xyz;
    float3 _S1187 = (float4(*(kernelContext_160->ext_0+(o_8 + 1U))) ).xyz;
    (&b_47)->n_7 = _S1187;
    float3 _S1188 = (float4(*(kernelContext_160->ext_0+(o_8 + 2U))) ).xyz;
    (&b_47)->t1_2 = _S1188;
    (&b_47)->t2_0 = cross(_S1187, _S1188);
    (&(&b_47)->law_0)->geom0_0 = float4(*(kernelContext_160->ext_0+(o_8 + 3U))) ;
    (&(&b_47)->law_0)->geom1_0 = float4(*(kernelContext_160->ext_0+(o_8 + 4U))) ;
    (&(&b_47)->law_0)->stiff0_0 = float4(*(kernelContext_160->ext_0+(o_8 + 5U))) ;
    (&(&b_47)->law_0)->stiff1_0 = float4(*(kernelContext_160->ext_0+(o_8 + 6U))) ;
    (&(&b_47)->law_0)->rebar0_0 = float4(*(kernelContext_160->ext_0+(o_8 + 7U))) ;
    (&(&b_47)->law_0)->rebar1_0 = float4(*(kernelContext_160->ext_0+(o_8 + 8U))) ;
    (&(&b_47)->law_0)->ids_3 = (as_type<uint4>((float4(*(kernelContext_160->ext_0+(o_8 + 9U))) )));
    return b_47;
}

uint tri_0(uint i_20, uint j_8)
{
    return i_20 * (i_20 + 1U) / 2U + j_8;
}

bool lp_factor_shifted_0(uint k_41, const array<array<float, int(6)>, int(6)> thread* d_24, uint intact_2, KernelContext_0 thread* kernelContext_161)
{
    uint j2_0;
    float s_11;
    float s_12;
    float _S1189 = max((*d_24)[int(0)][int(0)], max((*d_24)[int(1)][int(1)], (*d_24)[int(2)][int(2)]));
    float _S1190 = max((*d_24)[int(3)][int(3)], max((*d_24)[int(4)][int(4)], (*d_24)[int(5)][int(5)]));
    bool ok_0;
    if(!(_S1189 > 0.0f))
    {
        ok_0 = true;
    }
    else
    {
        ok_0 = !(_S1190 > 0.0f);
    }
    if(ok_0)
    {
        return false;
    }
    uint attempt_0 = 0U;
    float shift_0 = 9.99999997475242708e-07f;
    for(;;)
    {
        if(attempt_0 < 4U)
        {
        }
        else
        {
            break;
        }
        thread array<float, int(21)> l_0;
        uint z0_0 = 0U;
        for(;;)
        {
            if(z0_0 < 21U)
            {
            }
            else
            {
                break;
            }
            l_0[z0_0] = 0.0f;
            z0_0 = z0_0 + 1U;
        }
        ok_0 = true;
        uint i2_0 = 0U;
        for(;;)
        {
            if(i2_0 < 6U)
            {
            }
            else
            {
                break;
            }
            bool ok_1 = ok_0;
            j2_0 = 0U;
            for(;;)
            {
                if(j2_0 <= i2_0)
                {
                }
                else
                {
                    break;
                }
                float _S1191 = (*d_24)[i2_0][j2_0];
                bool _S1192 = i2_0 == j2_0;
                if(_S1192)
                {
                    if(i2_0 < 3U)
                    {
                        s_11 = _S1189;
                    }
                    else
                    {
                        s_11 = _S1190;
                    }
                    s_11 = _S1191 + shift_0 * s_11;
                }
                else
                {
                    s_11 = _S1191;
                }
                uint p3_0 = 0U;
                s_12 = s_11;
                for(;;)
                {
                    if(p3_0 < j2_0)
                    {
                    }
                    else
                    {
                        break;
                    }
                    float s_13 = s_12 - l_0[tri_0(i2_0, p3_0)] * l_0[tri_0(j2_0, p3_0)];
                    p3_0 = p3_0 + 1U;
                    s_12 = s_13;
                }
                if(_S1192)
                {
                    bool _S1193;
                    if(ok_1)
                    {
                        _S1193 = s_12 > 0.0f;
                    }
                    else
                    {
                        _S1193 = false;
                    }
                    l_0[tri_0(i2_0, i2_0)] = sqrt(max(s_12, 1.00000000317107685e-30f));
                    ok_1 = _S1193;
                }
                else
                {
                    l_0[tri_0(i2_0, j2_0)] = s_12 / l_0[tri_0(j2_0, j2_0)];
                }
                j2_0 = j2_0 + 1U;
            }
            uint _S1194 = i2_0 + 1U;
            ok_0 = ok_1;
            i2_0 = _S1194;
        }
        if(ok_0)
        {
            j2_0 = 0U;
            for(;;)
            {
                if(j2_0 < 6U)
                {
                }
                else
                {
                    break;
                }
                packed_float4 device* _S1195 = kernelContext_161->lp_0+(lp_l_0(k_41) + j2_0);
                uint _S1196 = 4U * j2_0;
                float _S1197 = l_0[_S1196];
                uint _S1198 = _S1196 + 1U;
                if(_S1198 < 21U)
                {
                    shift_0 = l_0[_S1198];
                }
                else
                {
                    shift_0 = 0.0f;
                }
                uint _S1199 = _S1196 + 2U;
                if(_S1199 < 21U)
                {
                    s_11 = l_0[_S1199];
                }
                else
                {
                    s_11 = 0.0f;
                }
                if(j2_0 == 5U)
                {
                    s_12 = (as_type<float>((intact_2 + 1U)));
                }
                else
                {
                    s_12 = l_0[_S1196 + 3U];
                }
                *_S1195 = packed_float4(float4(_S1197, shift_0, s_11, s_12)) ;
                j2_0 = j2_0 + 1U;
            }
            return true;
        }
        float shift_1 = shift_0 * 10.0f;
        attempt_0 = attempt_0 + 1U;
        shift_0 = shift_1;
    }
    return false;
}

bool lp_factor_0(uint k_42, KernelContext_0 thread* kernelContext_162)
{
    uint q_31;
    uint a_9;
    uint p2_0;
    uint q2_0;
    uint a2_0;
    float s_14;
    uint _S1200 = lp_intact_0(k_42, kernelContext_162);
    uint _S1201 = lp_l_0(k_42);
    uint _S1202 = _S1200 + 1U;
    if((as_type<uint>(((float4(*(kernelContext_162->lp_0+(_S1201 + 5U))) ).w))) == _S1202)
    {
        return true;
    }
    thread array<array<float, int(6)>, int(6)> d_25;
    uint p_18 = 0U;
    for(;;)
    {
        if(p_18 < 6U)
        {
        }
        else
        {
            break;
        }
        q_31 = 0U;
        for(;;)
        {
            if(q_31 < 6U)
            {
            }
            else
            {
                break;
            }
            d_25[p_18][q_31] = 0.0f;
            q_31 = q_31 + 1U;
        }
        p_18 = p_18 + 1U;
    }
    uint _S1203 = 4U * k_42;
    float4 _S1204 = float4(*(kernelContext_162->ext_0+(kernelContext_162->params_0->ext_chunks_0 + _S1203))) ;
    uint _S1205 = (as_type<uint>((_S1204.x)));
    uint _S1206 = (as_type<uint>((_S1204.y)));
    q_31 = 0U;
    for(;;)
    {
        if(q_31 < _S1206)
        {
        }
        else
        {
            break;
        }
        uint _S1207 = adj_bond_0(_S1205 + q_31, kernelContext_162);
        uint _S1208 = w_alive_0(kernelContext_162);
        if((*(kernelContext_162->work_0+(_S1208 + _S1207))) == 0U)
        {
            q_31 = q_31 + 1U;
            continue;
        }
        LpBond_0 _S1209 = lp_bond_0(_S1207, kernelContext_162);
        float3 _S1210 = _S1209.centroid_0 - (float4(*(kernelContext_162->chunks_0+_S1203)) ).xyz;
        float _S1211 = _S1209.law_0.stiff0_0.y;
        array<float, int(6)> _S1212 = { { _S1211, _S1211, _S1209.law_0.stiff0_0.x, _S1209.law_0.stiff0_0.z, _S1209.law_0.stiff0_0.w, _S1209.law_0.stiff1_0.x } };
        array<float3, int(3)> _S1213 = { { _S1209.t1_2, _S1209.t2_0, _S1209.n_7 } };
        thread array<array<float, int(6)>, int(6)> j_9;
        a_9 = 0U;
        for(;;)
        {
            if(a_9 < 3U)
            {
            }
            else
            {
                break;
            }
            float3 c_23 = cross(_S1210, _S1213[a_9]);
            float _S1214 = _S1213[a_9].x;
            j_9[a_9][int(0)] = _S1214;
            float _S1215 = _S1213[a_9].y;
            j_9[a_9][int(1)] = _S1215;
            float _S1216 = _S1213[a_9].z;
            j_9[a_9][int(2)] = _S1216;
            j_9[a_9][int(3)] = c_23.x;
            j_9[a_9][int(4)] = c_23.y;
            j_9[a_9][int(5)] = c_23.z;
            j_9[3U + a_9][int(0)] = 0.0f;
            j_9[3U + a_9][int(1)] = 0.0f;
            j_9[3U + a_9][int(2)] = 0.0f;
            j_9[3U + a_9][int(3)] = _S1214;
            j_9[3U + a_9][int(4)] = _S1215;
            j_9[3U + a_9][int(5)] = _S1216;
            a_9 = a_9 + 1U;
        }
        p2_0 = 0U;
        for(;;)
        {
            if(p2_0 < 6U)
            {
            }
            else
            {
                break;
            }
            q2_0 = 0U;
            for(;;)
            {
                if(q2_0 < 6U)
                {
                }
                else
                {
                    break;
                }
                a2_0 = 0U;
                s_14 = 0.0f;
                for(;;)
                {
                    if(a2_0 < 6U)
                    {
                    }
                    else
                    {
                        break;
                    }
                    float s_15 = s_14 + j_9[a2_0][p2_0] * _S1212[a2_0] * j_9[a2_0][q2_0];
                    a2_0 = a2_0 + 1U;
                    s_14 = s_15;
                }
                d_25[p2_0][q2_0] = d_25[p2_0][q2_0] + s_14;
                q2_0 = q2_0 + 1U;
            }
            p2_0 = p2_0 + 1U;
        }
        q_31 = q_31 + 1U;
    }
    thread array<float, int(21)> l_1;
    a_9 = 0U;
    for(;;)
    {
        if(a_9 < 21U)
        {
        }
        else
        {
            break;
        }
        l_1[a_9] = 0.0f;
        a_9 = a_9 + 1U;
    }
    bool ok_2 = true;
    p2_0 = 0U;
    for(;;)
    {
        if(p2_0 < 6U)
        {
        }
        else
        {
            break;
        }
        bool ok_3 = ok_2;
        q2_0 = 0U;
        for(;;)
        {
            if(q2_0 <= p2_0)
            {
            }
            else
            {
                break;
            }
            a2_0 = 0U;
            s_14 = d_25[p2_0][q2_0];
            for(;;)
            {
                if(a2_0 < q2_0)
                {
                }
                else
                {
                    break;
                }
                float s_16 = s_14 - l_1[tri_0(p2_0, a2_0)] * l_1[tri_0(q2_0, a2_0)];
                a2_0 = a2_0 + 1U;
                s_14 = s_16;
            }
            if(p2_0 == q2_0)
            {
                bool _S1217;
                if(ok_3)
                {
                    _S1217 = s_14 > 0.0f;
                }
                else
                {
                    _S1217 = false;
                }
                l_1[tri_0(p2_0, p2_0)] = sqrt(max(s_14, 1.00000000317107685e-30f));
                ok_3 = _S1217;
            }
            else
            {
                l_1[tri_0(p2_0, q2_0)] = s_14 / l_1[tri_0(q2_0, q2_0)];
            }
            q2_0 = q2_0 + 1U;
        }
        uint _S1218 = p2_0 + 1U;
        ok_2 = ok_3;
        p2_0 = _S1218;
    }
    if(!ok_2)
    {
        thread array<array<float, int(6)>, int(6)> _S1219 = d_25;
        bool _S1220 = lp_factor_shifted_0(k_42, &_S1219, _S1200, kernelContext_162);
        return _S1220;
    }
    q2_0 = 0U;
    for(;;)
    {
        if(q2_0 < 6U)
        {
        }
        else
        {
            break;
        }
        packed_float4 device* _S1221 = kernelContext_162->lp_0+(_S1201 + q2_0);
        uint _S1222 = 4U * q2_0;
        float _S1223 = l_1[_S1222];
        uint _S1224 = _S1222 + 1U;
        if(_S1224 < 21U)
        {
            s_14 = l_1[_S1224];
        }
        else
        {
            s_14 = 0.0f;
        }
        uint _S1225 = _S1222 + 2U;
        float _S1226;
        if(_S1225 < 21U)
        {
            _S1226 = l_1[_S1225];
        }
        else
        {
            _S1226 = 0.0f;
        }
        float _S1227;
        if(q2_0 == 5U)
        {
            _S1227 = (as_type<float>((_S1202)));
        }
        else
        {
            _S1227 = l_1[_S1222 + 3U];
        }
        *_S1221 = packed_float4(float4(_S1223, s_14, _S1226, _S1227)) ;
        q2_0 = q2_0 + 1U;
    }
    return true;
}

[[kernel]] void fr_lp_block(uint3 id_38 [[thread_position_in_grid]], FractureParams_0 constant* params_41 [[buffer(0)]], atomic<uint> device* atom_41 [[buffer(5)]], uint device* work_41 [[buffer(4)]], uint device* sort_41 [[buffer(11)]], packed_float4 device* loads_41 [[buffer(12)]], packed_float4 device* frames_41 [[buffer(6)]], packed_float4 device* bodies_41 [[buffer(7)]], packed_float4 device* chunks_41 [[buffer(1)]], Record_natural_0 device* manifolds_41 [[buffer(10)]], packed_uint4 device* bonds_41 [[buffer(2)]], uint device* args_41 [[buffer(13)]], uint device* info_41 [[buffer(15)]], ScanParams_0 constant* scan_41 [[buffer(14)]], packed_float4 device* parts_41 [[buffer(3)]], packed_float4 device* colliders_41 [[buffer(8)]], packed_uint4 device* collider_info_41 [[buffer(9)]], packed_float4 device* view_chunks_41 [[buffer(17)]], ViewParams_0 constant* view_41 [[buffer(16)]], packed_float4 device* objects_41 [[buffer(18)]], uint device* shot_bodies_41 [[buffer(20)]], float device* lines_41 [[buffer(19)]], packed_float4 device* geometry_41 [[buffer(21)]], packed_float4 device* shots_41 [[buffer(22)]], packed_float4 device* lp_41 [[buffer(24)]], packed_float4 device* ext_44 [[buffer(23)]], packed_float4 device* engine_contacts_41 [[buffer(25)]], CrushParams_0 constant* crush_41 [[buffer(28)]], packed_float4 device* crush_rw_41 [[buffer(27)]], packed_float4 device* crush_tab_41 [[buffer(26)]], packed_float4 device* sw_41 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_163;
    (&kernelContext_163)->params_0 = params_41;
    (&kernelContext_163)->atom_0 = atom_41;
    (&kernelContext_163)->work_0 = work_41;
    (&kernelContext_163)->sort_0 = sort_41;
    (&kernelContext_163)->loads_0 = loads_41;
    (&kernelContext_163)->frames_0 = frames_41;
    (&kernelContext_163)->bodies_0 = bodies_41;
    (&kernelContext_163)->chunks_0 = chunks_41;
    (&kernelContext_163)->manifolds_0 = manifolds_41;
    (&kernelContext_163)->bonds_0 = bonds_41;
    (&kernelContext_163)->args_0 = args_41;
    (&kernelContext_163)->info_0 = info_41;
    (&kernelContext_163)->scan_0 = scan_41;
    (&kernelContext_163)->parts_0 = parts_41;
    (&kernelContext_163)->colliders_0 = colliders_41;
    (&kernelContext_163)->collider_info_0 = collider_info_41;
    (&kernelContext_163)->view_chunks_0 = view_chunks_41;
    (&kernelContext_163)->view_0 = view_41;
    (&kernelContext_163)->objects_0 = objects_41;
    (&kernelContext_163)->shot_bodies_0 = shot_bodies_41;
    (&kernelContext_163)->lines_0 = lines_41;
    (&kernelContext_163)->geometry_0 = geometry_41;
    (&kernelContext_163)->shots_0 = shots_41;
    (&kernelContext_163)->lp_0 = lp_41;
    (&kernelContext_163)->ext_0 = ext_44;
    (&kernelContext_163)->engine_contacts_0 = engine_contacts_41;
    (&kernelContext_163)->crush_0 = crush_41;
    (&kernelContext_163)->crush_rw_0 = crush_rw_41;
    (&kernelContext_163)->crush_tab_0 = crush_tab_41;
    (&kernelContext_163)->sw_0 = sw_41;
    threadgroup array<uint, int(1024)> g_scan_41;
    (&kernelContext_163)->g_scan_0 = &g_scan_41;
    threadgroup array<float, int(64)> g_il_best_41;
    (&kernelContext_163)->g_il_best_0 = &g_il_best_41;
    threadgroup array<float, int(256)> g_gi_x_41;
    (&kernelContext_163)->g_gi_x_0 = &g_gi_x_41;
    threadgroup array<float, int(256)> g_gi_m_41;
    (&kernelContext_163)->g_gi_m_0 = &g_gi_m_41;
    threadgroup array<uint, int(1280)> g_gi_lo_41;
    (&kernelContext_163)->g_gi_lo_0 = &g_gi_lo_41;
    threadgroup array<uint, int(1280)> g_gi_hi_41;
    (&kernelContext_163)->g_gi_hi_0 = &g_gi_hi_41;
    uint k_43 = id_38.x;
    bool _S1228;
    if(k_43 >= (params_41->chunk_count_0))
    {
        _S1228 = true;
    }
    else
    {
        _S1228 = ((float4(*((&kernelContext_163)->lp_0+lp_f_0(k_43))) ).w) != 0.0f;
    }
    if(_S1228)
    {
        return;
    }
    bool _S1229 = lp_factor_0(k_43, &kernelContext_163);
    if(!_S1229)
    {
        (*((&kernelContext_163)->lp_0+lp_f_0(k_43)))[int(3)] = 1.0f;
        uint _S1230 = a_counters_1(&kernelContext_163);
        uint _S1231 = atomic_fetch_or_explicit((&kernelContext_163)->atom_0+(_S1230 + 3U), 64U, memory_order_relaxed);
    }
    return;
}

uint st_x_0(uint k_44, uint state_1, uint copy_0)
{
    return 22U * k_44 + state_1 + 2U * copy_0;
}

uint st_d_0(uint k_45, uint state_2)
{
    return 22U * k_45 + state_2 + 4U;
}

float4 lp_side_0(uint i_21, KernelContext_0 thread* kernelContext_164)
{
    return float4(*(kernelContext_164->ext_0+(kernelContext_164->params_0->ext_sides_0 + i_21))) ;
}

void st_sweep_0(uint k_46, uint state_3, uint from_1, float c1_1, float c2_1, KernelContext_0 thread* kernelContext_165)
{
    uint ka_0;
    uint kb_0;
    float s_17;
    uint to_1 = 1U - from_1;
    uint _S1232 = st_x_0(k_46, state_3, from_1);
    float4 _S1233 = float4(*(kernelContext_165->lp_0+_S1232)) ;
    float4 _S1234 = float4(*(kernelContext_165->lp_0+(_S1232 + 1U))) ;
    uint _S1235 = st_f_0(k_46, state_3);
    float4 _S1236 = float4(*(kernelContext_165->lp_0+_S1235)) ;
    if((_S1236.w) != 0.0f)
    {
        uint _S1237 = st_x_0(k_46, state_3, to_1);
        *(kernelContext_165->lp_0+_S1237) = packed_float4(_S1233) ;
        *(kernelContext_165->lp_0+(_S1237 + 1U)) = packed_float4(_S1234) ;
        uint _S1238 = st_d_0(k_46, state_3);
        packed_float4 _S1239 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_165->lp_0+_S1238) = _S1239;
        *(kernelContext_165->lp_0+(_S1238 + 1U)) = _S1239;
        return;
    }
    float _S1240 = _S1236.y;
    float _S1241 = _S1236.z;
    thread array<float, int(6)> r_26;
    r_26[int(0)] = _S1236.x;
    r_26[int(1)] = _S1240;
    r_26[int(2)] = _S1241;
    r_26[int(3)] = 0.0f;
    r_26[int(4)] = 0.0f;
    r_26[int(5)] = 0.0f;
    float3 t_13 = (float4(*(kernelContext_165->lp_0+(_S1235 + 1U))) ).xyz;
    r_26[int(3)] = t_13.x;
    r_26[int(4)] = t_13.y;
    r_26[int(5)] = t_13.z;
    float4 _S1242 = float4(*(kernelContext_165->ext_0+(kernelContext_165->params_0->ext_chunks_0 + 4U * k_46))) ;
    uint _S1243 = (as_type<uint>((_S1242.x)));
    uint _S1244 = (as_type<uint>((_S1242.y)));
    uint e_6 = 0U;
    for(;;)
    {
        if(e_6 < _S1244)
        {
        }
        else
        {
            break;
        }
        uint _S1245 = 5U * (_S1243 + e_6);
        float4 _S1246 = lp_side_0(_S1245, kernelContext_165);
        uint _S1247 = w_alive_0(kernelContext_165);
        if((*(kernelContext_165->work_0+(_S1247 + (as_type<uint>((_S1246.w)))))) == 0U)
        {
            e_6 = e_6 + 1U;
            continue;
        }
        float4 _S1248 = lp_side_0(_S1245 + 1U, kernelContext_165);
        float4 _S1249 = lp_side_0(_S1245 + 2U, kernelContext_165);
        float4 _S1250 = lp_side_0(_S1245 + 3U, kernelContext_165);
        float4 _S1251 = lp_side_0(_S1245 + 4U, kernelContext_165);
        bool first_side_0 = (_S1251.w) != 0.0f;
        if(first_side_0)
        {
            ka_0 = k_46;
        }
        else
        {
            ka_0 = (as_type<uint>((_S1248.w)));
        }
        if(first_side_0)
        {
            kb_0 = (as_type<uint>((_S1248.w)));
        }
        else
        {
            kb_0 = k_46;
        }
        float3 ra_0 = _S1246.xyz;
        float3 rb_0 = _S1248.xyz;
        float3 t1_3 = _S1249.xyz;
        float3 n_8 = _S1250.xyz;
        float3 t2_1 = cross(n_8, t1_3);
        uint _S1252 = st_x_0(ka_0, state_3, from_1);
        uint _S1253 = st_x_0(kb_0, state_3, from_1);
        float3 _S1254 = (float4(*(kernelContext_165->lp_0+(_S1253 + 1U))) ).xyz;
        float3 _S1255 = (float4(*(kernelContext_165->lp_0+(_S1252 + 1U))) ).xyz;
        float3 delta_0 = (float4(*(kernelContext_165->lp_0+_S1253)) ).xyz + cross(_S1254, rb_0) - ((float4(*(kernelContext_165->lp_0+_S1252)) ).xyz + cross(_S1255, ra_0));
        float3 phi_0 = _S1254 - _S1255;
        float _S1256 = _S1249.w;
        float3 fb_0 = t1_3 * float3((_S1256 * dot(delta_0, t1_3)))  + t2_1 * float3((_S1256 * dot(delta_0, t2_1)))  + n_8 * float3((_S1250.w * dot(delta_0, n_8))) ;
        float3 mb_0 = t1_3 * float3((_S1251.x * dot(phi_0, t1_3)))  + t2_1 * float3((_S1251.y * dot(phi_0, t2_1)))  + n_8 * float3((_S1251.z * dot(phi_0, n_8))) ;
        float3 arm_0;
        if(first_side_0)
        {
            arm_0 = ra_0;
        }
        else
        {
            arm_0 = rb_0;
        }
        float3 lf_0;
        if(first_side_0)
        {
            lf_0 = fb_0;
        }
        else
        {
            lf_0 = - fb_0;
        }
        float3 _S1257;
        if(first_side_0)
        {
            _S1257 = mb_0;
        }
        else
        {
            _S1257 = - mb_0;
        }
        float3 lm_0 = _S1257 + cross(arm_0, lf_0);
        r_26[int(0)] = r_26[int(0)] + lf_0.x;
        r_26[int(1)] = r_26[int(1)] + lf_0.y;
        r_26[int(2)] = r_26[int(2)] + lf_0.z;
        r_26[int(3)] = r_26[int(3)] + lm_0.x;
        r_26[int(4)] = r_26[int(4)] + lm_0.y;
        r_26[int(5)] = r_26[int(5)] + lm_0.z;
        e_6 = e_6 + 1U;
    }
    thread array<float, int(21)> l_2;
    ka_0 = 0U;
    for(;;)
    {
        if(ka_0 < 21U)
        {
        }
        else
        {
            break;
        }
        l_2[ka_0] = 0.0f;
        ka_0 = ka_0 + 1U;
    }
    kb_0 = 0U;
    for(;;)
    {
        if(kb_0 < 6U)
        {
        }
        else
        {
            break;
        }
        float4 _S1258 = float4(*(kernelContext_165->lp_0+(lp_l_0(k_46) + kb_0))) ;
        uint _S1259 = 4U * kb_0;
        l_2[_S1259] = _S1258.x;
        uint _S1260 = _S1259 + 1U;
        if(_S1260 < 21U)
        {
            l_2[_S1260] = _S1258.y;
        }
        uint _S1261 = _S1259 + 2U;
        if(_S1261 < 21U)
        {
            l_2[_S1261] = _S1258.z;
        }
        uint _S1262 = _S1259 + 3U;
        if(_S1262 < 21U)
        {
            l_2[_S1262] = _S1258.w;
        }
        kb_0 = kb_0 + 1U;
    }
    thread array<float, int(6)> y_2;
    y_2[int(0)] = 0.0f;
    y_2[int(1)] = 0.0f;
    y_2[int(2)] = 0.0f;
    y_2[int(3)] = 0.0f;
    y_2[int(4)] = 0.0f;
    y_2[int(5)] = 0.0f;
    uint i2_1 = 0U;
    for(;;)
    {
        if(i2_1 < 6U)
        {
        }
        else
        {
            break;
        }
        uint p_19 = 0U;
        s_17 = r_26[i2_1];
        for(;;)
        {
            if(p_19 < i2_1)
            {
            }
            else
            {
                break;
            }
            float s_18 = s_17 - l_2[tri_0(i2_1, p_19)] * y_2[p_19];
            p_19 = p_19 + 1U;
            s_17 = s_18;
        }
        y_2[i2_1] = s_17 / l_2[tri_0(i2_1, i2_1)];
        i2_1 = i2_1 + 1U;
    }
    thread array<float, int(6)> z_3;
    z_3[int(0)] = 0.0f;
    z_3[int(1)] = 0.0f;
    z_3[int(2)] = 0.0f;
    z_3[int(3)] = 0.0f;
    z_3[int(4)] = 0.0f;
    z_3[int(5)] = 0.0f;
    int i3_0 = int(5);
    for(;;)
    {
        if(i3_0 >= int(0))
        {
        }
        else
        {
            break;
        }
        int p2_1 = i3_0 + int(1);
        s_17 = y_2[i3_0];
        for(;;)
        {
            if(p2_1 < int(6))
            {
            }
            else
            {
                break;
            }
            float s_19 = s_17 - l_2[tri_0(uint(p2_1), uint(i3_0))] * z_3[p2_1];
            p2_1 = p2_1 + int(1);
            s_17 = s_19;
        }
        uint _S1263 = uint(i3_0);
        z_3[i3_0] = s_17 / l_2[tri_0(_S1263, _S1263)];
        i3_0 = i3_0 - int(1);
    }
    uint _S1264 = st_d_0(k_46, state_3);
    float4 _S1265 = float4(*(kernelContext_165->lp_0+_S1264)) ;
    thread float4 d0_0 = _S1265;
    uint _S1266 = _S1264 + 1U;
    float4 _S1267 = float4(*(kernelContext_165->lp_0+_S1266)) ;
    thread float4 d1_0 = _S1267;
    float3 _S1268 = float3(c1_1) ;
    float3 _S1269 = float3(c2_1) ;
    d0_0.xyz = _S1268 * _S1265.xyz + _S1269 * float3(z_3[int(0)], z_3[int(1)], z_3[int(2)]);
    d1_0.xyz = _S1268 * _S1267.xyz + _S1269 * float3(z_3[int(3)], z_3[int(4)], z_3[int(5)]);
    *(kernelContext_165->lp_0+_S1264) = packed_float4(d0_0) ;
    *(kernelContext_165->lp_0+_S1266) = packed_float4(d1_0) ;
    uint _S1270 = st_x_0(k_46, state_3, to_1);
    *(kernelContext_165->lp_0+_S1270) = packed_float4(float4(_S1233.xyz + d0_0.xyz, 0.0f)) ;
    *(kernelContext_165->lp_0+(_S1270 + 1U)) = packed_float4(float4(_S1234.xyz + d1_0.xyz, 0.0f)) ;
    return;
}

void lp_sweep_0(uint k_47, uint from_2, KernelContext_0 thread* kernelContext_166)
{
    st_sweep_0(k_47, 0U, from_2, kernelContext_166->params_0->lp_c1_0, kernelContext_166->params_0->lp_c2_0, kernelContext_166);
    return;
}

[[kernel]] void fr_lp_sweep_even(uint3 id_39 [[thread_position_in_grid]], FractureParams_0 constant* params_42 [[buffer(0)]], atomic<uint> device* atom_42 [[buffer(5)]], uint device* work_42 [[buffer(4)]], uint device* sort_42 [[buffer(11)]], packed_float4 device* loads_42 [[buffer(12)]], packed_float4 device* frames_42 [[buffer(6)]], packed_float4 device* bodies_42 [[buffer(7)]], packed_float4 device* chunks_42 [[buffer(1)]], Record_natural_0 device* manifolds_42 [[buffer(10)]], packed_uint4 device* bonds_42 [[buffer(2)]], uint device* args_42 [[buffer(13)]], uint device* info_42 [[buffer(15)]], ScanParams_0 constant* scan_42 [[buffer(14)]], packed_float4 device* parts_42 [[buffer(3)]], packed_float4 device* colliders_42 [[buffer(8)]], packed_uint4 device* collider_info_42 [[buffer(9)]], packed_float4 device* view_chunks_42 [[buffer(17)]], ViewParams_0 constant* view_42 [[buffer(16)]], packed_float4 device* objects_42 [[buffer(18)]], uint device* shot_bodies_42 [[buffer(20)]], float device* lines_42 [[buffer(19)]], packed_float4 device* geometry_42 [[buffer(21)]], packed_float4 device* shots_42 [[buffer(22)]], packed_float4 device* lp_42 [[buffer(24)]], packed_float4 device* ext_45 [[buffer(23)]], packed_float4 device* engine_contacts_42 [[buffer(25)]], CrushParams_0 constant* crush_42 [[buffer(28)]], packed_float4 device* crush_rw_42 [[buffer(27)]], packed_float4 device* crush_tab_42 [[buffer(26)]], packed_float4 device* sw_42 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_167;
    (&kernelContext_167)->params_0 = params_42;
    (&kernelContext_167)->atom_0 = atom_42;
    (&kernelContext_167)->work_0 = work_42;
    (&kernelContext_167)->sort_0 = sort_42;
    (&kernelContext_167)->loads_0 = loads_42;
    (&kernelContext_167)->frames_0 = frames_42;
    (&kernelContext_167)->bodies_0 = bodies_42;
    (&kernelContext_167)->chunks_0 = chunks_42;
    (&kernelContext_167)->manifolds_0 = manifolds_42;
    (&kernelContext_167)->bonds_0 = bonds_42;
    (&kernelContext_167)->args_0 = args_42;
    (&kernelContext_167)->info_0 = info_42;
    (&kernelContext_167)->scan_0 = scan_42;
    (&kernelContext_167)->parts_0 = parts_42;
    (&kernelContext_167)->colliders_0 = colliders_42;
    (&kernelContext_167)->collider_info_0 = collider_info_42;
    (&kernelContext_167)->view_chunks_0 = view_chunks_42;
    (&kernelContext_167)->view_0 = view_42;
    (&kernelContext_167)->objects_0 = objects_42;
    (&kernelContext_167)->shot_bodies_0 = shot_bodies_42;
    (&kernelContext_167)->lines_0 = lines_42;
    (&kernelContext_167)->geometry_0 = geometry_42;
    (&kernelContext_167)->shots_0 = shots_42;
    (&kernelContext_167)->lp_0 = lp_42;
    (&kernelContext_167)->ext_0 = ext_45;
    (&kernelContext_167)->engine_contacts_0 = engine_contacts_42;
    (&kernelContext_167)->crush_0 = crush_42;
    (&kernelContext_167)->crush_rw_0 = crush_rw_42;
    (&kernelContext_167)->crush_tab_0 = crush_tab_42;
    (&kernelContext_167)->sw_0 = sw_42;
    threadgroup array<uint, int(1024)> g_scan_42;
    (&kernelContext_167)->g_scan_0 = &g_scan_42;
    threadgroup array<float, int(64)> g_il_best_42;
    (&kernelContext_167)->g_il_best_0 = &g_il_best_42;
    threadgroup array<float, int(256)> g_gi_x_42;
    (&kernelContext_167)->g_gi_x_0 = &g_gi_x_42;
    threadgroup array<float, int(256)> g_gi_m_42;
    (&kernelContext_167)->g_gi_m_0 = &g_gi_m_42;
    threadgroup array<uint, int(1280)> g_gi_lo_42;
    (&kernelContext_167)->g_gi_lo_0 = &g_gi_lo_42;
    threadgroup array<uint, int(1280)> g_gi_hi_42;
    (&kernelContext_167)->g_gi_hi_0 = &g_gi_hi_42;
    uint _S1271 = id_39.x;
    if(_S1271 < (params_42->chunk_count_0))
    {
        lp_sweep_0(_S1271, 0U, &kernelContext_167);
    }
    return;
}

[[kernel]] void fr_lp_sweep_odd(uint3 id_40 [[thread_position_in_grid]], FractureParams_0 constant* params_43 [[buffer(0)]], atomic<uint> device* atom_43 [[buffer(5)]], uint device* work_43 [[buffer(4)]], uint device* sort_43 [[buffer(11)]], packed_float4 device* loads_43 [[buffer(12)]], packed_float4 device* frames_43 [[buffer(6)]], packed_float4 device* bodies_43 [[buffer(7)]], packed_float4 device* chunks_43 [[buffer(1)]], Record_natural_0 device* manifolds_43 [[buffer(10)]], packed_uint4 device* bonds_43 [[buffer(2)]], uint device* args_43 [[buffer(13)]], uint device* info_43 [[buffer(15)]], ScanParams_0 constant* scan_43 [[buffer(14)]], packed_float4 device* parts_43 [[buffer(3)]], packed_float4 device* colliders_43 [[buffer(8)]], packed_uint4 device* collider_info_43 [[buffer(9)]], packed_float4 device* view_chunks_43 [[buffer(17)]], ViewParams_0 constant* view_43 [[buffer(16)]], packed_float4 device* objects_43 [[buffer(18)]], uint device* shot_bodies_43 [[buffer(20)]], float device* lines_43 [[buffer(19)]], packed_float4 device* geometry_43 [[buffer(21)]], packed_float4 device* shots_43 [[buffer(22)]], packed_float4 device* lp_43 [[buffer(24)]], packed_float4 device* ext_46 [[buffer(23)]], packed_float4 device* engine_contacts_43 [[buffer(25)]], CrushParams_0 constant* crush_43 [[buffer(28)]], packed_float4 device* crush_rw_43 [[buffer(27)]], packed_float4 device* crush_tab_43 [[buffer(26)]], packed_float4 device* sw_43 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_168;
    (&kernelContext_168)->params_0 = params_43;
    (&kernelContext_168)->atom_0 = atom_43;
    (&kernelContext_168)->work_0 = work_43;
    (&kernelContext_168)->sort_0 = sort_43;
    (&kernelContext_168)->loads_0 = loads_43;
    (&kernelContext_168)->frames_0 = frames_43;
    (&kernelContext_168)->bodies_0 = bodies_43;
    (&kernelContext_168)->chunks_0 = chunks_43;
    (&kernelContext_168)->manifolds_0 = manifolds_43;
    (&kernelContext_168)->bonds_0 = bonds_43;
    (&kernelContext_168)->args_0 = args_43;
    (&kernelContext_168)->info_0 = info_43;
    (&kernelContext_168)->scan_0 = scan_43;
    (&kernelContext_168)->parts_0 = parts_43;
    (&kernelContext_168)->colliders_0 = colliders_43;
    (&kernelContext_168)->collider_info_0 = collider_info_43;
    (&kernelContext_168)->view_chunks_0 = view_chunks_43;
    (&kernelContext_168)->view_0 = view_43;
    (&kernelContext_168)->objects_0 = objects_43;
    (&kernelContext_168)->shot_bodies_0 = shot_bodies_43;
    (&kernelContext_168)->lines_0 = lines_43;
    (&kernelContext_168)->geometry_0 = geometry_43;
    (&kernelContext_168)->shots_0 = shots_43;
    (&kernelContext_168)->lp_0 = lp_43;
    (&kernelContext_168)->ext_0 = ext_46;
    (&kernelContext_168)->engine_contacts_0 = engine_contacts_43;
    (&kernelContext_168)->crush_0 = crush_43;
    (&kernelContext_168)->crush_rw_0 = crush_rw_43;
    (&kernelContext_168)->crush_tab_0 = crush_tab_43;
    (&kernelContext_168)->sw_0 = sw_43;
    threadgroup array<uint, int(1024)> g_scan_43;
    (&kernelContext_168)->g_scan_0 = &g_scan_43;
    threadgroup array<float, int(64)> g_il_best_43;
    (&kernelContext_168)->g_il_best_0 = &g_il_best_43;
    threadgroup array<float, int(256)> g_gi_x_43;
    (&kernelContext_168)->g_gi_x_0 = &g_gi_x_43;
    threadgroup array<float, int(256)> g_gi_m_43;
    (&kernelContext_168)->g_gi_m_0 = &g_gi_m_43;
    threadgroup array<uint, int(1280)> g_gi_lo_43;
    (&kernelContext_168)->g_gi_lo_0 = &g_gi_lo_43;
    threadgroup array<uint, int(1280)> g_gi_hi_43;
    (&kernelContext_168)->g_gi_hi_0 = &g_gi_hi_43;
    uint _S1272 = id_40.x;
    if(_S1272 < (params_43->chunk_count_0))
    {
        lp_sweep_0(_S1272, 1U, &kernelContext_168);
    }
    return;
}

void st_force_0(const LpBond_0 thread* b_48, uint ka_1, uint kb_1, uint state_4, uint c_24, float3 thread* q_lin_0, float3 thread* q_ang_0, KernelContext_0 thread* kernelContext_169)
{
    uint _S1273 = st_x_0(ka_1, state_4, c_24);
    uint _S1274 = st_x_0(kb_1, state_4, c_24);
    float3 _S1275 = (float4(*(kernelContext_169->lp_0+(_S1274 + 1U))) ).xyz;
    float3 _S1276 = (float4(*(kernelContext_169->lp_0+(_S1273 + 1U))) ).xyz;
    float3 delta_1 = (float4(*(kernelContext_169->lp_0+_S1274)) ).xyz + cross(_S1275, b_48->centroid_0 - (float4(*(kernelContext_169->chunks_0+4U * kb_1)) ).xyz) - ((float4(*(kernelContext_169->lp_0+_S1273)) ).xyz + cross(_S1276, b_48->centroid_0 - (float4(*(kernelContext_169->chunks_0+4U * ka_1)) ).xyz));
    float3 phi_1 = _S1275 - _S1276;
    float4 _S1277 = (&b_48->law_0)->stiff0_0;
    float kt_0 = (&b_48->law_0)->stiff1_0.x;
    float _S1278 = (&b_48->law_0)->stiff0_0.y;
    float3 _S1279 = b_48->t1_2;
    float3 _S1280 = b_48->t2_0;
    float3 _S1281 = b_48->n_7;
    *q_lin_0 = float3(_S1278 * dot(delta_1, b_48->t1_2), _S1278 * dot(delta_1, b_48->t2_0), (&b_48->law_0)->stiff0_0.x * dot(delta_1, b_48->n_7));
    *q_ang_0 = float3(_S1277.z * dot(phi_1, _S1279), _S1277.w * dot(phi_1, _S1280), kt_0 * dot(phi_1, _S1281));
    return;
}

void st_force_1(const LpBond_0 thread* b_49, uint ka_2, uint kb_2, uint state_5, uint c_25, float3 thread* q_lin_1, float3 thread* q_ang_1, KernelContext_0 thread* kernelContext_170)
{
    uint _S1282 = st_x_0(ka_2, state_5, c_25);
    uint _S1283 = st_x_0(kb_2, state_5, c_25);
    float3 _S1284 = (float4(*(kernelContext_170->lp_0+(_S1283 + 1U))) ).xyz;
    float3 _S1285 = (float4(*(kernelContext_170->lp_0+(_S1282 + 1U))) ).xyz;
    float3 delta_2 = (float4(*(kernelContext_170->lp_0+_S1283)) ).xyz + cross(_S1284, b_49->centroid_0 - (float4(*(kernelContext_170->chunks_0+4U * kb_2)) ).xyz) - ((float4(*(kernelContext_170->lp_0+_S1282)) ).xyz + cross(_S1285, b_49->centroid_0 - (float4(*(kernelContext_170->chunks_0+4U * ka_2)) ).xyz));
    float3 phi_2 = _S1284 - _S1285;
    float4 _S1286 = (&b_49->law_0)->stiff0_0;
    float kt_1 = (&b_49->law_0)->stiff1_0.x;
    float _S1287 = (&b_49->law_0)->stiff0_0.y;
    float3 _S1288 = b_49->t1_2;
    float3 _S1289 = b_49->t2_0;
    float3 _S1290 = b_49->n_7;
    *q_lin_1 = float3(_S1287 * dot(delta_2, b_49->t1_2), _S1287 * dot(delta_2, b_49->t2_0), (&b_49->law_0)->stiff0_0.x * dot(delta_2, b_49->n_7));
    *q_ang_1 = float3(_S1286.z * dot(phi_2, _S1288), _S1286.w * dot(phi_2, _S1289), kt_1 * dot(phi_2, _S1290));
    return;
}

void lp_force_0(const LpBond_0 thread* b_50, uint ka_3, uint kb_3, uint c_26, float3 thread* q_lin_2, float3 thread* q_ang_2, KernelContext_0 thread* kernelContext_171)
{
    st_force_1(b_50, ka_3, kb_3, 0U, c_26, q_lin_2, q_ang_2, kernelContext_171);
    return;
}

struct Measures_0
{
    float tension_0;
    float shear_0;
    float normal_compression_0;
    float compression_0;
    float compressive_force_0;
};

Measures_0 stress_measures_0(const JointBond_0 thread* b_51, float3 q_lin_3, float3 q_ang_3)
{
    float area_0 = b_51->geom0_0.x;
    float _S1291 = q_lin_3.z;
    float axial_0 = (metal::fast::divide((_S1291), (area_0)));
    float _S1292 = (metal::fast::divide((abs(q_ang_3.x)), (b_51->geom1_0.x)));
    float _S1293 = (metal::fast::divide((abs(q_ang_3.y)), (b_51->geom1_0.y)));
    float bending_0 = _S1292 + _S1293;
    float _S1294 = q_lin_3.x;
    float _S1295 = q_lin_3.y;
    float _S1296 = (metal::fast::sqrt((_S1294 * _S1294 + _S1295 * _S1295)));
    float _S1297 = (metal::fast::divide((_S1296), (area_0)));
    float _S1298 = (metal::fast::divide((abs(q_ang_3.z)), (b_51->geom0_0.w)));
    float shear_1 = _S1297 + _S1298;
    thread Measures_0 m_3;
    (&m_3)->tension_0 = axial_0 + bending_0;
    (&m_3)->shear_0 = shear_1;
    float _S1299 = - axial_0;
    (&m_3)->normal_compression_0 = max(_S1299, 0.0f);
    (&m_3)->compression_0 = _S1299 + bending_0;
    (&m_3)->compressive_force_0 = max(- _S1291, 0.0f);
    return m_3;
}

JointMaterial_0 lp_material_0(uint m_4, KernelContext_0 thread* kernelContext_172)
{
    uint o_9 = kernelContext_172->params_0->ext_mat_0 + 5U * m_4;
    thread JointMaterial_0 j_10;
    (&j_10)->strength_0 = float4(*(kernelContext_172->ext_0+o_9)) ;
    (&j_10)->energy_0 = float4(*(kernelContext_172->ext_0+(o_9 + 1U))) ;
    (&j_10)->dif_0 = float4(*(kernelContext_172->ext_0+(o_9 + 2U))) ;
    (&j_10)->misc_0 = float4(*(kernelContext_172->ext_0+(o_9 + 3U))) ;
    (&j_10)->kind_flags_0 = (as_type<uint4>((float4(*(kernelContext_172->ext_0+(o_9 + 4U))) )));
    return j_10;
}

float infinity_0()
{
    return float_bits_0(2139095040U);
}

float4 failure_indices_0(const JointMaterial_0 thread* mat_1, const JointBond_0 thread* b_52, const Measures_0 thread* m_5, float multiplier_0)
{
    float fc_2 = mat_1->strength_0.y * multiplier_0;
    float _S1300 = min(mat_1->strength_0.z * multiplier_0 + mat_1->strength_0.w * m_5->normal_compression_0, mat_1->energy_0.x * multiplier_0);
    thread float4 idx_0;
    float _S1301 = (metal::fast::divide((m_5->tension_0), (mat_1->strength_0.x * multiplier_0)));
    idx_0.x = max(_S1301, 0.0f);
    float _S1302;
    if(_S1300 > 0.0f)
    {
        float _S1303 = (metal::fast::divide((m_5->shear_0), (_S1300)));
        _S1302 = _S1303;
    }
    else
    {
        _S1302 = infinity_0();
    }
    idx_0.y = _S1302;
    float _S1304 = (metal::fast::divide((m_5->compression_0), (fc_2)));
    idx_0.z = max(_S1304, 0.0f);
    float _S1305 = b_52->stiff1_0.y;
    if(_S1305 > 0.0f)
    {
        float _S1306 = (metal::fast::divide((m_5->compressive_force_0), (_S1305)));
        _S1302 = _S1306;
    }
    else
    {
        _S1302 = 0.0f;
    }
    idx_0.w = _S1302;
    return idx_0;
}

[[kernel]] void fr_lp_breaks(uint3 id_41 [[thread_position_in_grid]], FractureParams_0 constant* params_44 [[buffer(0)]], atomic<uint> device* atom_44 [[buffer(5)]], uint device* work_44 [[buffer(4)]], uint device* sort_44 [[buffer(11)]], packed_float4 device* loads_44 [[buffer(12)]], packed_float4 device* frames_44 [[buffer(6)]], packed_float4 device* bodies_44 [[buffer(7)]], packed_float4 device* chunks_44 [[buffer(1)]], Record_natural_0 device* manifolds_44 [[buffer(10)]], packed_uint4 device* bonds_44 [[buffer(2)]], uint device* args_44 [[buffer(13)]], uint device* info_44 [[buffer(15)]], ScanParams_0 constant* scan_44 [[buffer(14)]], packed_float4 device* parts_44 [[buffer(3)]], packed_float4 device* colliders_44 [[buffer(8)]], packed_uint4 device* collider_info_44 [[buffer(9)]], packed_float4 device* view_chunks_44 [[buffer(17)]], ViewParams_0 constant* view_44 [[buffer(16)]], packed_float4 device* objects_44 [[buffer(18)]], uint device* shot_bodies_44 [[buffer(20)]], float device* lines_44 [[buffer(19)]], packed_float4 device* geometry_44 [[buffer(21)]], packed_float4 device* shots_44 [[buffer(22)]], packed_float4 device* lp_44 [[buffer(24)]], packed_float4 device* ext_47 [[buffer(23)]], packed_float4 device* engine_contacts_44 [[buffer(25)]], CrushParams_0 constant* crush_44 [[buffer(28)]], packed_float4 device* crush_rw_44 [[buffer(27)]], packed_float4 device* crush_tab_44 [[buffer(26)]], packed_float4 device* sw_44 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_173;
    (&kernelContext_173)->params_0 = params_44;
    (&kernelContext_173)->atom_0 = atom_44;
    (&kernelContext_173)->work_0 = work_44;
    (&kernelContext_173)->sort_0 = sort_44;
    (&kernelContext_173)->loads_0 = loads_44;
    (&kernelContext_173)->frames_0 = frames_44;
    (&kernelContext_173)->bodies_0 = bodies_44;
    (&kernelContext_173)->chunks_0 = chunks_44;
    (&kernelContext_173)->manifolds_0 = manifolds_44;
    (&kernelContext_173)->bonds_0 = bonds_44;
    (&kernelContext_173)->args_0 = args_44;
    (&kernelContext_173)->info_0 = info_44;
    (&kernelContext_173)->scan_0 = scan_44;
    (&kernelContext_173)->parts_0 = parts_44;
    (&kernelContext_173)->colliders_0 = colliders_44;
    (&kernelContext_173)->collider_info_0 = collider_info_44;
    (&kernelContext_173)->view_chunks_0 = view_chunks_44;
    (&kernelContext_173)->view_0 = view_44;
    (&kernelContext_173)->objects_0 = objects_44;
    (&kernelContext_173)->shot_bodies_0 = shot_bodies_44;
    (&kernelContext_173)->lines_0 = lines_44;
    (&kernelContext_173)->geometry_0 = geometry_44;
    (&kernelContext_173)->shots_0 = shots_44;
    (&kernelContext_173)->lp_0 = lp_44;
    (&kernelContext_173)->ext_0 = ext_47;
    (&kernelContext_173)->engine_contacts_0 = engine_contacts_44;
    (&kernelContext_173)->crush_0 = crush_44;
    (&kernelContext_173)->crush_rw_0 = crush_rw_44;
    (&kernelContext_173)->crush_tab_0 = crush_tab_44;
    (&kernelContext_173)->sw_0 = sw_44;
    threadgroup array<uint, int(1024)> g_scan_44;
    (&kernelContext_173)->g_scan_0 = &g_scan_44;
    threadgroup array<float, int(64)> g_il_best_44;
    (&kernelContext_173)->g_il_best_0 = &g_il_best_44;
    threadgroup array<float, int(256)> g_gi_x_44;
    (&kernelContext_173)->g_gi_x_0 = &g_gi_x_44;
    threadgroup array<float, int(256)> g_gi_m_44;
    (&kernelContext_173)->g_gi_m_0 = &g_gi_m_44;
    threadgroup array<uint, int(1280)> g_gi_lo_44;
    (&kernelContext_173)->g_gi_lo_0 = &g_gi_lo_44;
    threadgroup array<uint, int(1280)> g_gi_hi_44;
    (&kernelContext_173)->g_gi_hi_0 = &g_gi_hi_44;
    uint i_22 = id_41.x;
    bool _S1307;
    if(i_22 >= (params_44->bond_count_0))
    {
        _S1307 = true;
    }
    else
    {
        uint _S1308 = w_alive_0(&kernelContext_173);
        _S1307 = (*((&kernelContext_173)->work_0+(_S1308 + i_22))) == 0U;
    }
    if(_S1307)
    {
        return;
    }
    uint4 _S1309 = uint4(*((&kernelContext_173)->bonds_0+i_22)) ;
    LpBond_0 _S1310 = lp_bond_0(i_22, &kernelContext_173);
    uint _S1311 = _S1309.x;
    uint _S1312 = _S1309.y;
    thread LpBond_0 _S1313 = _S1310;
    thread float3 q_lin_4;
    thread float3 q_ang_4;
    lp_force_0(&_S1313, _S1311, _S1312, 0U, &q_lin_4, &q_ang_4, &kernelContext_173);
    thread JointBond_0 _S1314 = _S1310.law_0;
    Measures_0 _S1315 = stress_measures_0(&_S1314, q_lin_4, q_ang_4);
    JointMaterial_0 _S1316 = lp_material_0(_S1310.law_0.ids_3.x, &kernelContext_173);
    float _S1317 = _S1310.law_0.geom1_0.w;
    thread JointMaterial_0 _S1318 = _S1316;
    thread JointBond_0 _S1319 = _S1310.law_0;
    thread Measures_0 _S1320 = _S1315;
    float4 _S1321 = failure_indices_0(&_S1318, &_S1319, &_S1320, _S1317);
    float _S1322 = max(max(_S1321.x, _S1321.y), max(_S1321.z, _S1321.w));
    uint _S1323 = a_counters_1(&kernelContext_173);
    uint _S1324 = atomic_fetch_max_explicit((&kernelContext_173)->atom_0+(_S1323 + 15U), (as_type<uint>((max(_S1322, 0.0f)))), memory_order_relaxed);
    if(_S1322 >= 1.0f)
    {
        uint _S1325 = w_alive_0(&kernelContext_173);
        *((&kernelContext_173)->work_0+(_S1325 + i_22)) = 0U;
        uint _S1326 = a_dirty_0(&kernelContext_173);
        uint _S1327 = body_of_0(_S1311, &kernelContext_173);
        uint _S1328 = atomic_fetch_or_explicit((&kernelContext_173)->atom_0+(_S1326 + _S1327), 1U, memory_order_relaxed);
        uint _S1329 = atomic_fetch_add_explicit((&kernelContext_173)->atom_0+_S1323, 1U, memory_order_relaxed);
        uint _S1330 = atomic_fetch_add_explicit((&kernelContext_173)->atom_0+(_S1323 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_22, &kernelContext_173);
    }
    return;
}

uint lp_view_0(uint k_48, KernelContext_0 thread* kernelContext_174)
{
    return 22U * kernelContext_174->params_0->chunk_count_0 + 7U * kernelContext_174->params_0->body_count_0 + k_48;
}

[[kernel]] void fr_lp_view(uint3 id_42 [[thread_position_in_grid]], FractureParams_0 constant* params_45 [[buffer(0)]], atomic<uint> device* atom_45 [[buffer(5)]], uint device* work_45 [[buffer(4)]], uint device* sort_45 [[buffer(11)]], packed_float4 device* loads_45 [[buffer(12)]], packed_float4 device* frames_45 [[buffer(6)]], packed_float4 device* bodies_45 [[buffer(7)]], packed_float4 device* chunks_45 [[buffer(1)]], Record_natural_0 device* manifolds_45 [[buffer(10)]], packed_uint4 device* bonds_45 [[buffer(2)]], uint device* args_45 [[buffer(13)]], uint device* info_45 [[buffer(15)]], ScanParams_0 constant* scan_45 [[buffer(14)]], packed_float4 device* parts_45 [[buffer(3)]], packed_float4 device* colliders_45 [[buffer(8)]], packed_uint4 device* collider_info_45 [[buffer(9)]], packed_float4 device* view_chunks_45 [[buffer(17)]], ViewParams_0 constant* view_45 [[buffer(16)]], packed_float4 device* objects_45 [[buffer(18)]], uint device* shot_bodies_45 [[buffer(20)]], float device* lines_45 [[buffer(19)]], packed_float4 device* geometry_45 [[buffer(21)]], packed_float4 device* shots_45 [[buffer(22)]], packed_float4 device* lp_45 [[buffer(24)]], packed_float4 device* ext_48 [[buffer(23)]], packed_float4 device* engine_contacts_45 [[buffer(25)]], CrushParams_0 constant* crush_45 [[buffer(28)]], packed_float4 device* crush_rw_45 [[buffer(27)]], packed_float4 device* crush_tab_45 [[buffer(26)]], packed_float4 device* sw_45 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_175;
    (&kernelContext_175)->params_0 = params_45;
    (&kernelContext_175)->atom_0 = atom_45;
    (&kernelContext_175)->work_0 = work_45;
    (&kernelContext_175)->sort_0 = sort_45;
    (&kernelContext_175)->loads_0 = loads_45;
    (&kernelContext_175)->frames_0 = frames_45;
    (&kernelContext_175)->bodies_0 = bodies_45;
    (&kernelContext_175)->chunks_0 = chunks_45;
    (&kernelContext_175)->manifolds_0 = manifolds_45;
    (&kernelContext_175)->bonds_0 = bonds_45;
    (&kernelContext_175)->args_0 = args_45;
    (&kernelContext_175)->info_0 = info_45;
    (&kernelContext_175)->scan_0 = scan_45;
    (&kernelContext_175)->parts_0 = parts_45;
    (&kernelContext_175)->colliders_0 = colliders_45;
    (&kernelContext_175)->collider_info_0 = collider_info_45;
    (&kernelContext_175)->view_chunks_0 = view_chunks_45;
    (&kernelContext_175)->view_0 = view_45;
    (&kernelContext_175)->objects_0 = objects_45;
    (&kernelContext_175)->shot_bodies_0 = shot_bodies_45;
    (&kernelContext_175)->lines_0 = lines_45;
    (&kernelContext_175)->geometry_0 = geometry_45;
    (&kernelContext_175)->shots_0 = shots_45;
    (&kernelContext_175)->lp_0 = lp_45;
    (&kernelContext_175)->ext_0 = ext_48;
    (&kernelContext_175)->engine_contacts_0 = engine_contacts_45;
    (&kernelContext_175)->crush_0 = crush_45;
    (&kernelContext_175)->crush_rw_0 = crush_rw_45;
    (&kernelContext_175)->crush_tab_0 = crush_tab_45;
    (&kernelContext_175)->sw_0 = sw_45;
    threadgroup array<uint, int(1024)> g_scan_45;
    (&kernelContext_175)->g_scan_0 = &g_scan_45;
    threadgroup array<float, int(64)> g_il_best_45;
    (&kernelContext_175)->g_il_best_0 = &g_il_best_45;
    threadgroup array<float, int(256)> g_gi_x_45;
    (&kernelContext_175)->g_gi_x_0 = &g_gi_x_45;
    threadgroup array<float, int(256)> g_gi_m_45;
    (&kernelContext_175)->g_gi_m_0 = &g_gi_m_45;
    threadgroup array<uint, int(1280)> g_gi_lo_45;
    (&kernelContext_175)->g_gi_lo_0 = &g_gi_lo_45;
    threadgroup array<uint, int(1280)> g_gi_hi_45;
    (&kernelContext_175)->g_gi_hi_0 = &g_gi_hi_45;
    uint k_49 = id_42.x;
    if(k_49 >= (params_45->chunk_count_0))
    {
        return;
    }
    float4 _S1331 = float4(*((&kernelContext_175)->ext_0+((&kernelContext_175)->params_0->ext_chunks_0 + 4U * k_49))) ;
    uint _S1332 = (as_type<uint>((_S1331.x)));
    uint _S1333 = (as_type<uint>((_S1331.y)));
    float4 worst_0 = float4(0.0f) ;
    uint e_7 = 0U;
    for(;;)
    {
        if(e_7 < _S1333)
        {
        }
        else
        {
            break;
        }
        float4 _S1334 = lp_side_0(5U * (_S1332 + e_7), &kernelContext_175);
        uint i_23 = (as_type<uint>((_S1334.w)));
        uint _S1335 = w_alive_0(&kernelContext_175);
        if((*((&kernelContext_175)->work_0+(_S1335 + i_23))) == 0U)
        {
            e_7 = e_7 + 1U;
            continue;
        }
        uint4 _S1336 = uint4(*((&kernelContext_175)->bonds_0+i_23)) ;
        LpBond_0 _S1337 = lp_bond_0(i_23, &kernelContext_175);
        uint _S1338 = _S1336.x;
        uint _S1339 = _S1336.y;
        thread LpBond_0 _S1340 = _S1337;
        thread float3 q_lin_5;
        thread float3 q_ang_5;
        lp_force_0(&_S1340, _S1338, _S1339, 0U, &q_lin_5, &q_ang_5, &kernelContext_175);
        thread JointBond_0 _S1341 = _S1337.law_0;
        Measures_0 _S1342 = stress_measures_0(&_S1341, q_lin_5, q_ang_5);
        JointMaterial_0 _S1343 = lp_material_0(_S1337.law_0.ids_3.x, &kernelContext_175);
        float _S1344 = _S1337.law_0.geom1_0.w;
        thread JointMaterial_0 _S1345 = _S1343;
        thread JointBond_0 _S1346 = _S1337.law_0;
        thread Measures_0 _S1347 = _S1342;
        float4 _S1348 = failure_indices_0(&_S1345, &_S1346, &_S1347, _S1344);
        worst_0 = max(worst_0, _S1348);
        e_7 = e_7 + 1U;
    }
    uint _S1349 = lp_view_0(k_49, &kernelContext_175);
    *((&kernelContext_175)->lp_0+_S1349) = packed_float4(worst_0) ;
    return;
}

[[kernel]] void fr_il_first_reset(uint3 id_43 [[thread_position_in_grid]], FractureParams_0 constant* params_46 [[buffer(0)]], atomic<uint> device* atom_46 [[buffer(5)]], uint device* work_46 [[buffer(4)]], uint device* sort_46 [[buffer(11)]], packed_float4 device* loads_46 [[buffer(12)]], packed_float4 device* frames_46 [[buffer(6)]], packed_float4 device* bodies_46 [[buffer(7)]], packed_float4 device* chunks_46 [[buffer(1)]], Record_natural_0 device* manifolds_46 [[buffer(10)]], packed_uint4 device* bonds_46 [[buffer(2)]], uint device* args_46 [[buffer(13)]], uint device* info_46 [[buffer(15)]], ScanParams_0 constant* scan_46 [[buffer(14)]], packed_float4 device* parts_46 [[buffer(3)]], packed_float4 device* colliders_46 [[buffer(8)]], packed_uint4 device* collider_info_46 [[buffer(9)]], packed_float4 device* view_chunks_46 [[buffer(17)]], ViewParams_0 constant* view_46 [[buffer(16)]], packed_float4 device* objects_46 [[buffer(18)]], uint device* shot_bodies_46 [[buffer(20)]], float device* lines_46 [[buffer(19)]], packed_float4 device* geometry_46 [[buffer(21)]], packed_float4 device* shots_46 [[buffer(22)]], packed_float4 device* lp_46 [[buffer(24)]], packed_float4 device* ext_49 [[buffer(23)]], packed_float4 device* engine_contacts_46 [[buffer(25)]], CrushParams_0 constant* crush_46 [[buffer(28)]], packed_float4 device* crush_rw_46 [[buffer(27)]], packed_float4 device* crush_tab_46 [[buffer(26)]], packed_float4 device* sw_46 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_176;
    (&kernelContext_176)->params_0 = params_46;
    (&kernelContext_176)->atom_0 = atom_46;
    (&kernelContext_176)->work_0 = work_46;
    (&kernelContext_176)->sort_0 = sort_46;
    (&kernelContext_176)->loads_0 = loads_46;
    (&kernelContext_176)->frames_0 = frames_46;
    (&kernelContext_176)->bodies_0 = bodies_46;
    (&kernelContext_176)->chunks_0 = chunks_46;
    (&kernelContext_176)->manifolds_0 = manifolds_46;
    (&kernelContext_176)->bonds_0 = bonds_46;
    (&kernelContext_176)->args_0 = args_46;
    (&kernelContext_176)->info_0 = info_46;
    (&kernelContext_176)->scan_0 = scan_46;
    (&kernelContext_176)->parts_0 = parts_46;
    (&kernelContext_176)->colliders_0 = colliders_46;
    (&kernelContext_176)->collider_info_0 = collider_info_46;
    (&kernelContext_176)->view_chunks_0 = view_chunks_46;
    (&kernelContext_176)->view_0 = view_46;
    (&kernelContext_176)->objects_0 = objects_46;
    (&kernelContext_176)->shot_bodies_0 = shot_bodies_46;
    (&kernelContext_176)->lines_0 = lines_46;
    (&kernelContext_176)->geometry_0 = geometry_46;
    (&kernelContext_176)->shots_0 = shots_46;
    (&kernelContext_176)->lp_0 = lp_46;
    (&kernelContext_176)->ext_0 = ext_49;
    (&kernelContext_176)->engine_contacts_0 = engine_contacts_46;
    (&kernelContext_176)->crush_0 = crush_46;
    (&kernelContext_176)->crush_rw_0 = crush_rw_46;
    (&kernelContext_176)->crush_tab_0 = crush_tab_46;
    (&kernelContext_176)->sw_0 = sw_46;
    threadgroup array<uint, int(1024)> g_scan_46;
    (&kernelContext_176)->g_scan_0 = &g_scan_46;
    threadgroup array<float, int(64)> g_il_best_46;
    (&kernelContext_176)->g_il_best_0 = &g_il_best_46;
    threadgroup array<float, int(256)> g_gi_x_46;
    (&kernelContext_176)->g_gi_x_0 = &g_gi_x_46;
    threadgroup array<float, int(256)> g_gi_m_46;
    (&kernelContext_176)->g_gi_m_0 = &g_gi_m_46;
    threadgroup array<uint, int(1280)> g_gi_lo_46;
    (&kernelContext_176)->g_gi_lo_0 = &g_gi_lo_46;
    threadgroup array<uint, int(1280)> g_gi_hi_46;
    (&kernelContext_176)->g_gi_hi_0 = &g_gi_hi_46;
    uint _S1350 = id_43.x;
    if(_S1350 == 0U)
    {
        uint _S1351 = a_il_cursor_1(&kernelContext_176);
        atomic_store_explicit((&kernelContext_176)->atom_0+_S1351, 0U, memory_order_relaxed);
    }
    if(_S1350 < ((&kernelContext_176)->params_0->shot_count_0))
    {
        uint _S1352 = a_first_1(_S1350, &kernelContext_176);
        atomic_store_explicit((&kernelContext_176)->atom_0+_S1352, 2139095040U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_il_first(uint3 id_44 [[thread_position_in_grid]], FractureParams_0 constant* params_47 [[buffer(0)]], atomic<uint> device* atom_47 [[buffer(5)]], uint device* work_47 [[buffer(4)]], uint device* sort_47 [[buffer(11)]], packed_float4 device* loads_47 [[buffer(12)]], packed_float4 device* frames_47 [[buffer(6)]], packed_float4 device* bodies_47 [[buffer(7)]], packed_float4 device* chunks_47 [[buffer(1)]], Record_natural_0 device* manifolds_47 [[buffer(10)]], packed_uint4 device* bonds_47 [[buffer(2)]], uint device* args_47 [[buffer(13)]], uint device* info_47 [[buffer(15)]], ScanParams_0 constant* scan_47 [[buffer(14)]], packed_float4 device* parts_47 [[buffer(3)]], packed_float4 device* colliders_47 [[buffer(8)]], packed_uint4 device* collider_info_47 [[buffer(9)]], packed_float4 device* view_chunks_47 [[buffer(17)]], ViewParams_0 constant* view_47 [[buffer(16)]], packed_float4 device* objects_47 [[buffer(18)]], uint device* shot_bodies_47 [[buffer(20)]], float device* lines_47 [[buffer(19)]], packed_float4 device* geometry_47 [[buffer(21)]], packed_float4 device* shots_47 [[buffer(22)]], packed_float4 device* lp_47 [[buffer(24)]], packed_float4 device* ext_50 [[buffer(23)]], packed_float4 device* engine_contacts_47 [[buffer(25)]], CrushParams_0 constant* crush_47 [[buffer(28)]], packed_float4 device* crush_rw_47 [[buffer(27)]], packed_float4 device* crush_tab_47 [[buffer(26)]], packed_float4 device* sw_47 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_177;
    (&kernelContext_177)->params_0 = params_47;
    (&kernelContext_177)->atom_0 = atom_47;
    (&kernelContext_177)->work_0 = work_47;
    (&kernelContext_177)->sort_0 = sort_47;
    (&kernelContext_177)->loads_0 = loads_47;
    (&kernelContext_177)->frames_0 = frames_47;
    (&kernelContext_177)->bodies_0 = bodies_47;
    (&kernelContext_177)->chunks_0 = chunks_47;
    (&kernelContext_177)->manifolds_0 = manifolds_47;
    (&kernelContext_177)->bonds_0 = bonds_47;
    (&kernelContext_177)->args_0 = args_47;
    (&kernelContext_177)->info_0 = info_47;
    (&kernelContext_177)->scan_0 = scan_47;
    (&kernelContext_177)->parts_0 = parts_47;
    (&kernelContext_177)->colliders_0 = colliders_47;
    (&kernelContext_177)->collider_info_0 = collider_info_47;
    (&kernelContext_177)->view_chunks_0 = view_chunks_47;
    (&kernelContext_177)->view_0 = view_47;
    (&kernelContext_177)->objects_0 = objects_47;
    (&kernelContext_177)->shot_bodies_0 = shot_bodies_47;
    (&kernelContext_177)->lines_0 = lines_47;
    (&kernelContext_177)->geometry_0 = geometry_47;
    (&kernelContext_177)->shots_0 = shots_47;
    (&kernelContext_177)->lp_0 = lp_47;
    (&kernelContext_177)->ext_0 = ext_50;
    (&kernelContext_177)->engine_contacts_0 = engine_contacts_47;
    (&kernelContext_177)->crush_0 = crush_47;
    (&kernelContext_177)->crush_rw_0 = crush_rw_47;
    (&kernelContext_177)->crush_tab_0 = crush_tab_47;
    (&kernelContext_177)->sw_0 = sw_47;
    threadgroup array<uint, int(1024)> g_scan_47;
    (&kernelContext_177)->g_scan_0 = &g_scan_47;
    threadgroup array<float, int(64)> g_il_best_47;
    (&kernelContext_177)->g_il_best_0 = &g_il_best_47;
    threadgroup array<float, int(256)> g_gi_x_47;
    (&kernelContext_177)->g_gi_x_0 = &g_gi_x_47;
    threadgroup array<float, int(256)> g_gi_m_47;
    (&kernelContext_177)->g_gi_m_0 = &g_gi_m_47;
    threadgroup array<uint, int(1280)> g_gi_lo_47;
    (&kernelContext_177)->g_gi_lo_0 = &g_gi_lo_47;
    threadgroup array<uint, int(1280)> g_gi_hi_47;
    (&kernelContext_177)->g_gi_hi_0 = &g_gi_hi_47;
    uint b_53 = id_44.x;
    bool _S1353;
    if(b_53 >= (params_47->body_count_0))
    {
        _S1353 = true;
    }
    else
    {
        _S1353 = ((&kernelContext_177)->params_0->shot_count_0) == 0U;
    }
    if(_S1353)
    {
        return;
    }
    thread uint shot_10;
    bool _S1354 = struck_0(b_53, &shot_10, &kernelContext_177);
    if(!_S1354)
    {
        return;
    }
    uint _S1355 = a_first_1(shot_10, &kernelContext_177);
    atomic<uint> device* _S1356 = (&kernelContext_177)->atom_0+_S1355;
    uint _S1357 = a_strike_0(&kernelContext_177);
    uint _S1358 = atomic_load_explicit((&kernelContext_177)->atom_0+(_S1357 + 9U * b_53 + 6U), memory_order_relaxed);
    uint _S1359 = atomic_fetch_min_explicit(_S1356, _S1358, memory_order_relaxed);
    return;
}

bool cs_struck_1(uint b_54, KernelContext_0 thread* kernelContext_178)
{
    bool _S1360;
    if(b_54 < (kernelContext_178->params_0->body_count_0))
    {
        uint _S1361 = a_cs_0(b_54, kernelContext_178);
        uint _S1362 = atomic_load_explicit(kernelContext_178->atom_0+(_S1361 + 1U), memory_order_relaxed);
        _S1360 = _S1362 != 0U;
    }
    else
    {
        _S1360 = false;
    }
    return _S1360;
}

[[kernel]] void fr_il_begin(uint3 id_45 [[thread_position_in_grid]], FractureParams_0 constant* params_48 [[buffer(0)]], atomic<uint> device* atom_48 [[buffer(5)]], uint device* work_48 [[buffer(4)]], uint device* sort_48 [[buffer(11)]], packed_float4 device* loads_48 [[buffer(12)]], packed_float4 device* frames_48 [[buffer(6)]], packed_float4 device* bodies_48 [[buffer(7)]], packed_float4 device* chunks_48 [[buffer(1)]], Record_natural_0 device* manifolds_48 [[buffer(10)]], packed_uint4 device* bonds_48 [[buffer(2)]], uint device* args_48 [[buffer(13)]], uint device* info_48 [[buffer(15)]], ScanParams_0 constant* scan_48 [[buffer(14)]], packed_float4 device* parts_48 [[buffer(3)]], packed_float4 device* colliders_48 [[buffer(8)]], packed_uint4 device* collider_info_48 [[buffer(9)]], packed_float4 device* view_chunks_48 [[buffer(17)]], ViewParams_0 constant* view_48 [[buffer(16)]], packed_float4 device* objects_48 [[buffer(18)]], uint device* shot_bodies_48 [[buffer(20)]], float device* lines_48 [[buffer(19)]], packed_float4 device* geometry_48 [[buffer(21)]], packed_float4 device* shots_48 [[buffer(22)]], packed_float4 device* lp_48 [[buffer(24)]], packed_float4 device* ext_51 [[buffer(23)]], packed_float4 device* engine_contacts_48 [[buffer(25)]], CrushParams_0 constant* crush_48 [[buffer(28)]], packed_float4 device* crush_rw_48 [[buffer(27)]], packed_float4 device* crush_tab_48 [[buffer(26)]], packed_float4 device* sw_48 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_179;
    (&kernelContext_179)->params_0 = params_48;
    (&kernelContext_179)->atom_0 = atom_48;
    (&kernelContext_179)->work_0 = work_48;
    (&kernelContext_179)->sort_0 = sort_48;
    (&kernelContext_179)->loads_0 = loads_48;
    (&kernelContext_179)->frames_0 = frames_48;
    (&kernelContext_179)->bodies_0 = bodies_48;
    (&kernelContext_179)->chunks_0 = chunks_48;
    (&kernelContext_179)->manifolds_0 = manifolds_48;
    (&kernelContext_179)->bonds_0 = bonds_48;
    (&kernelContext_179)->args_0 = args_48;
    (&kernelContext_179)->info_0 = info_48;
    (&kernelContext_179)->scan_0 = scan_48;
    (&kernelContext_179)->parts_0 = parts_48;
    (&kernelContext_179)->colliders_0 = colliders_48;
    (&kernelContext_179)->collider_info_0 = collider_info_48;
    (&kernelContext_179)->view_chunks_0 = view_chunks_48;
    (&kernelContext_179)->view_0 = view_48;
    (&kernelContext_179)->objects_0 = objects_48;
    (&kernelContext_179)->shot_bodies_0 = shot_bodies_48;
    (&kernelContext_179)->lines_0 = lines_48;
    (&kernelContext_179)->geometry_0 = geometry_48;
    (&kernelContext_179)->shots_0 = shots_48;
    (&kernelContext_179)->lp_0 = lp_48;
    (&kernelContext_179)->ext_0 = ext_51;
    (&kernelContext_179)->engine_contacts_0 = engine_contacts_48;
    (&kernelContext_179)->crush_0 = crush_48;
    (&kernelContext_179)->crush_rw_0 = crush_rw_48;
    (&kernelContext_179)->crush_tab_0 = crush_tab_48;
    (&kernelContext_179)->sw_0 = sw_48;
    threadgroup array<uint, int(1024)> g_scan_48;
    (&kernelContext_179)->g_scan_0 = &g_scan_48;
    threadgroup array<float, int(64)> g_il_best_48;
    (&kernelContext_179)->g_il_best_0 = &g_il_best_48;
    threadgroup array<float, int(256)> g_gi_x_48;
    (&kernelContext_179)->g_gi_x_0 = &g_gi_x_48;
    threadgroup array<float, int(256)> g_gi_m_48;
    (&kernelContext_179)->g_gi_m_0 = &g_gi_m_48;
    threadgroup array<uint, int(1280)> g_gi_lo_48;
    (&kernelContext_179)->g_gi_lo_0 = &g_gi_lo_48;
    threadgroup array<uint, int(1280)> g_gi_hi_48;
    (&kernelContext_179)->g_gi_hi_0 = &g_gi_hi_48;
    if((params_48->shot_count_0) > 0U)
    {
        il_begin_1(id_45.x, &kernelContext_179);
    }
    return;
}

[[kernel]] void fr_il_tube_count(uint3 id_46 [[thread_position_in_grid]], FractureParams_0 constant* params_49 [[buffer(0)]], atomic<uint> device* atom_49 [[buffer(5)]], uint device* work_49 [[buffer(4)]], uint device* sort_49 [[buffer(11)]], packed_float4 device* loads_49 [[buffer(12)]], packed_float4 device* frames_49 [[buffer(6)]], packed_float4 device* bodies_49 [[buffer(7)]], packed_float4 device* chunks_49 [[buffer(1)]], Record_natural_0 device* manifolds_49 [[buffer(10)]], packed_uint4 device* bonds_49 [[buffer(2)]], uint device* args_49 [[buffer(13)]], uint device* info_49 [[buffer(15)]], ScanParams_0 constant* scan_49 [[buffer(14)]], packed_float4 device* parts_49 [[buffer(3)]], packed_float4 device* colliders_49 [[buffer(8)]], packed_uint4 device* collider_info_49 [[buffer(9)]], packed_float4 device* view_chunks_49 [[buffer(17)]], ViewParams_0 constant* view_49 [[buffer(16)]], packed_float4 device* objects_49 [[buffer(18)]], uint device* shot_bodies_49 [[buffer(20)]], float device* lines_49 [[buffer(19)]], packed_float4 device* geometry_49 [[buffer(21)]], packed_float4 device* shots_49 [[buffer(22)]], packed_float4 device* lp_49 [[buffer(24)]], packed_float4 device* ext_52 [[buffer(23)]], packed_float4 device* engine_contacts_49 [[buffer(25)]], CrushParams_0 constant* crush_49 [[buffer(28)]], packed_float4 device* crush_rw_49 [[buffer(27)]], packed_float4 device* crush_tab_49 [[buffer(26)]], packed_float4 device* sw_49 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_180;
    (&kernelContext_180)->params_0 = params_49;
    (&kernelContext_180)->atom_0 = atom_49;
    (&kernelContext_180)->work_0 = work_49;
    (&kernelContext_180)->sort_0 = sort_49;
    (&kernelContext_180)->loads_0 = loads_49;
    (&kernelContext_180)->frames_0 = frames_49;
    (&kernelContext_180)->bodies_0 = bodies_49;
    (&kernelContext_180)->chunks_0 = chunks_49;
    (&kernelContext_180)->manifolds_0 = manifolds_49;
    (&kernelContext_180)->bonds_0 = bonds_49;
    (&kernelContext_180)->args_0 = args_49;
    (&kernelContext_180)->info_0 = info_49;
    (&kernelContext_180)->scan_0 = scan_49;
    (&kernelContext_180)->parts_0 = parts_49;
    (&kernelContext_180)->colliders_0 = colliders_49;
    (&kernelContext_180)->collider_info_0 = collider_info_49;
    (&kernelContext_180)->view_chunks_0 = view_chunks_49;
    (&kernelContext_180)->view_0 = view_49;
    (&kernelContext_180)->objects_0 = objects_49;
    (&kernelContext_180)->shot_bodies_0 = shot_bodies_49;
    (&kernelContext_180)->lines_0 = lines_49;
    (&kernelContext_180)->geometry_0 = geometry_49;
    (&kernelContext_180)->shots_0 = shots_49;
    (&kernelContext_180)->lp_0 = lp_49;
    (&kernelContext_180)->ext_0 = ext_52;
    (&kernelContext_180)->engine_contacts_0 = engine_contacts_49;
    (&kernelContext_180)->crush_0 = crush_49;
    (&kernelContext_180)->crush_rw_0 = crush_rw_49;
    (&kernelContext_180)->crush_tab_0 = crush_tab_49;
    (&kernelContext_180)->sw_0 = sw_49;
    threadgroup array<uint, int(1024)> g_scan_49;
    (&kernelContext_180)->g_scan_0 = &g_scan_49;
    threadgroup array<float, int(64)> g_il_best_49;
    (&kernelContext_180)->g_il_best_0 = &g_il_best_49;
    threadgroup array<float, int(256)> g_gi_x_49;
    (&kernelContext_180)->g_gi_x_0 = &g_gi_x_49;
    threadgroup array<float, int(256)> g_gi_m_49;
    (&kernelContext_180)->g_gi_m_0 = &g_gi_m_49;
    threadgroup array<uint, int(1280)> g_gi_lo_49;
    (&kernelContext_180)->g_gi_lo_0 = &g_gi_lo_49;
    threadgroup array<uint, int(1280)> g_gi_hi_49;
    (&kernelContext_180)->g_gi_hi_0 = &g_gi_hi_49;
    if((params_49->shot_count_0) > 0U)
    {
        il_tube_count_1(id_46.x, &kernelContext_180);
    }
    return;
}

[[kernel]] void fr_il_tube_base(uint3 id_47 [[thread_position_in_grid]], FractureParams_0 constant* params_50 [[buffer(0)]], atomic<uint> device* atom_50 [[buffer(5)]], uint device* work_50 [[buffer(4)]], uint device* sort_50 [[buffer(11)]], packed_float4 device* loads_50 [[buffer(12)]], packed_float4 device* frames_50 [[buffer(6)]], packed_float4 device* bodies_50 [[buffer(7)]], packed_float4 device* chunks_50 [[buffer(1)]], Record_natural_0 device* manifolds_50 [[buffer(10)]], packed_uint4 device* bonds_50 [[buffer(2)]], uint device* args_50 [[buffer(13)]], uint device* info_50 [[buffer(15)]], ScanParams_0 constant* scan_50 [[buffer(14)]], packed_float4 device* parts_50 [[buffer(3)]], packed_float4 device* colliders_50 [[buffer(8)]], packed_uint4 device* collider_info_50 [[buffer(9)]], packed_float4 device* view_chunks_50 [[buffer(17)]], ViewParams_0 constant* view_50 [[buffer(16)]], packed_float4 device* objects_50 [[buffer(18)]], uint device* shot_bodies_50 [[buffer(20)]], float device* lines_50 [[buffer(19)]], packed_float4 device* geometry_50 [[buffer(21)]], packed_float4 device* shots_50 [[buffer(22)]], packed_float4 device* lp_50 [[buffer(24)]], packed_float4 device* ext_53 [[buffer(23)]], packed_float4 device* engine_contacts_50 [[buffer(25)]], CrushParams_0 constant* crush_50 [[buffer(28)]], packed_float4 device* crush_rw_50 [[buffer(27)]], packed_float4 device* crush_tab_50 [[buffer(26)]], packed_float4 device* sw_50 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_181;
    (&kernelContext_181)->params_0 = params_50;
    (&kernelContext_181)->atom_0 = atom_50;
    (&kernelContext_181)->work_0 = work_50;
    (&kernelContext_181)->sort_0 = sort_50;
    (&kernelContext_181)->loads_0 = loads_50;
    (&kernelContext_181)->frames_0 = frames_50;
    (&kernelContext_181)->bodies_0 = bodies_50;
    (&kernelContext_181)->chunks_0 = chunks_50;
    (&kernelContext_181)->manifolds_0 = manifolds_50;
    (&kernelContext_181)->bonds_0 = bonds_50;
    (&kernelContext_181)->args_0 = args_50;
    (&kernelContext_181)->info_0 = info_50;
    (&kernelContext_181)->scan_0 = scan_50;
    (&kernelContext_181)->parts_0 = parts_50;
    (&kernelContext_181)->colliders_0 = colliders_50;
    (&kernelContext_181)->collider_info_0 = collider_info_50;
    (&kernelContext_181)->view_chunks_0 = view_chunks_50;
    (&kernelContext_181)->view_0 = view_50;
    (&kernelContext_181)->objects_0 = objects_50;
    (&kernelContext_181)->shot_bodies_0 = shot_bodies_50;
    (&kernelContext_181)->lines_0 = lines_50;
    (&kernelContext_181)->geometry_0 = geometry_50;
    (&kernelContext_181)->shots_0 = shots_50;
    (&kernelContext_181)->lp_0 = lp_50;
    (&kernelContext_181)->ext_0 = ext_53;
    (&kernelContext_181)->engine_contacts_0 = engine_contacts_50;
    (&kernelContext_181)->crush_0 = crush_50;
    (&kernelContext_181)->crush_rw_0 = crush_rw_50;
    (&kernelContext_181)->crush_tab_0 = crush_tab_50;
    (&kernelContext_181)->sw_0 = sw_50;
    threadgroup array<uint, int(1024)> g_scan_50;
    (&kernelContext_181)->g_scan_0 = &g_scan_50;
    threadgroup array<float, int(64)> g_il_best_50;
    (&kernelContext_181)->g_il_best_0 = &g_il_best_50;
    threadgroup array<float, int(256)> g_gi_x_50;
    (&kernelContext_181)->g_gi_x_0 = &g_gi_x_50;
    threadgroup array<float, int(256)> g_gi_m_50;
    (&kernelContext_181)->g_gi_m_0 = &g_gi_m_50;
    threadgroup array<uint, int(1280)> g_gi_lo_50;
    (&kernelContext_181)->g_gi_lo_0 = &g_gi_lo_50;
    threadgroup array<uint, int(1280)> g_gi_hi_50;
    (&kernelContext_181)->g_gi_hi_0 = &g_gi_hi_50;
    if((params_50->shot_count_0) > 0U)
    {
        il_tube_base_1(id_47.x, &kernelContext_181);
    }
    return;
}

[[kernel]] void fr_il_tube_collect(uint3 id_48 [[thread_position_in_grid]], FractureParams_0 constant* params_51 [[buffer(0)]], atomic<uint> device* atom_51 [[buffer(5)]], uint device* work_51 [[buffer(4)]], uint device* sort_51 [[buffer(11)]], packed_float4 device* loads_51 [[buffer(12)]], packed_float4 device* frames_51 [[buffer(6)]], packed_float4 device* bodies_51 [[buffer(7)]], packed_float4 device* chunks_51 [[buffer(1)]], Record_natural_0 device* manifolds_51 [[buffer(10)]], packed_uint4 device* bonds_51 [[buffer(2)]], uint device* args_51 [[buffer(13)]], uint device* info_51 [[buffer(15)]], ScanParams_0 constant* scan_51 [[buffer(14)]], packed_float4 device* parts_51 [[buffer(3)]], packed_float4 device* colliders_51 [[buffer(8)]], packed_uint4 device* collider_info_51 [[buffer(9)]], packed_float4 device* view_chunks_51 [[buffer(17)]], ViewParams_0 constant* view_51 [[buffer(16)]], packed_float4 device* objects_51 [[buffer(18)]], uint device* shot_bodies_51 [[buffer(20)]], float device* lines_51 [[buffer(19)]], packed_float4 device* geometry_51 [[buffer(21)]], packed_float4 device* shots_51 [[buffer(22)]], packed_float4 device* lp_51 [[buffer(24)]], packed_float4 device* ext_54 [[buffer(23)]], packed_float4 device* engine_contacts_51 [[buffer(25)]], CrushParams_0 constant* crush_51 [[buffer(28)]], packed_float4 device* crush_rw_51 [[buffer(27)]], packed_float4 device* crush_tab_51 [[buffer(26)]], packed_float4 device* sw_51 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_182;
    (&kernelContext_182)->params_0 = params_51;
    (&kernelContext_182)->atom_0 = atom_51;
    (&kernelContext_182)->work_0 = work_51;
    (&kernelContext_182)->sort_0 = sort_51;
    (&kernelContext_182)->loads_0 = loads_51;
    (&kernelContext_182)->frames_0 = frames_51;
    (&kernelContext_182)->bodies_0 = bodies_51;
    (&kernelContext_182)->chunks_0 = chunks_51;
    (&kernelContext_182)->manifolds_0 = manifolds_51;
    (&kernelContext_182)->bonds_0 = bonds_51;
    (&kernelContext_182)->args_0 = args_51;
    (&kernelContext_182)->info_0 = info_51;
    (&kernelContext_182)->scan_0 = scan_51;
    (&kernelContext_182)->parts_0 = parts_51;
    (&kernelContext_182)->colliders_0 = colliders_51;
    (&kernelContext_182)->collider_info_0 = collider_info_51;
    (&kernelContext_182)->view_chunks_0 = view_chunks_51;
    (&kernelContext_182)->view_0 = view_51;
    (&kernelContext_182)->objects_0 = objects_51;
    (&kernelContext_182)->shot_bodies_0 = shot_bodies_51;
    (&kernelContext_182)->lines_0 = lines_51;
    (&kernelContext_182)->geometry_0 = geometry_51;
    (&kernelContext_182)->shots_0 = shots_51;
    (&kernelContext_182)->lp_0 = lp_51;
    (&kernelContext_182)->ext_0 = ext_54;
    (&kernelContext_182)->engine_contacts_0 = engine_contacts_51;
    (&kernelContext_182)->crush_0 = crush_51;
    (&kernelContext_182)->crush_rw_0 = crush_rw_51;
    (&kernelContext_182)->crush_tab_0 = crush_tab_51;
    (&kernelContext_182)->sw_0 = sw_51;
    threadgroup array<uint, int(1024)> g_scan_51;
    (&kernelContext_182)->g_scan_0 = &g_scan_51;
    threadgroup array<float, int(64)> g_il_best_51;
    (&kernelContext_182)->g_il_best_0 = &g_il_best_51;
    threadgroup array<float, int(256)> g_gi_x_51;
    (&kernelContext_182)->g_gi_x_0 = &g_gi_x_51;
    threadgroup array<float, int(256)> g_gi_m_51;
    (&kernelContext_182)->g_gi_m_0 = &g_gi_m_51;
    threadgroup array<uint, int(1280)> g_gi_lo_51;
    (&kernelContext_182)->g_gi_lo_0 = &g_gi_lo_51;
    threadgroup array<uint, int(1280)> g_gi_hi_51;
    (&kernelContext_182)->g_gi_hi_0 = &g_gi_hi_51;
    if((params_51->shot_count_0) > 0U)
    {
        il_tube_collect_1(id_48.x, &kernelContext_182);
    }
    return;
}

[[kernel]] void fr_il_run(uint3 group_1 [[threadgroup_position_in_grid]], uint3 thread_4 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_52 [[buffer(0)]], atomic<uint> device* atom_52 [[buffer(5)]], uint device* work_52 [[buffer(4)]], uint device* sort_52 [[buffer(11)]], packed_float4 device* loads_52 [[buffer(12)]], packed_float4 device* frames_52 [[buffer(6)]], packed_float4 device* bodies_52 [[buffer(7)]], packed_float4 device* chunks_52 [[buffer(1)]], Record_natural_0 device* manifolds_52 [[buffer(10)]], packed_uint4 device* bonds_52 [[buffer(2)]], uint device* args_52 [[buffer(13)]], uint device* info_52 [[buffer(15)]], ScanParams_0 constant* scan_52 [[buffer(14)]], packed_float4 device* parts_52 [[buffer(3)]], packed_float4 device* colliders_52 [[buffer(8)]], packed_uint4 device* collider_info_52 [[buffer(9)]], packed_float4 device* view_chunks_52 [[buffer(17)]], ViewParams_0 constant* view_52 [[buffer(16)]], packed_float4 device* objects_52 [[buffer(18)]], uint device* shot_bodies_52 [[buffer(20)]], float device* lines_52 [[buffer(19)]], packed_float4 device* geometry_52 [[buffer(21)]], packed_float4 device* shots_52 [[buffer(22)]], packed_float4 device* lp_52 [[buffer(24)]], packed_float4 device* ext_55 [[buffer(23)]], packed_float4 device* engine_contacts_52 [[buffer(25)]], CrushParams_0 constant* crush_52 [[buffer(28)]], packed_float4 device* crush_rw_52 [[buffer(27)]], packed_float4 device* crush_tab_52 [[buffer(26)]], packed_float4 device* sw_52 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_183;
    (&kernelContext_183)->params_0 = params_52;
    (&kernelContext_183)->atom_0 = atom_52;
    (&kernelContext_183)->work_0 = work_52;
    (&kernelContext_183)->sort_0 = sort_52;
    (&kernelContext_183)->loads_0 = loads_52;
    (&kernelContext_183)->frames_0 = frames_52;
    (&kernelContext_183)->bodies_0 = bodies_52;
    (&kernelContext_183)->chunks_0 = chunks_52;
    (&kernelContext_183)->manifolds_0 = manifolds_52;
    (&kernelContext_183)->bonds_0 = bonds_52;
    (&kernelContext_183)->args_0 = args_52;
    (&kernelContext_183)->info_0 = info_52;
    (&kernelContext_183)->scan_0 = scan_52;
    (&kernelContext_183)->parts_0 = parts_52;
    (&kernelContext_183)->colliders_0 = colliders_52;
    (&kernelContext_183)->collider_info_0 = collider_info_52;
    (&kernelContext_183)->view_chunks_0 = view_chunks_52;
    (&kernelContext_183)->view_0 = view_52;
    (&kernelContext_183)->objects_0 = objects_52;
    (&kernelContext_183)->shot_bodies_0 = shot_bodies_52;
    (&kernelContext_183)->lines_0 = lines_52;
    (&kernelContext_183)->geometry_0 = geometry_52;
    (&kernelContext_183)->shots_0 = shots_52;
    (&kernelContext_183)->lp_0 = lp_52;
    (&kernelContext_183)->ext_0 = ext_55;
    (&kernelContext_183)->engine_contacts_0 = engine_contacts_52;
    (&kernelContext_183)->crush_0 = crush_52;
    (&kernelContext_183)->crush_rw_0 = crush_rw_52;
    (&kernelContext_183)->crush_tab_0 = crush_tab_52;
    (&kernelContext_183)->sw_0 = sw_52;
    threadgroup array<uint, int(1024)> g_scan_52;
    (&kernelContext_183)->g_scan_0 = &g_scan_52;
    threadgroup array<float, int(64)> g_il_best_52;
    (&kernelContext_183)->g_il_best_0 = &g_il_best_52;
    threadgroup array<float, int(256)> g_gi_x_52;
    (&kernelContext_183)->g_gi_x_0 = &g_gi_x_52;
    threadgroup array<float, int(256)> g_gi_m_52;
    (&kernelContext_183)->g_gi_m_0 = &g_gi_m_52;
    threadgroup array<uint, int(1280)> g_gi_lo_52;
    (&kernelContext_183)->g_gi_lo_0 = &g_gi_lo_52;
    threadgroup array<uint, int(1280)> g_gi_hi_52;
    (&kernelContext_183)->g_gi_hi_0 = &g_gi_hi_52;
    uint b_55 = group_1.y * 65535U + group_1.x;
    bool _S1363;
    if((params_52->shot_count_0) > 0U)
    {
        _S1363 = b_55 < ((&kernelContext_183)->params_0->body_count_0);
    }
    else
    {
        _S1363 = false;
    }
    if(_S1363)
    {
        il_run_1(b_55, thread_4.x, &kernelContext_183);
    }
    return;
}

[[kernel]] void fr_il_strike(uint3 id_49 [[thread_position_in_grid]], FractureParams_0 constant* params_53 [[buffer(0)]], atomic<uint> device* atom_53 [[buffer(5)]], uint device* work_53 [[buffer(4)]], uint device* sort_53 [[buffer(11)]], packed_float4 device* loads_53 [[buffer(12)]], packed_float4 device* frames_53 [[buffer(6)]], packed_float4 device* bodies_53 [[buffer(7)]], packed_float4 device* chunks_53 [[buffer(1)]], Record_natural_0 device* manifolds_53 [[buffer(10)]], packed_uint4 device* bonds_53 [[buffer(2)]], uint device* args_53 [[buffer(13)]], uint device* info_53 [[buffer(15)]], ScanParams_0 constant* scan_53 [[buffer(14)]], packed_float4 device* parts_53 [[buffer(3)]], packed_float4 device* colliders_53 [[buffer(8)]], packed_uint4 device* collider_info_53 [[buffer(9)]], packed_float4 device* view_chunks_53 [[buffer(17)]], ViewParams_0 constant* view_53 [[buffer(16)]], packed_float4 device* objects_53 [[buffer(18)]], uint device* shot_bodies_53 [[buffer(20)]], float device* lines_53 [[buffer(19)]], packed_float4 device* geometry_53 [[buffer(21)]], packed_float4 device* shots_53 [[buffer(22)]], packed_float4 device* lp_53 [[buffer(24)]], packed_float4 device* ext_56 [[buffer(23)]], packed_float4 device* engine_contacts_53 [[buffer(25)]], CrushParams_0 constant* crush_53 [[buffer(28)]], packed_float4 device* crush_rw_53 [[buffer(27)]], packed_float4 device* crush_tab_53 [[buffer(26)]], packed_float4 device* sw_53 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_184;
    (&kernelContext_184)->params_0 = params_53;
    (&kernelContext_184)->atom_0 = atom_53;
    (&kernelContext_184)->work_0 = work_53;
    (&kernelContext_184)->sort_0 = sort_53;
    (&kernelContext_184)->loads_0 = loads_53;
    (&kernelContext_184)->frames_0 = frames_53;
    (&kernelContext_184)->bodies_0 = bodies_53;
    (&kernelContext_184)->chunks_0 = chunks_53;
    (&kernelContext_184)->manifolds_0 = manifolds_53;
    (&kernelContext_184)->bonds_0 = bonds_53;
    (&kernelContext_184)->args_0 = args_53;
    (&kernelContext_184)->info_0 = info_53;
    (&kernelContext_184)->scan_0 = scan_53;
    (&kernelContext_184)->parts_0 = parts_53;
    (&kernelContext_184)->colliders_0 = colliders_53;
    (&kernelContext_184)->collider_info_0 = collider_info_53;
    (&kernelContext_184)->view_chunks_0 = view_chunks_53;
    (&kernelContext_184)->view_0 = view_53;
    (&kernelContext_184)->objects_0 = objects_53;
    (&kernelContext_184)->shot_bodies_0 = shot_bodies_53;
    (&kernelContext_184)->lines_0 = lines_53;
    (&kernelContext_184)->geometry_0 = geometry_53;
    (&kernelContext_184)->shots_0 = shots_53;
    (&kernelContext_184)->lp_0 = lp_53;
    (&kernelContext_184)->ext_0 = ext_56;
    (&kernelContext_184)->engine_contacts_0 = engine_contacts_53;
    (&kernelContext_184)->crush_0 = crush_53;
    (&kernelContext_184)->crush_rw_0 = crush_rw_53;
    (&kernelContext_184)->crush_tab_0 = crush_tab_53;
    (&kernelContext_184)->sw_0 = sw_53;
    threadgroup array<uint, int(1024)> g_scan_53;
    (&kernelContext_184)->g_scan_0 = &g_scan_53;
    threadgroup array<float, int(64)> g_il_best_53;
    (&kernelContext_184)->g_il_best_0 = &g_il_best_53;
    threadgroup array<float, int(256)> g_gi_x_53;
    (&kernelContext_184)->g_gi_x_0 = &g_gi_x_53;
    threadgroup array<float, int(256)> g_gi_m_53;
    (&kernelContext_184)->g_gi_m_0 = &g_gi_m_53;
    threadgroup array<uint, int(1280)> g_gi_lo_53;
    (&kernelContext_184)->g_gi_lo_0 = &g_gi_lo_53;
    threadgroup array<uint, int(1280)> g_gi_hi_53;
    (&kernelContext_184)->g_gi_hi_0 = &g_gi_hi_53;
    if((params_53->shot_count_0) > 0U)
    {
        il_strike_1(id_49.x, &kernelContext_184);
    }
    return;
}

[[kernel]] void fr_il_mark(uint3 id_50 [[thread_position_in_grid]], FractureParams_0 constant* params_54 [[buffer(0)]], atomic<uint> device* atom_54 [[buffer(5)]], uint device* work_54 [[buffer(4)]], uint device* sort_54 [[buffer(11)]], packed_float4 device* loads_54 [[buffer(12)]], packed_float4 device* frames_54 [[buffer(6)]], packed_float4 device* bodies_54 [[buffer(7)]], packed_float4 device* chunks_54 [[buffer(1)]], Record_natural_0 device* manifolds_54 [[buffer(10)]], packed_uint4 device* bonds_54 [[buffer(2)]], uint device* args_54 [[buffer(13)]], uint device* info_54 [[buffer(15)]], ScanParams_0 constant* scan_54 [[buffer(14)]], packed_float4 device* parts_54 [[buffer(3)]], packed_float4 device* colliders_54 [[buffer(8)]], packed_uint4 device* collider_info_54 [[buffer(9)]], packed_float4 device* view_chunks_54 [[buffer(17)]], ViewParams_0 constant* view_54 [[buffer(16)]], packed_float4 device* objects_54 [[buffer(18)]], uint device* shot_bodies_54 [[buffer(20)]], float device* lines_54 [[buffer(19)]], packed_float4 device* geometry_54 [[buffer(21)]], packed_float4 device* shots_54 [[buffer(22)]], packed_float4 device* lp_54 [[buffer(24)]], packed_float4 device* ext_57 [[buffer(23)]], packed_float4 device* engine_contacts_54 [[buffer(25)]], CrushParams_0 constant* crush_54 [[buffer(28)]], packed_float4 device* crush_rw_54 [[buffer(27)]], packed_float4 device* crush_tab_54 [[buffer(26)]], packed_float4 device* sw_54 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_185;
    (&kernelContext_185)->params_0 = params_54;
    (&kernelContext_185)->atom_0 = atom_54;
    (&kernelContext_185)->work_0 = work_54;
    (&kernelContext_185)->sort_0 = sort_54;
    (&kernelContext_185)->loads_0 = loads_54;
    (&kernelContext_185)->frames_0 = frames_54;
    (&kernelContext_185)->bodies_0 = bodies_54;
    (&kernelContext_185)->chunks_0 = chunks_54;
    (&kernelContext_185)->manifolds_0 = manifolds_54;
    (&kernelContext_185)->bonds_0 = bonds_54;
    (&kernelContext_185)->args_0 = args_54;
    (&kernelContext_185)->info_0 = info_54;
    (&kernelContext_185)->scan_0 = scan_54;
    (&kernelContext_185)->parts_0 = parts_54;
    (&kernelContext_185)->colliders_0 = colliders_54;
    (&kernelContext_185)->collider_info_0 = collider_info_54;
    (&kernelContext_185)->view_chunks_0 = view_chunks_54;
    (&kernelContext_185)->view_0 = view_54;
    (&kernelContext_185)->objects_0 = objects_54;
    (&kernelContext_185)->shot_bodies_0 = shot_bodies_54;
    (&kernelContext_185)->lines_0 = lines_54;
    (&kernelContext_185)->geometry_0 = geometry_54;
    (&kernelContext_185)->shots_0 = shots_54;
    (&kernelContext_185)->lp_0 = lp_54;
    (&kernelContext_185)->ext_0 = ext_57;
    (&kernelContext_185)->engine_contacts_0 = engine_contacts_54;
    (&kernelContext_185)->crush_0 = crush_54;
    (&kernelContext_185)->crush_rw_0 = crush_rw_54;
    (&kernelContext_185)->crush_tab_0 = crush_tab_54;
    (&kernelContext_185)->sw_0 = sw_54;
    threadgroup array<uint, int(1024)> g_scan_54;
    (&kernelContext_185)->g_scan_0 = &g_scan_54;
    threadgroup array<float, int(64)> g_il_best_54;
    (&kernelContext_185)->g_il_best_0 = &g_il_best_54;
    threadgroup array<float, int(256)> g_gi_x_54;
    (&kernelContext_185)->g_gi_x_0 = &g_gi_x_54;
    threadgroup array<float, int(256)> g_gi_m_54;
    (&kernelContext_185)->g_gi_m_0 = &g_gi_m_54;
    threadgroup array<uint, int(1280)> g_gi_lo_54;
    (&kernelContext_185)->g_gi_lo_0 = &g_gi_lo_54;
    threadgroup array<uint, int(1280)> g_gi_hi_54;
    (&kernelContext_185)->g_gi_hi_0 = &g_gi_hi_54;
    if((params_54->shot_count_0) > 0U)
    {
        il_mark_1(id_50.x, &kernelContext_185);
    }
    return;
}

[[kernel]] void fr_il_carry(uint3 id_51 [[thread_position_in_grid]], FractureParams_0 constant* params_55 [[buffer(0)]], atomic<uint> device* atom_55 [[buffer(5)]], uint device* work_55 [[buffer(4)]], uint device* sort_55 [[buffer(11)]], packed_float4 device* loads_55 [[buffer(12)]], packed_float4 device* frames_55 [[buffer(6)]], packed_float4 device* bodies_55 [[buffer(7)]], packed_float4 device* chunks_55 [[buffer(1)]], Record_natural_0 device* manifolds_55 [[buffer(10)]], packed_uint4 device* bonds_55 [[buffer(2)]], uint device* args_55 [[buffer(13)]], uint device* info_55 [[buffer(15)]], ScanParams_0 constant* scan_55 [[buffer(14)]], packed_float4 device* parts_55 [[buffer(3)]], packed_float4 device* colliders_55 [[buffer(8)]], packed_uint4 device* collider_info_55 [[buffer(9)]], packed_float4 device* view_chunks_55 [[buffer(17)]], ViewParams_0 constant* view_55 [[buffer(16)]], packed_float4 device* objects_55 [[buffer(18)]], uint device* shot_bodies_55 [[buffer(20)]], float device* lines_55 [[buffer(19)]], packed_float4 device* geometry_55 [[buffer(21)]], packed_float4 device* shots_55 [[buffer(22)]], packed_float4 device* lp_55 [[buffer(24)]], packed_float4 device* ext_58 [[buffer(23)]], packed_float4 device* engine_contacts_55 [[buffer(25)]], CrushParams_0 constant* crush_55 [[buffer(28)]], packed_float4 device* crush_rw_55 [[buffer(27)]], packed_float4 device* crush_tab_55 [[buffer(26)]], packed_float4 device* sw_55 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_186;
    (&kernelContext_186)->params_0 = params_55;
    (&kernelContext_186)->atom_0 = atom_55;
    (&kernelContext_186)->work_0 = work_55;
    (&kernelContext_186)->sort_0 = sort_55;
    (&kernelContext_186)->loads_0 = loads_55;
    (&kernelContext_186)->frames_0 = frames_55;
    (&kernelContext_186)->bodies_0 = bodies_55;
    (&kernelContext_186)->chunks_0 = chunks_55;
    (&kernelContext_186)->manifolds_0 = manifolds_55;
    (&kernelContext_186)->bonds_0 = bonds_55;
    (&kernelContext_186)->args_0 = args_55;
    (&kernelContext_186)->info_0 = info_55;
    (&kernelContext_186)->scan_0 = scan_55;
    (&kernelContext_186)->parts_0 = parts_55;
    (&kernelContext_186)->colliders_0 = colliders_55;
    (&kernelContext_186)->collider_info_0 = collider_info_55;
    (&kernelContext_186)->view_chunks_0 = view_chunks_55;
    (&kernelContext_186)->view_0 = view_55;
    (&kernelContext_186)->objects_0 = objects_55;
    (&kernelContext_186)->shot_bodies_0 = shot_bodies_55;
    (&kernelContext_186)->lines_0 = lines_55;
    (&kernelContext_186)->geometry_0 = geometry_55;
    (&kernelContext_186)->shots_0 = shots_55;
    (&kernelContext_186)->lp_0 = lp_55;
    (&kernelContext_186)->ext_0 = ext_58;
    (&kernelContext_186)->engine_contacts_0 = engine_contacts_55;
    (&kernelContext_186)->crush_0 = crush_55;
    (&kernelContext_186)->crush_rw_0 = crush_rw_55;
    (&kernelContext_186)->crush_tab_0 = crush_tab_55;
    (&kernelContext_186)->sw_0 = sw_55;
    threadgroup array<uint, int(1024)> g_scan_55;
    (&kernelContext_186)->g_scan_0 = &g_scan_55;
    threadgroup array<float, int(64)> g_il_best_55;
    (&kernelContext_186)->g_il_best_0 = &g_il_best_55;
    threadgroup array<float, int(256)> g_gi_x_55;
    (&kernelContext_186)->g_gi_x_0 = &g_gi_x_55;
    threadgroup array<float, int(256)> g_gi_m_55;
    (&kernelContext_186)->g_gi_m_0 = &g_gi_m_55;
    threadgroup array<uint, int(1280)> g_gi_lo_55;
    (&kernelContext_186)->g_gi_lo_0 = &g_gi_lo_55;
    threadgroup array<uint, int(1280)> g_gi_hi_55;
    (&kernelContext_186)->g_gi_hi_0 = &g_gi_hi_55;
    if((params_55->shot_count_0) > 0U)
    {
        il_carry_1(id_51.x, &kernelContext_186);
    }
    return;
}

[[kernel]] void fr_il_breaks(uint3 id_52 [[thread_position_in_grid]], FractureParams_0 constant* params_56 [[buffer(0)]], atomic<uint> device* atom_56 [[buffer(5)]], uint device* work_56 [[buffer(4)]], uint device* sort_56 [[buffer(11)]], packed_float4 device* loads_56 [[buffer(12)]], packed_float4 device* frames_56 [[buffer(6)]], packed_float4 device* bodies_56 [[buffer(7)]], packed_float4 device* chunks_56 [[buffer(1)]], Record_natural_0 device* manifolds_56 [[buffer(10)]], packed_uint4 device* bonds_56 [[buffer(2)]], uint device* args_56 [[buffer(13)]], uint device* info_56 [[buffer(15)]], ScanParams_0 constant* scan_56 [[buffer(14)]], packed_float4 device* parts_56 [[buffer(3)]], packed_float4 device* colliders_56 [[buffer(8)]], packed_uint4 device* collider_info_56 [[buffer(9)]], packed_float4 device* view_chunks_56 [[buffer(17)]], ViewParams_0 constant* view_56 [[buffer(16)]], packed_float4 device* objects_56 [[buffer(18)]], uint device* shot_bodies_56 [[buffer(20)]], float device* lines_56 [[buffer(19)]], packed_float4 device* geometry_56 [[buffer(21)]], packed_float4 device* shots_56 [[buffer(22)]], packed_float4 device* lp_56 [[buffer(24)]], packed_float4 device* ext_59 [[buffer(23)]], packed_float4 device* engine_contacts_56 [[buffer(25)]], CrushParams_0 constant* crush_56 [[buffer(28)]], packed_float4 device* crush_rw_56 [[buffer(27)]], packed_float4 device* crush_tab_56 [[buffer(26)]], packed_float4 device* sw_56 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_187;
    (&kernelContext_187)->params_0 = params_56;
    (&kernelContext_187)->atom_0 = atom_56;
    (&kernelContext_187)->work_0 = work_56;
    (&kernelContext_187)->sort_0 = sort_56;
    (&kernelContext_187)->loads_0 = loads_56;
    (&kernelContext_187)->frames_0 = frames_56;
    (&kernelContext_187)->bodies_0 = bodies_56;
    (&kernelContext_187)->chunks_0 = chunks_56;
    (&kernelContext_187)->manifolds_0 = manifolds_56;
    (&kernelContext_187)->bonds_0 = bonds_56;
    (&kernelContext_187)->args_0 = args_56;
    (&kernelContext_187)->info_0 = info_56;
    (&kernelContext_187)->scan_0 = scan_56;
    (&kernelContext_187)->parts_0 = parts_56;
    (&kernelContext_187)->colliders_0 = colliders_56;
    (&kernelContext_187)->collider_info_0 = collider_info_56;
    (&kernelContext_187)->view_chunks_0 = view_chunks_56;
    (&kernelContext_187)->view_0 = view_56;
    (&kernelContext_187)->objects_0 = objects_56;
    (&kernelContext_187)->shot_bodies_0 = shot_bodies_56;
    (&kernelContext_187)->lines_0 = lines_56;
    (&kernelContext_187)->geometry_0 = geometry_56;
    (&kernelContext_187)->shots_0 = shots_56;
    (&kernelContext_187)->lp_0 = lp_56;
    (&kernelContext_187)->ext_0 = ext_59;
    (&kernelContext_187)->engine_contacts_0 = engine_contacts_56;
    (&kernelContext_187)->crush_0 = crush_56;
    (&kernelContext_187)->crush_rw_0 = crush_rw_56;
    (&kernelContext_187)->crush_tab_0 = crush_tab_56;
    (&kernelContext_187)->sw_0 = sw_56;
    threadgroup array<uint, int(1024)> g_scan_56;
    (&kernelContext_187)->g_scan_0 = &g_scan_56;
    threadgroup array<float, int(64)> g_il_best_56;
    (&kernelContext_187)->g_il_best_0 = &g_il_best_56;
    threadgroup array<float, int(256)> g_gi_x_56;
    (&kernelContext_187)->g_gi_x_0 = &g_gi_x_56;
    threadgroup array<float, int(256)> g_gi_m_56;
    (&kernelContext_187)->g_gi_m_0 = &g_gi_m_56;
    threadgroup array<uint, int(1280)> g_gi_lo_56;
    (&kernelContext_187)->g_gi_lo_0 = &g_gi_lo_56;
    threadgroup array<uint, int(1280)> g_gi_hi_56;
    (&kernelContext_187)->g_gi_hi_0 = &g_gi_hi_56;
    if((params_56->shot_count_0) > 0U)
    {
        il_breaks_1(id_52.x, &kernelContext_187);
    }
    return;
}

[[kernel]] void fr_csl_begin(uint3 id_53 [[thread_position_in_grid]], FractureParams_0 constant* params_57 [[buffer(0)]], atomic<uint> device* atom_57 [[buffer(5)]], uint device* work_57 [[buffer(4)]], uint device* sort_57 [[buffer(11)]], packed_float4 device* loads_57 [[buffer(12)]], packed_float4 device* frames_57 [[buffer(6)]], packed_float4 device* bodies_57 [[buffer(7)]], packed_float4 device* chunks_57 [[buffer(1)]], Record_natural_0 device* manifolds_57 [[buffer(10)]], packed_uint4 device* bonds_57 [[buffer(2)]], uint device* args_57 [[buffer(13)]], uint device* info_57 [[buffer(15)]], ScanParams_0 constant* scan_57 [[buffer(14)]], packed_float4 device* parts_57 [[buffer(3)]], packed_float4 device* colliders_57 [[buffer(8)]], packed_uint4 device* collider_info_57 [[buffer(9)]], packed_float4 device* view_chunks_57 [[buffer(17)]], ViewParams_0 constant* view_57 [[buffer(16)]], packed_float4 device* objects_57 [[buffer(18)]], uint device* shot_bodies_57 [[buffer(20)]], float device* lines_57 [[buffer(19)]], packed_float4 device* geometry_57 [[buffer(21)]], packed_float4 device* shots_57 [[buffer(22)]], packed_float4 device* lp_57 [[buffer(24)]], packed_float4 device* ext_60 [[buffer(23)]], packed_float4 device* engine_contacts_57 [[buffer(25)]], CrushParams_0 constant* crush_57 [[buffer(28)]], packed_float4 device* crush_rw_57 [[buffer(27)]], packed_float4 device* crush_tab_57 [[buffer(26)]], packed_float4 device* sw_57 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_188;
    (&kernelContext_188)->params_0 = params_57;
    (&kernelContext_188)->atom_0 = atom_57;
    (&kernelContext_188)->work_0 = work_57;
    (&kernelContext_188)->sort_0 = sort_57;
    (&kernelContext_188)->loads_0 = loads_57;
    (&kernelContext_188)->frames_0 = frames_57;
    (&kernelContext_188)->bodies_0 = bodies_57;
    (&kernelContext_188)->chunks_0 = chunks_57;
    (&kernelContext_188)->manifolds_0 = manifolds_57;
    (&kernelContext_188)->bonds_0 = bonds_57;
    (&kernelContext_188)->args_0 = args_57;
    (&kernelContext_188)->info_0 = info_57;
    (&kernelContext_188)->scan_0 = scan_57;
    (&kernelContext_188)->parts_0 = parts_57;
    (&kernelContext_188)->colliders_0 = colliders_57;
    (&kernelContext_188)->collider_info_0 = collider_info_57;
    (&kernelContext_188)->view_chunks_0 = view_chunks_57;
    (&kernelContext_188)->view_0 = view_57;
    (&kernelContext_188)->objects_0 = objects_57;
    (&kernelContext_188)->shot_bodies_0 = shot_bodies_57;
    (&kernelContext_188)->lines_0 = lines_57;
    (&kernelContext_188)->geometry_0 = geometry_57;
    (&kernelContext_188)->shots_0 = shots_57;
    (&kernelContext_188)->lp_0 = lp_57;
    (&kernelContext_188)->ext_0 = ext_60;
    (&kernelContext_188)->engine_contacts_0 = engine_contacts_57;
    (&kernelContext_188)->crush_0 = crush_57;
    (&kernelContext_188)->crush_rw_0 = crush_rw_57;
    (&kernelContext_188)->crush_tab_0 = crush_tab_57;
    (&kernelContext_188)->sw_0 = sw_57;
    threadgroup array<uint, int(1024)> g_scan_57;
    (&kernelContext_188)->g_scan_0 = &g_scan_57;
    threadgroup array<float, int(64)> g_il_best_57;
    (&kernelContext_188)->g_il_best_0 = &g_il_best_57;
    threadgroup array<float, int(256)> g_gi_x_57;
    (&kernelContext_188)->g_gi_x_0 = &g_gi_x_57;
    threadgroup array<float, int(256)> g_gi_m_57;
    (&kernelContext_188)->g_gi_m_0 = &g_gi_m_57;
    threadgroup array<uint, int(1280)> g_gi_lo_57;
    (&kernelContext_188)->g_gi_lo_0 = &g_gi_lo_57;
    threadgroup array<uint, int(1280)> g_gi_hi_57;
    (&kernelContext_188)->g_gi_hi_0 = &g_gi_hi_57;
    il_begin_0(id_53.x, &kernelContext_188);
    return;
}

[[kernel]] void fr_csl_tube_count(uint3 id_54 [[thread_position_in_grid]], FractureParams_0 constant* params_58 [[buffer(0)]], atomic<uint> device* atom_58 [[buffer(5)]], uint device* work_58 [[buffer(4)]], uint device* sort_58 [[buffer(11)]], packed_float4 device* loads_58 [[buffer(12)]], packed_float4 device* frames_58 [[buffer(6)]], packed_float4 device* bodies_58 [[buffer(7)]], packed_float4 device* chunks_58 [[buffer(1)]], Record_natural_0 device* manifolds_58 [[buffer(10)]], packed_uint4 device* bonds_58 [[buffer(2)]], uint device* args_58 [[buffer(13)]], uint device* info_58 [[buffer(15)]], ScanParams_0 constant* scan_58 [[buffer(14)]], packed_float4 device* parts_58 [[buffer(3)]], packed_float4 device* colliders_58 [[buffer(8)]], packed_uint4 device* collider_info_58 [[buffer(9)]], packed_float4 device* view_chunks_58 [[buffer(17)]], ViewParams_0 constant* view_58 [[buffer(16)]], packed_float4 device* objects_58 [[buffer(18)]], uint device* shot_bodies_58 [[buffer(20)]], float device* lines_58 [[buffer(19)]], packed_float4 device* geometry_58 [[buffer(21)]], packed_float4 device* shots_58 [[buffer(22)]], packed_float4 device* lp_58 [[buffer(24)]], packed_float4 device* ext_61 [[buffer(23)]], packed_float4 device* engine_contacts_58 [[buffer(25)]], CrushParams_0 constant* crush_58 [[buffer(28)]], packed_float4 device* crush_rw_58 [[buffer(27)]], packed_float4 device* crush_tab_58 [[buffer(26)]], packed_float4 device* sw_58 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_189;
    (&kernelContext_189)->params_0 = params_58;
    (&kernelContext_189)->atom_0 = atom_58;
    (&kernelContext_189)->work_0 = work_58;
    (&kernelContext_189)->sort_0 = sort_58;
    (&kernelContext_189)->loads_0 = loads_58;
    (&kernelContext_189)->frames_0 = frames_58;
    (&kernelContext_189)->bodies_0 = bodies_58;
    (&kernelContext_189)->chunks_0 = chunks_58;
    (&kernelContext_189)->manifolds_0 = manifolds_58;
    (&kernelContext_189)->bonds_0 = bonds_58;
    (&kernelContext_189)->args_0 = args_58;
    (&kernelContext_189)->info_0 = info_58;
    (&kernelContext_189)->scan_0 = scan_58;
    (&kernelContext_189)->parts_0 = parts_58;
    (&kernelContext_189)->colliders_0 = colliders_58;
    (&kernelContext_189)->collider_info_0 = collider_info_58;
    (&kernelContext_189)->view_chunks_0 = view_chunks_58;
    (&kernelContext_189)->view_0 = view_58;
    (&kernelContext_189)->objects_0 = objects_58;
    (&kernelContext_189)->shot_bodies_0 = shot_bodies_58;
    (&kernelContext_189)->lines_0 = lines_58;
    (&kernelContext_189)->geometry_0 = geometry_58;
    (&kernelContext_189)->shots_0 = shots_58;
    (&kernelContext_189)->lp_0 = lp_58;
    (&kernelContext_189)->ext_0 = ext_61;
    (&kernelContext_189)->engine_contacts_0 = engine_contacts_58;
    (&kernelContext_189)->crush_0 = crush_58;
    (&kernelContext_189)->crush_rw_0 = crush_rw_58;
    (&kernelContext_189)->crush_tab_0 = crush_tab_58;
    (&kernelContext_189)->sw_0 = sw_58;
    threadgroup array<uint, int(1024)> g_scan_58;
    (&kernelContext_189)->g_scan_0 = &g_scan_58;
    threadgroup array<float, int(64)> g_il_best_58;
    (&kernelContext_189)->g_il_best_0 = &g_il_best_58;
    threadgroup array<float, int(256)> g_gi_x_58;
    (&kernelContext_189)->g_gi_x_0 = &g_gi_x_58;
    threadgroup array<float, int(256)> g_gi_m_58;
    (&kernelContext_189)->g_gi_m_0 = &g_gi_m_58;
    threadgroup array<uint, int(1280)> g_gi_lo_58;
    (&kernelContext_189)->g_gi_lo_0 = &g_gi_lo_58;
    threadgroup array<uint, int(1280)> g_gi_hi_58;
    (&kernelContext_189)->g_gi_hi_0 = &g_gi_hi_58;
    il_tube_count_0(id_54.x, &kernelContext_189);
    return;
}

[[kernel]] void fr_csl_tube_base(uint3 id_55 [[thread_position_in_grid]], FractureParams_0 constant* params_59 [[buffer(0)]], atomic<uint> device* atom_59 [[buffer(5)]], uint device* work_59 [[buffer(4)]], uint device* sort_59 [[buffer(11)]], packed_float4 device* loads_59 [[buffer(12)]], packed_float4 device* frames_59 [[buffer(6)]], packed_float4 device* bodies_59 [[buffer(7)]], packed_float4 device* chunks_59 [[buffer(1)]], Record_natural_0 device* manifolds_59 [[buffer(10)]], packed_uint4 device* bonds_59 [[buffer(2)]], uint device* args_59 [[buffer(13)]], uint device* info_59 [[buffer(15)]], ScanParams_0 constant* scan_59 [[buffer(14)]], packed_float4 device* parts_59 [[buffer(3)]], packed_float4 device* colliders_59 [[buffer(8)]], packed_uint4 device* collider_info_59 [[buffer(9)]], packed_float4 device* view_chunks_59 [[buffer(17)]], ViewParams_0 constant* view_59 [[buffer(16)]], packed_float4 device* objects_59 [[buffer(18)]], uint device* shot_bodies_59 [[buffer(20)]], float device* lines_59 [[buffer(19)]], packed_float4 device* geometry_59 [[buffer(21)]], packed_float4 device* shots_59 [[buffer(22)]], packed_float4 device* lp_59 [[buffer(24)]], packed_float4 device* ext_62 [[buffer(23)]], packed_float4 device* engine_contacts_59 [[buffer(25)]], CrushParams_0 constant* crush_59 [[buffer(28)]], packed_float4 device* crush_rw_59 [[buffer(27)]], packed_float4 device* crush_tab_59 [[buffer(26)]], packed_float4 device* sw_59 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_190;
    (&kernelContext_190)->params_0 = params_59;
    (&kernelContext_190)->atom_0 = atom_59;
    (&kernelContext_190)->work_0 = work_59;
    (&kernelContext_190)->sort_0 = sort_59;
    (&kernelContext_190)->loads_0 = loads_59;
    (&kernelContext_190)->frames_0 = frames_59;
    (&kernelContext_190)->bodies_0 = bodies_59;
    (&kernelContext_190)->chunks_0 = chunks_59;
    (&kernelContext_190)->manifolds_0 = manifolds_59;
    (&kernelContext_190)->bonds_0 = bonds_59;
    (&kernelContext_190)->args_0 = args_59;
    (&kernelContext_190)->info_0 = info_59;
    (&kernelContext_190)->scan_0 = scan_59;
    (&kernelContext_190)->parts_0 = parts_59;
    (&kernelContext_190)->colliders_0 = colliders_59;
    (&kernelContext_190)->collider_info_0 = collider_info_59;
    (&kernelContext_190)->view_chunks_0 = view_chunks_59;
    (&kernelContext_190)->view_0 = view_59;
    (&kernelContext_190)->objects_0 = objects_59;
    (&kernelContext_190)->shot_bodies_0 = shot_bodies_59;
    (&kernelContext_190)->lines_0 = lines_59;
    (&kernelContext_190)->geometry_0 = geometry_59;
    (&kernelContext_190)->shots_0 = shots_59;
    (&kernelContext_190)->lp_0 = lp_59;
    (&kernelContext_190)->ext_0 = ext_62;
    (&kernelContext_190)->engine_contacts_0 = engine_contacts_59;
    (&kernelContext_190)->crush_0 = crush_59;
    (&kernelContext_190)->crush_rw_0 = crush_rw_59;
    (&kernelContext_190)->crush_tab_0 = crush_tab_59;
    (&kernelContext_190)->sw_0 = sw_59;
    threadgroup array<uint, int(1024)> g_scan_59;
    (&kernelContext_190)->g_scan_0 = &g_scan_59;
    threadgroup array<float, int(64)> g_il_best_59;
    (&kernelContext_190)->g_il_best_0 = &g_il_best_59;
    threadgroup array<float, int(256)> g_gi_x_59;
    (&kernelContext_190)->g_gi_x_0 = &g_gi_x_59;
    threadgroup array<float, int(256)> g_gi_m_59;
    (&kernelContext_190)->g_gi_m_0 = &g_gi_m_59;
    threadgroup array<uint, int(1280)> g_gi_lo_59;
    (&kernelContext_190)->g_gi_lo_0 = &g_gi_lo_59;
    threadgroup array<uint, int(1280)> g_gi_hi_59;
    (&kernelContext_190)->g_gi_hi_0 = &g_gi_hi_59;
    il_tube_base_0(id_55.x, &kernelContext_190);
    return;
}

[[kernel]] void fr_csl_tube_collect(uint3 id_56 [[thread_position_in_grid]], FractureParams_0 constant* params_60 [[buffer(0)]], atomic<uint> device* atom_60 [[buffer(5)]], uint device* work_60 [[buffer(4)]], uint device* sort_60 [[buffer(11)]], packed_float4 device* loads_60 [[buffer(12)]], packed_float4 device* frames_60 [[buffer(6)]], packed_float4 device* bodies_60 [[buffer(7)]], packed_float4 device* chunks_60 [[buffer(1)]], Record_natural_0 device* manifolds_60 [[buffer(10)]], packed_uint4 device* bonds_60 [[buffer(2)]], uint device* args_60 [[buffer(13)]], uint device* info_60 [[buffer(15)]], ScanParams_0 constant* scan_60 [[buffer(14)]], packed_float4 device* parts_60 [[buffer(3)]], packed_float4 device* colliders_60 [[buffer(8)]], packed_uint4 device* collider_info_60 [[buffer(9)]], packed_float4 device* view_chunks_60 [[buffer(17)]], ViewParams_0 constant* view_60 [[buffer(16)]], packed_float4 device* objects_60 [[buffer(18)]], uint device* shot_bodies_60 [[buffer(20)]], float device* lines_60 [[buffer(19)]], packed_float4 device* geometry_60 [[buffer(21)]], packed_float4 device* shots_60 [[buffer(22)]], packed_float4 device* lp_60 [[buffer(24)]], packed_float4 device* ext_63 [[buffer(23)]], packed_float4 device* engine_contacts_60 [[buffer(25)]], CrushParams_0 constant* crush_60 [[buffer(28)]], packed_float4 device* crush_rw_60 [[buffer(27)]], packed_float4 device* crush_tab_60 [[buffer(26)]], packed_float4 device* sw_60 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_191;
    (&kernelContext_191)->params_0 = params_60;
    (&kernelContext_191)->atom_0 = atom_60;
    (&kernelContext_191)->work_0 = work_60;
    (&kernelContext_191)->sort_0 = sort_60;
    (&kernelContext_191)->loads_0 = loads_60;
    (&kernelContext_191)->frames_0 = frames_60;
    (&kernelContext_191)->bodies_0 = bodies_60;
    (&kernelContext_191)->chunks_0 = chunks_60;
    (&kernelContext_191)->manifolds_0 = manifolds_60;
    (&kernelContext_191)->bonds_0 = bonds_60;
    (&kernelContext_191)->args_0 = args_60;
    (&kernelContext_191)->info_0 = info_60;
    (&kernelContext_191)->scan_0 = scan_60;
    (&kernelContext_191)->parts_0 = parts_60;
    (&kernelContext_191)->colliders_0 = colliders_60;
    (&kernelContext_191)->collider_info_0 = collider_info_60;
    (&kernelContext_191)->view_chunks_0 = view_chunks_60;
    (&kernelContext_191)->view_0 = view_60;
    (&kernelContext_191)->objects_0 = objects_60;
    (&kernelContext_191)->shot_bodies_0 = shot_bodies_60;
    (&kernelContext_191)->lines_0 = lines_60;
    (&kernelContext_191)->geometry_0 = geometry_60;
    (&kernelContext_191)->shots_0 = shots_60;
    (&kernelContext_191)->lp_0 = lp_60;
    (&kernelContext_191)->ext_0 = ext_63;
    (&kernelContext_191)->engine_contacts_0 = engine_contacts_60;
    (&kernelContext_191)->crush_0 = crush_60;
    (&kernelContext_191)->crush_rw_0 = crush_rw_60;
    (&kernelContext_191)->crush_tab_0 = crush_tab_60;
    (&kernelContext_191)->sw_0 = sw_60;
    threadgroup array<uint, int(1024)> g_scan_60;
    (&kernelContext_191)->g_scan_0 = &g_scan_60;
    threadgroup array<float, int(64)> g_il_best_60;
    (&kernelContext_191)->g_il_best_0 = &g_il_best_60;
    threadgroup array<float, int(256)> g_gi_x_60;
    (&kernelContext_191)->g_gi_x_0 = &g_gi_x_60;
    threadgroup array<float, int(256)> g_gi_m_60;
    (&kernelContext_191)->g_gi_m_0 = &g_gi_m_60;
    threadgroup array<uint, int(1280)> g_gi_lo_60;
    (&kernelContext_191)->g_gi_lo_0 = &g_gi_lo_60;
    threadgroup array<uint, int(1280)> g_gi_hi_60;
    (&kernelContext_191)->g_gi_hi_0 = &g_gi_hi_60;
    il_tube_collect_0(id_56.x, &kernelContext_191);
    return;
}

[[kernel]] void fr_csl_run(uint3 group_2 [[threadgroup_position_in_grid]], uint3 thread_5 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_61 [[buffer(0)]], atomic<uint> device* atom_61 [[buffer(5)]], uint device* work_61 [[buffer(4)]], uint device* sort_61 [[buffer(11)]], packed_float4 device* loads_61 [[buffer(12)]], packed_float4 device* frames_61 [[buffer(6)]], packed_float4 device* bodies_61 [[buffer(7)]], packed_float4 device* chunks_61 [[buffer(1)]], Record_natural_0 device* manifolds_61 [[buffer(10)]], packed_uint4 device* bonds_61 [[buffer(2)]], uint device* args_61 [[buffer(13)]], uint device* info_61 [[buffer(15)]], ScanParams_0 constant* scan_61 [[buffer(14)]], packed_float4 device* parts_61 [[buffer(3)]], packed_float4 device* colliders_61 [[buffer(8)]], packed_uint4 device* collider_info_61 [[buffer(9)]], packed_float4 device* view_chunks_61 [[buffer(17)]], ViewParams_0 constant* view_61 [[buffer(16)]], packed_float4 device* objects_61 [[buffer(18)]], uint device* shot_bodies_61 [[buffer(20)]], float device* lines_61 [[buffer(19)]], packed_float4 device* geometry_61 [[buffer(21)]], packed_float4 device* shots_61 [[buffer(22)]], packed_float4 device* lp_61 [[buffer(24)]], packed_float4 device* ext_64 [[buffer(23)]], packed_float4 device* engine_contacts_61 [[buffer(25)]], CrushParams_0 constant* crush_61 [[buffer(28)]], packed_float4 device* crush_rw_61 [[buffer(27)]], packed_float4 device* crush_tab_61 [[buffer(26)]], packed_float4 device* sw_61 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_192;
    (&kernelContext_192)->params_0 = params_61;
    (&kernelContext_192)->atom_0 = atom_61;
    (&kernelContext_192)->work_0 = work_61;
    (&kernelContext_192)->sort_0 = sort_61;
    (&kernelContext_192)->loads_0 = loads_61;
    (&kernelContext_192)->frames_0 = frames_61;
    (&kernelContext_192)->bodies_0 = bodies_61;
    (&kernelContext_192)->chunks_0 = chunks_61;
    (&kernelContext_192)->manifolds_0 = manifolds_61;
    (&kernelContext_192)->bonds_0 = bonds_61;
    (&kernelContext_192)->args_0 = args_61;
    (&kernelContext_192)->info_0 = info_61;
    (&kernelContext_192)->scan_0 = scan_61;
    (&kernelContext_192)->parts_0 = parts_61;
    (&kernelContext_192)->colliders_0 = colliders_61;
    (&kernelContext_192)->collider_info_0 = collider_info_61;
    (&kernelContext_192)->view_chunks_0 = view_chunks_61;
    (&kernelContext_192)->view_0 = view_61;
    (&kernelContext_192)->objects_0 = objects_61;
    (&kernelContext_192)->shot_bodies_0 = shot_bodies_61;
    (&kernelContext_192)->lines_0 = lines_61;
    (&kernelContext_192)->geometry_0 = geometry_61;
    (&kernelContext_192)->shots_0 = shots_61;
    (&kernelContext_192)->lp_0 = lp_61;
    (&kernelContext_192)->ext_0 = ext_64;
    (&kernelContext_192)->engine_contacts_0 = engine_contacts_61;
    (&kernelContext_192)->crush_0 = crush_61;
    (&kernelContext_192)->crush_rw_0 = crush_rw_61;
    (&kernelContext_192)->crush_tab_0 = crush_tab_61;
    (&kernelContext_192)->sw_0 = sw_61;
    threadgroup array<uint, int(1024)> g_scan_61;
    (&kernelContext_192)->g_scan_0 = &g_scan_61;
    threadgroup array<float, int(64)> g_il_best_61;
    (&kernelContext_192)->g_il_best_0 = &g_il_best_61;
    threadgroup array<float, int(256)> g_gi_x_61;
    (&kernelContext_192)->g_gi_x_0 = &g_gi_x_61;
    threadgroup array<float, int(256)> g_gi_m_61;
    (&kernelContext_192)->g_gi_m_0 = &g_gi_m_61;
    threadgroup array<uint, int(1280)> g_gi_lo_61;
    (&kernelContext_192)->g_gi_lo_0 = &g_gi_lo_61;
    threadgroup array<uint, int(1280)> g_gi_hi_61;
    (&kernelContext_192)->g_gi_hi_0 = &g_gi_hi_61;
    uint _S1364 = w_cs_bodies_0(&kernelContext_192);
    il_run_0(*((&kernelContext_192)->work_0+(_S1364 + group_2.x)), thread_5.x, &kernelContext_192);
    return;
}

[[kernel]] void fr_csl_strike(uint3 id_57 [[thread_position_in_grid]], FractureParams_0 constant* params_62 [[buffer(0)]], atomic<uint> device* atom_62 [[buffer(5)]], uint device* work_62 [[buffer(4)]], uint device* sort_62 [[buffer(11)]], packed_float4 device* loads_62 [[buffer(12)]], packed_float4 device* frames_62 [[buffer(6)]], packed_float4 device* bodies_62 [[buffer(7)]], packed_float4 device* chunks_62 [[buffer(1)]], Record_natural_0 device* manifolds_62 [[buffer(10)]], packed_uint4 device* bonds_62 [[buffer(2)]], uint device* args_62 [[buffer(13)]], uint device* info_62 [[buffer(15)]], ScanParams_0 constant* scan_62 [[buffer(14)]], packed_float4 device* parts_62 [[buffer(3)]], packed_float4 device* colliders_62 [[buffer(8)]], packed_uint4 device* collider_info_62 [[buffer(9)]], packed_float4 device* view_chunks_62 [[buffer(17)]], ViewParams_0 constant* view_62 [[buffer(16)]], packed_float4 device* objects_62 [[buffer(18)]], uint device* shot_bodies_62 [[buffer(20)]], float device* lines_62 [[buffer(19)]], packed_float4 device* geometry_62 [[buffer(21)]], packed_float4 device* shots_62 [[buffer(22)]], packed_float4 device* lp_62 [[buffer(24)]], packed_float4 device* ext_65 [[buffer(23)]], packed_float4 device* engine_contacts_62 [[buffer(25)]], CrushParams_0 constant* crush_62 [[buffer(28)]], packed_float4 device* crush_rw_62 [[buffer(27)]], packed_float4 device* crush_tab_62 [[buffer(26)]], packed_float4 device* sw_62 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_193;
    (&kernelContext_193)->params_0 = params_62;
    (&kernelContext_193)->atom_0 = atom_62;
    (&kernelContext_193)->work_0 = work_62;
    (&kernelContext_193)->sort_0 = sort_62;
    (&kernelContext_193)->loads_0 = loads_62;
    (&kernelContext_193)->frames_0 = frames_62;
    (&kernelContext_193)->bodies_0 = bodies_62;
    (&kernelContext_193)->chunks_0 = chunks_62;
    (&kernelContext_193)->manifolds_0 = manifolds_62;
    (&kernelContext_193)->bonds_0 = bonds_62;
    (&kernelContext_193)->args_0 = args_62;
    (&kernelContext_193)->info_0 = info_62;
    (&kernelContext_193)->scan_0 = scan_62;
    (&kernelContext_193)->parts_0 = parts_62;
    (&kernelContext_193)->colliders_0 = colliders_62;
    (&kernelContext_193)->collider_info_0 = collider_info_62;
    (&kernelContext_193)->view_chunks_0 = view_chunks_62;
    (&kernelContext_193)->view_0 = view_62;
    (&kernelContext_193)->objects_0 = objects_62;
    (&kernelContext_193)->shot_bodies_0 = shot_bodies_62;
    (&kernelContext_193)->lines_0 = lines_62;
    (&kernelContext_193)->geometry_0 = geometry_62;
    (&kernelContext_193)->shots_0 = shots_62;
    (&kernelContext_193)->lp_0 = lp_62;
    (&kernelContext_193)->ext_0 = ext_65;
    (&kernelContext_193)->engine_contacts_0 = engine_contacts_62;
    (&kernelContext_193)->crush_0 = crush_62;
    (&kernelContext_193)->crush_rw_0 = crush_rw_62;
    (&kernelContext_193)->crush_tab_0 = crush_tab_62;
    (&kernelContext_193)->sw_0 = sw_62;
    threadgroup array<uint, int(1024)> g_scan_62;
    (&kernelContext_193)->g_scan_0 = &g_scan_62;
    threadgroup array<float, int(64)> g_il_best_62;
    (&kernelContext_193)->g_il_best_0 = &g_il_best_62;
    threadgroup array<float, int(256)> g_gi_x_62;
    (&kernelContext_193)->g_gi_x_0 = &g_gi_x_62;
    threadgroup array<float, int(256)> g_gi_m_62;
    (&kernelContext_193)->g_gi_m_0 = &g_gi_m_62;
    threadgroup array<uint, int(1280)> g_gi_lo_62;
    (&kernelContext_193)->g_gi_lo_0 = &g_gi_lo_62;
    threadgroup array<uint, int(1280)> g_gi_hi_62;
    (&kernelContext_193)->g_gi_hi_0 = &g_gi_hi_62;
    il_strike_0(id_57.x, &kernelContext_193);
    return;
}

[[kernel]] void fr_csl_mark(uint3 id_58 [[thread_position_in_grid]], FractureParams_0 constant* params_63 [[buffer(0)]], atomic<uint> device* atom_63 [[buffer(5)]], uint device* work_63 [[buffer(4)]], uint device* sort_63 [[buffer(11)]], packed_float4 device* loads_63 [[buffer(12)]], packed_float4 device* frames_63 [[buffer(6)]], packed_float4 device* bodies_63 [[buffer(7)]], packed_float4 device* chunks_63 [[buffer(1)]], Record_natural_0 device* manifolds_63 [[buffer(10)]], packed_uint4 device* bonds_63 [[buffer(2)]], uint device* args_63 [[buffer(13)]], uint device* info_63 [[buffer(15)]], ScanParams_0 constant* scan_63 [[buffer(14)]], packed_float4 device* parts_63 [[buffer(3)]], packed_float4 device* colliders_63 [[buffer(8)]], packed_uint4 device* collider_info_63 [[buffer(9)]], packed_float4 device* view_chunks_63 [[buffer(17)]], ViewParams_0 constant* view_63 [[buffer(16)]], packed_float4 device* objects_63 [[buffer(18)]], uint device* shot_bodies_63 [[buffer(20)]], float device* lines_63 [[buffer(19)]], packed_float4 device* geometry_63 [[buffer(21)]], packed_float4 device* shots_63 [[buffer(22)]], packed_float4 device* lp_63 [[buffer(24)]], packed_float4 device* ext_66 [[buffer(23)]], packed_float4 device* engine_contacts_63 [[buffer(25)]], CrushParams_0 constant* crush_63 [[buffer(28)]], packed_float4 device* crush_rw_63 [[buffer(27)]], packed_float4 device* crush_tab_63 [[buffer(26)]], packed_float4 device* sw_63 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_194;
    (&kernelContext_194)->params_0 = params_63;
    (&kernelContext_194)->atom_0 = atom_63;
    (&kernelContext_194)->work_0 = work_63;
    (&kernelContext_194)->sort_0 = sort_63;
    (&kernelContext_194)->loads_0 = loads_63;
    (&kernelContext_194)->frames_0 = frames_63;
    (&kernelContext_194)->bodies_0 = bodies_63;
    (&kernelContext_194)->chunks_0 = chunks_63;
    (&kernelContext_194)->manifolds_0 = manifolds_63;
    (&kernelContext_194)->bonds_0 = bonds_63;
    (&kernelContext_194)->args_0 = args_63;
    (&kernelContext_194)->info_0 = info_63;
    (&kernelContext_194)->scan_0 = scan_63;
    (&kernelContext_194)->parts_0 = parts_63;
    (&kernelContext_194)->colliders_0 = colliders_63;
    (&kernelContext_194)->collider_info_0 = collider_info_63;
    (&kernelContext_194)->view_chunks_0 = view_chunks_63;
    (&kernelContext_194)->view_0 = view_63;
    (&kernelContext_194)->objects_0 = objects_63;
    (&kernelContext_194)->shot_bodies_0 = shot_bodies_63;
    (&kernelContext_194)->lines_0 = lines_63;
    (&kernelContext_194)->geometry_0 = geometry_63;
    (&kernelContext_194)->shots_0 = shots_63;
    (&kernelContext_194)->lp_0 = lp_63;
    (&kernelContext_194)->ext_0 = ext_66;
    (&kernelContext_194)->engine_contacts_0 = engine_contacts_63;
    (&kernelContext_194)->crush_0 = crush_63;
    (&kernelContext_194)->crush_rw_0 = crush_rw_63;
    (&kernelContext_194)->crush_tab_0 = crush_tab_63;
    (&kernelContext_194)->sw_0 = sw_63;
    threadgroup array<uint, int(1024)> g_scan_63;
    (&kernelContext_194)->g_scan_0 = &g_scan_63;
    threadgroup array<float, int(64)> g_il_best_63;
    (&kernelContext_194)->g_il_best_0 = &g_il_best_63;
    threadgroup array<float, int(256)> g_gi_x_63;
    (&kernelContext_194)->g_gi_x_0 = &g_gi_x_63;
    threadgroup array<float, int(256)> g_gi_m_63;
    (&kernelContext_194)->g_gi_m_0 = &g_gi_m_63;
    threadgroup array<uint, int(1280)> g_gi_lo_63;
    (&kernelContext_194)->g_gi_lo_0 = &g_gi_lo_63;
    threadgroup array<uint, int(1280)> g_gi_hi_63;
    (&kernelContext_194)->g_gi_hi_0 = &g_gi_hi_63;
    il_mark_0(id_58.x, &kernelContext_194);
    return;
}

[[kernel]] void fr_csl_carry(uint3 id_59 [[thread_position_in_grid]], FractureParams_0 constant* params_64 [[buffer(0)]], atomic<uint> device* atom_64 [[buffer(5)]], uint device* work_64 [[buffer(4)]], uint device* sort_64 [[buffer(11)]], packed_float4 device* loads_64 [[buffer(12)]], packed_float4 device* frames_64 [[buffer(6)]], packed_float4 device* bodies_64 [[buffer(7)]], packed_float4 device* chunks_64 [[buffer(1)]], Record_natural_0 device* manifolds_64 [[buffer(10)]], packed_uint4 device* bonds_64 [[buffer(2)]], uint device* args_64 [[buffer(13)]], uint device* info_64 [[buffer(15)]], ScanParams_0 constant* scan_64 [[buffer(14)]], packed_float4 device* parts_64 [[buffer(3)]], packed_float4 device* colliders_64 [[buffer(8)]], packed_uint4 device* collider_info_64 [[buffer(9)]], packed_float4 device* view_chunks_64 [[buffer(17)]], ViewParams_0 constant* view_64 [[buffer(16)]], packed_float4 device* objects_64 [[buffer(18)]], uint device* shot_bodies_64 [[buffer(20)]], float device* lines_64 [[buffer(19)]], packed_float4 device* geometry_64 [[buffer(21)]], packed_float4 device* shots_64 [[buffer(22)]], packed_float4 device* lp_64 [[buffer(24)]], packed_float4 device* ext_67 [[buffer(23)]], packed_float4 device* engine_contacts_64 [[buffer(25)]], CrushParams_0 constant* crush_64 [[buffer(28)]], packed_float4 device* crush_rw_64 [[buffer(27)]], packed_float4 device* crush_tab_64 [[buffer(26)]], packed_float4 device* sw_64 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_195;
    (&kernelContext_195)->params_0 = params_64;
    (&kernelContext_195)->atom_0 = atom_64;
    (&kernelContext_195)->work_0 = work_64;
    (&kernelContext_195)->sort_0 = sort_64;
    (&kernelContext_195)->loads_0 = loads_64;
    (&kernelContext_195)->frames_0 = frames_64;
    (&kernelContext_195)->bodies_0 = bodies_64;
    (&kernelContext_195)->chunks_0 = chunks_64;
    (&kernelContext_195)->manifolds_0 = manifolds_64;
    (&kernelContext_195)->bonds_0 = bonds_64;
    (&kernelContext_195)->args_0 = args_64;
    (&kernelContext_195)->info_0 = info_64;
    (&kernelContext_195)->scan_0 = scan_64;
    (&kernelContext_195)->parts_0 = parts_64;
    (&kernelContext_195)->colliders_0 = colliders_64;
    (&kernelContext_195)->collider_info_0 = collider_info_64;
    (&kernelContext_195)->view_chunks_0 = view_chunks_64;
    (&kernelContext_195)->view_0 = view_64;
    (&kernelContext_195)->objects_0 = objects_64;
    (&kernelContext_195)->shot_bodies_0 = shot_bodies_64;
    (&kernelContext_195)->lines_0 = lines_64;
    (&kernelContext_195)->geometry_0 = geometry_64;
    (&kernelContext_195)->shots_0 = shots_64;
    (&kernelContext_195)->lp_0 = lp_64;
    (&kernelContext_195)->ext_0 = ext_67;
    (&kernelContext_195)->engine_contacts_0 = engine_contacts_64;
    (&kernelContext_195)->crush_0 = crush_64;
    (&kernelContext_195)->crush_rw_0 = crush_rw_64;
    (&kernelContext_195)->crush_tab_0 = crush_tab_64;
    (&kernelContext_195)->sw_0 = sw_64;
    threadgroup array<uint, int(1024)> g_scan_64;
    (&kernelContext_195)->g_scan_0 = &g_scan_64;
    threadgroup array<float, int(64)> g_il_best_64;
    (&kernelContext_195)->g_il_best_0 = &g_il_best_64;
    threadgroup array<float, int(256)> g_gi_x_64;
    (&kernelContext_195)->g_gi_x_0 = &g_gi_x_64;
    threadgroup array<float, int(256)> g_gi_m_64;
    (&kernelContext_195)->g_gi_m_0 = &g_gi_m_64;
    threadgroup array<uint, int(1280)> g_gi_lo_64;
    (&kernelContext_195)->g_gi_lo_0 = &g_gi_lo_64;
    threadgroup array<uint, int(1280)> g_gi_hi_64;
    (&kernelContext_195)->g_gi_hi_0 = &g_gi_hi_64;
    il_carry_0(id_59.x, &kernelContext_195);
    return;
}

[[kernel]] void fr_csl_breaks(uint3 id_60 [[thread_position_in_grid]], FractureParams_0 constant* params_65 [[buffer(0)]], atomic<uint> device* atom_65 [[buffer(5)]], uint device* work_65 [[buffer(4)]], uint device* sort_65 [[buffer(11)]], packed_float4 device* loads_65 [[buffer(12)]], packed_float4 device* frames_65 [[buffer(6)]], packed_float4 device* bodies_65 [[buffer(7)]], packed_float4 device* chunks_65 [[buffer(1)]], Record_natural_0 device* manifolds_65 [[buffer(10)]], packed_uint4 device* bonds_65 [[buffer(2)]], uint device* args_65 [[buffer(13)]], uint device* info_65 [[buffer(15)]], ScanParams_0 constant* scan_65 [[buffer(14)]], packed_float4 device* parts_65 [[buffer(3)]], packed_float4 device* colliders_65 [[buffer(8)]], packed_uint4 device* collider_info_65 [[buffer(9)]], packed_float4 device* view_chunks_65 [[buffer(17)]], ViewParams_0 constant* view_65 [[buffer(16)]], packed_float4 device* objects_65 [[buffer(18)]], uint device* shot_bodies_65 [[buffer(20)]], float device* lines_65 [[buffer(19)]], packed_float4 device* geometry_65 [[buffer(21)]], packed_float4 device* shots_65 [[buffer(22)]], packed_float4 device* lp_65 [[buffer(24)]], packed_float4 device* ext_68 [[buffer(23)]], packed_float4 device* engine_contacts_65 [[buffer(25)]], CrushParams_0 constant* crush_65 [[buffer(28)]], packed_float4 device* crush_rw_65 [[buffer(27)]], packed_float4 device* crush_tab_65 [[buffer(26)]], packed_float4 device* sw_65 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_196;
    (&kernelContext_196)->params_0 = params_65;
    (&kernelContext_196)->atom_0 = atom_65;
    (&kernelContext_196)->work_0 = work_65;
    (&kernelContext_196)->sort_0 = sort_65;
    (&kernelContext_196)->loads_0 = loads_65;
    (&kernelContext_196)->frames_0 = frames_65;
    (&kernelContext_196)->bodies_0 = bodies_65;
    (&kernelContext_196)->chunks_0 = chunks_65;
    (&kernelContext_196)->manifolds_0 = manifolds_65;
    (&kernelContext_196)->bonds_0 = bonds_65;
    (&kernelContext_196)->args_0 = args_65;
    (&kernelContext_196)->info_0 = info_65;
    (&kernelContext_196)->scan_0 = scan_65;
    (&kernelContext_196)->parts_0 = parts_65;
    (&kernelContext_196)->colliders_0 = colliders_65;
    (&kernelContext_196)->collider_info_0 = collider_info_65;
    (&kernelContext_196)->view_chunks_0 = view_chunks_65;
    (&kernelContext_196)->view_0 = view_65;
    (&kernelContext_196)->objects_0 = objects_65;
    (&kernelContext_196)->shot_bodies_0 = shot_bodies_65;
    (&kernelContext_196)->lines_0 = lines_65;
    (&kernelContext_196)->geometry_0 = geometry_65;
    (&kernelContext_196)->shots_0 = shots_65;
    (&kernelContext_196)->lp_0 = lp_65;
    (&kernelContext_196)->ext_0 = ext_68;
    (&kernelContext_196)->engine_contacts_0 = engine_contacts_65;
    (&kernelContext_196)->crush_0 = crush_65;
    (&kernelContext_196)->crush_rw_0 = crush_rw_65;
    (&kernelContext_196)->crush_tab_0 = crush_tab_65;
    (&kernelContext_196)->sw_0 = sw_65;
    threadgroup array<uint, int(1024)> g_scan_65;
    (&kernelContext_196)->g_scan_0 = &g_scan_65;
    threadgroup array<float, int(64)> g_il_best_65;
    (&kernelContext_196)->g_il_best_0 = &g_il_best_65;
    threadgroup array<float, int(256)> g_gi_x_65;
    (&kernelContext_196)->g_gi_x_0 = &g_gi_x_65;
    threadgroup array<float, int(256)> g_gi_m_65;
    (&kernelContext_196)->g_gi_m_0 = &g_gi_m_65;
    threadgroup array<uint, int(1280)> g_gi_lo_65;
    (&kernelContext_196)->g_gi_lo_0 = &g_gi_lo_65;
    threadgroup array<uint, int(1280)> g_gi_hi_65;
    (&kernelContext_196)->g_gi_hi_0 = &g_gi_hi_65;
    il_breaks_0(id_60.x, &kernelContext_196);
    return;
}

[[kernel]] void fr_cs_begin(uint3 id_61 [[thread_position_in_grid]], FractureParams_0 constant* params_66 [[buffer(0)]], atomic<uint> device* atom_66 [[buffer(5)]], uint device* work_66 [[buffer(4)]], uint device* sort_66 [[buffer(11)]], packed_float4 device* loads_66 [[buffer(12)]], packed_float4 device* frames_66 [[buffer(6)]], packed_float4 device* bodies_66 [[buffer(7)]], packed_float4 device* chunks_66 [[buffer(1)]], Record_natural_0 device* manifolds_66 [[buffer(10)]], packed_uint4 device* bonds_66 [[buffer(2)]], uint device* args_66 [[buffer(13)]], uint device* info_66 [[buffer(15)]], ScanParams_0 constant* scan_66 [[buffer(14)]], packed_float4 device* parts_66 [[buffer(3)]], packed_float4 device* colliders_66 [[buffer(8)]], packed_uint4 device* collider_info_66 [[buffer(9)]], packed_float4 device* view_chunks_66 [[buffer(17)]], ViewParams_0 constant* view_66 [[buffer(16)]], packed_float4 device* objects_66 [[buffer(18)]], uint device* shot_bodies_66 [[buffer(20)]], float device* lines_66 [[buffer(19)]], packed_float4 device* geometry_66 [[buffer(21)]], packed_float4 device* shots_66 [[buffer(22)]], packed_float4 device* lp_66 [[buffer(24)]], packed_float4 device* ext_69 [[buffer(23)]], packed_float4 device* engine_contacts_66 [[buffer(25)]], CrushParams_0 constant* crush_66 [[buffer(28)]], packed_float4 device* crush_rw_66 [[buffer(27)]], packed_float4 device* crush_tab_66 [[buffer(26)]], packed_float4 device* sw_66 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_197;
    (&kernelContext_197)->params_0 = params_66;
    (&kernelContext_197)->atom_0 = atom_66;
    (&kernelContext_197)->work_0 = work_66;
    (&kernelContext_197)->sort_0 = sort_66;
    (&kernelContext_197)->loads_0 = loads_66;
    (&kernelContext_197)->frames_0 = frames_66;
    (&kernelContext_197)->bodies_0 = bodies_66;
    (&kernelContext_197)->chunks_0 = chunks_66;
    (&kernelContext_197)->manifolds_0 = manifolds_66;
    (&kernelContext_197)->bonds_0 = bonds_66;
    (&kernelContext_197)->args_0 = args_66;
    (&kernelContext_197)->info_0 = info_66;
    (&kernelContext_197)->scan_0 = scan_66;
    (&kernelContext_197)->parts_0 = parts_66;
    (&kernelContext_197)->colliders_0 = colliders_66;
    (&kernelContext_197)->collider_info_0 = collider_info_66;
    (&kernelContext_197)->view_chunks_0 = view_chunks_66;
    (&kernelContext_197)->view_0 = view_66;
    (&kernelContext_197)->objects_0 = objects_66;
    (&kernelContext_197)->shot_bodies_0 = shot_bodies_66;
    (&kernelContext_197)->lines_0 = lines_66;
    (&kernelContext_197)->geometry_0 = geometry_66;
    (&kernelContext_197)->shots_0 = shots_66;
    (&kernelContext_197)->lp_0 = lp_66;
    (&kernelContext_197)->ext_0 = ext_69;
    (&kernelContext_197)->engine_contacts_0 = engine_contacts_66;
    (&kernelContext_197)->crush_0 = crush_66;
    (&kernelContext_197)->crush_rw_0 = crush_rw_66;
    (&kernelContext_197)->crush_tab_0 = crush_tab_66;
    (&kernelContext_197)->sw_0 = sw_66;
    threadgroup array<uint, int(1024)> g_scan_66;
    (&kernelContext_197)->g_scan_0 = &g_scan_66;
    threadgroup array<float, int(64)> g_il_best_66;
    (&kernelContext_197)->g_il_best_0 = &g_il_best_66;
    threadgroup array<float, int(256)> g_gi_x_66;
    (&kernelContext_197)->g_gi_x_0 = &g_gi_x_66;
    threadgroup array<float, int(256)> g_gi_m_66;
    (&kernelContext_197)->g_gi_m_0 = &g_gi_m_66;
    threadgroup array<uint, int(1280)> g_gi_lo_66;
    (&kernelContext_197)->g_gi_lo_0 = &g_gi_lo_66;
    threadgroup array<uint, int(1280)> g_gi_hi_66;
    (&kernelContext_197)->g_gi_hi_0 = &g_gi_hi_66;
    uint _S1365 = a_counters_1(&kernelContext_197);
    atomic_store_explicit((&kernelContext_197)->atom_0+(_S1365 + 18U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_197)->atom_0+(_S1365 + 19U), 0U, memory_order_relaxed);
    uint _S1366 = a_il_cursor_1(&kernelContext_197);
    atomic_store_explicit((&kernelContext_197)->atom_0+_S1366, 0U, memory_order_relaxed);
    uint _S1367 = cs_rows_0(&kernelContext_197);
    uint _S1368 = groups_of_0(_S1367, 64U);
    set_args_0(7U, _S1368, &kernelContext_197);
    return;
}

[[kernel]] void fr_cs_contacts(uint3 id_62 [[thread_position_in_grid]], FractureParams_0 constant* params_67 [[buffer(0)]], atomic<uint> device* atom_67 [[buffer(5)]], uint device* work_67 [[buffer(4)]], uint device* sort_67 [[buffer(11)]], packed_float4 device* loads_67 [[buffer(12)]], packed_float4 device* frames_67 [[buffer(6)]], packed_float4 device* bodies_67 [[buffer(7)]], packed_float4 device* chunks_67 [[buffer(1)]], Record_natural_0 device* manifolds_67 [[buffer(10)]], packed_uint4 device* bonds_67 [[buffer(2)]], uint device* args_67 [[buffer(13)]], uint device* info_67 [[buffer(15)]], ScanParams_0 constant* scan_67 [[buffer(14)]], packed_float4 device* parts_67 [[buffer(3)]], packed_float4 device* colliders_67 [[buffer(8)]], packed_uint4 device* collider_info_67 [[buffer(9)]], packed_float4 device* view_chunks_67 [[buffer(17)]], ViewParams_0 constant* view_67 [[buffer(16)]], packed_float4 device* objects_67 [[buffer(18)]], uint device* shot_bodies_67 [[buffer(20)]], float device* lines_67 [[buffer(19)]], packed_float4 device* geometry_67 [[buffer(21)]], packed_float4 device* shots_67 [[buffer(22)]], packed_float4 device* lp_67 [[buffer(24)]], packed_float4 device* ext_70 [[buffer(23)]], packed_float4 device* engine_contacts_67 [[buffer(25)]], CrushParams_0 constant* crush_67 [[buffer(28)]], packed_float4 device* crush_rw_67 [[buffer(27)]], packed_float4 device* crush_tab_67 [[buffer(26)]], packed_float4 device* sw_67 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_198;
    (&kernelContext_198)->params_0 = params_67;
    (&kernelContext_198)->atom_0 = atom_67;
    (&kernelContext_198)->work_0 = work_67;
    (&kernelContext_198)->sort_0 = sort_67;
    (&kernelContext_198)->loads_0 = loads_67;
    (&kernelContext_198)->frames_0 = frames_67;
    (&kernelContext_198)->bodies_0 = bodies_67;
    (&kernelContext_198)->chunks_0 = chunks_67;
    (&kernelContext_198)->manifolds_0 = manifolds_67;
    (&kernelContext_198)->bonds_0 = bonds_67;
    (&kernelContext_198)->args_0 = args_67;
    (&kernelContext_198)->info_0 = info_67;
    (&kernelContext_198)->scan_0 = scan_67;
    (&kernelContext_198)->parts_0 = parts_67;
    (&kernelContext_198)->colliders_0 = colliders_67;
    (&kernelContext_198)->collider_info_0 = collider_info_67;
    (&kernelContext_198)->view_chunks_0 = view_chunks_67;
    (&kernelContext_198)->view_0 = view_67;
    (&kernelContext_198)->objects_0 = objects_67;
    (&kernelContext_198)->shot_bodies_0 = shot_bodies_67;
    (&kernelContext_198)->lines_0 = lines_67;
    (&kernelContext_198)->geometry_0 = geometry_67;
    (&kernelContext_198)->shots_0 = shots_67;
    (&kernelContext_198)->lp_0 = lp_67;
    (&kernelContext_198)->ext_0 = ext_70;
    (&kernelContext_198)->engine_contacts_0 = engine_contacts_67;
    (&kernelContext_198)->crush_0 = crush_67;
    (&kernelContext_198)->crush_rw_0 = crush_rw_67;
    (&kernelContext_198)->crush_tab_0 = crush_tab_67;
    (&kernelContext_198)->sw_0 = sw_67;
    threadgroup array<uint, int(1024)> g_scan_67;
    (&kernelContext_198)->g_scan_0 = &g_scan_67;
    threadgroup array<float, int(64)> g_il_best_67;
    (&kernelContext_198)->g_il_best_0 = &g_il_best_67;
    threadgroup array<float, int(256)> g_gi_x_67;
    (&kernelContext_198)->g_gi_x_0 = &g_gi_x_67;
    threadgroup array<float, int(256)> g_gi_m_67;
    (&kernelContext_198)->g_gi_m_0 = &g_gi_m_67;
    threadgroup array<uint, int(1280)> g_gi_lo_67;
    (&kernelContext_198)->g_gi_lo_0 = &g_gi_lo_67;
    threadgroup array<uint, int(1280)> g_gi_hi_67;
    (&kernelContext_198)->g_gi_hi_0 = &g_gi_hi_67;
    uint r_27 = id_62.x;
    uint _S1369 = cs_rows_0(&kernelContext_198);
    if(r_27 >= _S1369)
    {
        return;
    }
    uint side_6 = 0U;
    for(;;)
    {
        if(side_6 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_50;
        thread uint s_20;
        thread uint ob_5;
        thread uint co_5;
        thread float3 p_20;
        thread float3 u_11;
        thread float v_16;
        thread float m_eff_7;
        thread float t_in_8;
        bool _S1370 = cs_side_0(r_27, side_6, &k_50, &s_20, &ob_5, &co_5, &p_20, &u_11, &v_16, &m_eff_7, &t_in_8, &kernelContext_198);
        if(_S1370)
        {
            uint _S1371 = a_cs_0(s_20, &kernelContext_198);
            uint _S1372 = atomic_fetch_max_explicit((&kernelContext_198)->atom_0+_S1371, (as_type<uint>((m_eff_7 * v_16))), memory_order_relaxed);
            uint _S1373 = a_cs_0(s_20, &kernelContext_198);
            uint _S1374 = atomic_exchange_explicit((&kernelContext_198)->atom_0+(_S1373 + 8U), 1U, memory_order_relaxed);
            if(_S1374 == 0U)
            {
                uint _S1375 = w_cs_bodies_0(&kernelContext_198);
                uint _S1376 = a_counters_1(&kernelContext_198);
                uint _S1377 = atomic_fetch_add_explicit((&kernelContext_198)->atom_0+(_S1376 + 18U), 1U, memory_order_relaxed);
                *((&kernelContext_198)->work_0+(_S1375 + _S1377)) = s_20;
            }
        }
        side_6 = side_6 + 1U;
    }
    return;
}

[[kernel]] void fr_cs_gate(uint3 id_63 [[thread_position_in_grid]], FractureParams_0 constant* params_68 [[buffer(0)]], atomic<uint> device* atom_68 [[buffer(5)]], uint device* work_68 [[buffer(4)]], uint device* sort_68 [[buffer(11)]], packed_float4 device* loads_68 [[buffer(12)]], packed_float4 device* frames_68 [[buffer(6)]], packed_float4 device* bodies_68 [[buffer(7)]], packed_float4 device* chunks_68 [[buffer(1)]], Record_natural_0 device* manifolds_68 [[buffer(10)]], packed_uint4 device* bonds_68 [[buffer(2)]], uint device* args_68 [[buffer(13)]], uint device* info_68 [[buffer(15)]], ScanParams_0 constant* scan_68 [[buffer(14)]], packed_float4 device* parts_68 [[buffer(3)]], packed_float4 device* colliders_68 [[buffer(8)]], packed_uint4 device* collider_info_68 [[buffer(9)]], packed_float4 device* view_chunks_68 [[buffer(17)]], ViewParams_0 constant* view_68 [[buffer(16)]], packed_float4 device* objects_68 [[buffer(18)]], uint device* shot_bodies_68 [[buffer(20)]], float device* lines_68 [[buffer(19)]], packed_float4 device* geometry_68 [[buffer(21)]], packed_float4 device* shots_68 [[buffer(22)]], packed_float4 device* lp_68 [[buffer(24)]], packed_float4 device* ext_71 [[buffer(23)]], packed_float4 device* engine_contacts_68 [[buffer(25)]], CrushParams_0 constant* crush_68 [[buffer(28)]], packed_float4 device* crush_rw_68 [[buffer(27)]], packed_float4 device* crush_tab_68 [[buffer(26)]], packed_float4 device* sw_68 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_199;
    (&kernelContext_199)->params_0 = params_68;
    (&kernelContext_199)->atom_0 = atom_68;
    (&kernelContext_199)->work_0 = work_68;
    (&kernelContext_199)->sort_0 = sort_68;
    (&kernelContext_199)->loads_0 = loads_68;
    (&kernelContext_199)->frames_0 = frames_68;
    (&kernelContext_199)->bodies_0 = bodies_68;
    (&kernelContext_199)->chunks_0 = chunks_68;
    (&kernelContext_199)->manifolds_0 = manifolds_68;
    (&kernelContext_199)->bonds_0 = bonds_68;
    (&kernelContext_199)->args_0 = args_68;
    (&kernelContext_199)->info_0 = info_68;
    (&kernelContext_199)->scan_0 = scan_68;
    (&kernelContext_199)->parts_0 = parts_68;
    (&kernelContext_199)->colliders_0 = colliders_68;
    (&kernelContext_199)->collider_info_0 = collider_info_68;
    (&kernelContext_199)->view_chunks_0 = view_chunks_68;
    (&kernelContext_199)->view_0 = view_68;
    (&kernelContext_199)->objects_0 = objects_68;
    (&kernelContext_199)->shot_bodies_0 = shot_bodies_68;
    (&kernelContext_199)->lines_0 = lines_68;
    (&kernelContext_199)->geometry_0 = geometry_68;
    (&kernelContext_199)->shots_0 = shots_68;
    (&kernelContext_199)->lp_0 = lp_68;
    (&kernelContext_199)->ext_0 = ext_71;
    (&kernelContext_199)->engine_contacts_0 = engine_contacts_68;
    (&kernelContext_199)->crush_0 = crush_68;
    (&kernelContext_199)->crush_rw_0 = crush_rw_68;
    (&kernelContext_199)->crush_tab_0 = crush_tab_68;
    (&kernelContext_199)->sw_0 = sw_68;
    threadgroup array<uint, int(1024)> g_scan_68;
    (&kernelContext_199)->g_scan_0 = &g_scan_68;
    threadgroup array<float, int(64)> g_il_best_68;
    (&kernelContext_199)->g_il_best_0 = &g_il_best_68;
    threadgroup array<float, int(256)> g_gi_x_68;
    (&kernelContext_199)->g_gi_x_0 = &g_gi_x_68;
    threadgroup array<float, int(256)> g_gi_m_68;
    (&kernelContext_199)->g_gi_m_0 = &g_gi_m_68;
    threadgroup array<uint, int(1280)> g_gi_lo_68;
    (&kernelContext_199)->g_gi_lo_0 = &g_gi_lo_68;
    threadgroup array<uint, int(1280)> g_gi_hi_68;
    (&kernelContext_199)->g_gi_hi_0 = &g_gi_hi_68;
    uint _S1378 = a_counters_1(&kernelContext_199);
    uint struck_1 = atomic_load_explicit((&kernelContext_199)->atom_0+(_S1378 + 18U), memory_order_relaxed);
    bool any_0 = struck_1 > 0U;
    uint _S1379;
    if(any_0)
    {
        uint _S1380 = cs_rows_0(&kernelContext_199);
        uint _S1381 = groups_of_0(_S1380, 64U);
        _S1379 = _S1381;
    }
    else
    {
        _S1379 = 0U;
    }
    set_args_0(8U, _S1379, &kernelContext_199);
    uint _S1382 = groups_of_0(struck_1, 64U);
    set_args_0(9U, _S1382, &kernelContext_199);
    set_args_0(6U, struck_1, &kernelContext_199);
    if(any_0)
    {
        uint _S1383 = groups_of_0((&kernelContext_199)->params_0->chunk_count_0, 64U);
        _S1379 = _S1383;
    }
    else
    {
        _S1379 = 0U;
    }
    set_args_0(10U, _S1379, &kernelContext_199);
    if(any_0)
    {
        uint _S1384 = groups_of_0((&kernelContext_199)->params_0->bond_count_0, 64U);
        _S1379 = _S1384;
    }
    else
    {
        _S1379 = 0U;
    }
    set_args_0(11U, _S1379, &kernelContext_199);
    if(any_0)
    {
        uint _S1385 = groups_of_0((&kernelContext_199)->params_0->body_count_0, 64U);
        _S1379 = _S1385;
    }
    else
    {
        _S1379 = 0U;
    }
    set_args_0(12U, _S1379, &kernelContext_199);
    if(((&kernelContext_199)->params_0->sw_steps_0) != 0U)
    {
        if(any_0)
        {
            uint _S1386 = groups_of_0(3988U, 64U);
            _S1379 = _S1386;
        }
        else
        {
            _S1379 = 0U;
        }
        set_args_0(34U, _S1379, &kernelContext_199);
        if(any_0)
        {
            uint _S1387 = groups_of_0(128U, 64U);
            _S1379 = _S1387;
        }
        else
        {
            _S1379 = 0U;
        }
        set_args_0(35U, _S1379, &kernelContext_199);
    }
    return;
}

[[kernel]] void fr_cs_pick_a(uint3 id_64 [[thread_position_in_grid]], FractureParams_0 constant* params_69 [[buffer(0)]], atomic<uint> device* atom_69 [[buffer(5)]], uint device* work_69 [[buffer(4)]], uint device* sort_69 [[buffer(11)]], packed_float4 device* loads_69 [[buffer(12)]], packed_float4 device* frames_69 [[buffer(6)]], packed_float4 device* bodies_69 [[buffer(7)]], packed_float4 device* chunks_69 [[buffer(1)]], Record_natural_0 device* manifolds_69 [[buffer(10)]], packed_uint4 device* bonds_69 [[buffer(2)]], uint device* args_69 [[buffer(13)]], uint device* info_69 [[buffer(15)]], ScanParams_0 constant* scan_69 [[buffer(14)]], packed_float4 device* parts_69 [[buffer(3)]], packed_float4 device* colliders_69 [[buffer(8)]], packed_uint4 device* collider_info_69 [[buffer(9)]], packed_float4 device* view_chunks_69 [[buffer(17)]], ViewParams_0 constant* view_69 [[buffer(16)]], packed_float4 device* objects_69 [[buffer(18)]], uint device* shot_bodies_69 [[buffer(20)]], float device* lines_69 [[buffer(19)]], packed_float4 device* geometry_69 [[buffer(21)]], packed_float4 device* shots_69 [[buffer(22)]], packed_float4 device* lp_69 [[buffer(24)]], packed_float4 device* ext_72 [[buffer(23)]], packed_float4 device* engine_contacts_69 [[buffer(25)]], CrushParams_0 constant* crush_69 [[buffer(28)]], packed_float4 device* crush_rw_69 [[buffer(27)]], packed_float4 device* crush_tab_69 [[buffer(26)]], packed_float4 device* sw_69 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_200;
    (&kernelContext_200)->params_0 = params_69;
    (&kernelContext_200)->atom_0 = atom_69;
    (&kernelContext_200)->work_0 = work_69;
    (&kernelContext_200)->sort_0 = sort_69;
    (&kernelContext_200)->loads_0 = loads_69;
    (&kernelContext_200)->frames_0 = frames_69;
    (&kernelContext_200)->bodies_0 = bodies_69;
    (&kernelContext_200)->chunks_0 = chunks_69;
    (&kernelContext_200)->manifolds_0 = manifolds_69;
    (&kernelContext_200)->bonds_0 = bonds_69;
    (&kernelContext_200)->args_0 = args_69;
    (&kernelContext_200)->info_0 = info_69;
    (&kernelContext_200)->scan_0 = scan_69;
    (&kernelContext_200)->parts_0 = parts_69;
    (&kernelContext_200)->colliders_0 = colliders_69;
    (&kernelContext_200)->collider_info_0 = collider_info_69;
    (&kernelContext_200)->view_chunks_0 = view_chunks_69;
    (&kernelContext_200)->view_0 = view_69;
    (&kernelContext_200)->objects_0 = objects_69;
    (&kernelContext_200)->shot_bodies_0 = shot_bodies_69;
    (&kernelContext_200)->lines_0 = lines_69;
    (&kernelContext_200)->geometry_0 = geometry_69;
    (&kernelContext_200)->shots_0 = shots_69;
    (&kernelContext_200)->lp_0 = lp_69;
    (&kernelContext_200)->ext_0 = ext_72;
    (&kernelContext_200)->engine_contacts_0 = engine_contacts_69;
    (&kernelContext_200)->crush_0 = crush_69;
    (&kernelContext_200)->crush_rw_0 = crush_rw_69;
    (&kernelContext_200)->crush_tab_0 = crush_tab_69;
    (&kernelContext_200)->sw_0 = sw_69;
    threadgroup array<uint, int(1024)> g_scan_69;
    (&kernelContext_200)->g_scan_0 = &g_scan_69;
    threadgroup array<float, int(64)> g_il_best_69;
    (&kernelContext_200)->g_il_best_0 = &g_il_best_69;
    threadgroup array<float, int(256)> g_gi_x_69;
    (&kernelContext_200)->g_gi_x_0 = &g_gi_x_69;
    threadgroup array<float, int(256)> g_gi_m_69;
    (&kernelContext_200)->g_gi_m_0 = &g_gi_m_69;
    threadgroup array<uint, int(1280)> g_gi_lo_69;
    (&kernelContext_200)->g_gi_lo_0 = &g_gi_lo_69;
    threadgroup array<uint, int(1280)> g_gi_hi_69;
    (&kernelContext_200)->g_gi_hi_0 = &g_gi_hi_69;
    cs_pick_3(id_64.x, &kernelContext_200);
    return;
}

[[kernel]] void fr_cs_pick_b(uint3 id_65 [[thread_position_in_grid]], FractureParams_0 constant* params_70 [[buffer(0)]], atomic<uint> device* atom_70 [[buffer(5)]], uint device* work_70 [[buffer(4)]], uint device* sort_70 [[buffer(11)]], packed_float4 device* loads_70 [[buffer(12)]], packed_float4 device* frames_70 [[buffer(6)]], packed_float4 device* bodies_70 [[buffer(7)]], packed_float4 device* chunks_70 [[buffer(1)]], Record_natural_0 device* manifolds_70 [[buffer(10)]], packed_uint4 device* bonds_70 [[buffer(2)]], uint device* args_70 [[buffer(13)]], uint device* info_70 [[buffer(15)]], ScanParams_0 constant* scan_70 [[buffer(14)]], packed_float4 device* parts_70 [[buffer(3)]], packed_float4 device* colliders_70 [[buffer(8)]], packed_uint4 device* collider_info_70 [[buffer(9)]], packed_float4 device* view_chunks_70 [[buffer(17)]], ViewParams_0 constant* view_70 [[buffer(16)]], packed_float4 device* objects_70 [[buffer(18)]], uint device* shot_bodies_70 [[buffer(20)]], float device* lines_70 [[buffer(19)]], packed_float4 device* geometry_70 [[buffer(21)]], packed_float4 device* shots_70 [[buffer(22)]], packed_float4 device* lp_70 [[buffer(24)]], packed_float4 device* ext_73 [[buffer(23)]], packed_float4 device* engine_contacts_70 [[buffer(25)]], CrushParams_0 constant* crush_70 [[buffer(28)]], packed_float4 device* crush_rw_70 [[buffer(27)]], packed_float4 device* crush_tab_70 [[buffer(26)]], packed_float4 device* sw_70 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_201;
    (&kernelContext_201)->params_0 = params_70;
    (&kernelContext_201)->atom_0 = atom_70;
    (&kernelContext_201)->work_0 = work_70;
    (&kernelContext_201)->sort_0 = sort_70;
    (&kernelContext_201)->loads_0 = loads_70;
    (&kernelContext_201)->frames_0 = frames_70;
    (&kernelContext_201)->bodies_0 = bodies_70;
    (&kernelContext_201)->chunks_0 = chunks_70;
    (&kernelContext_201)->manifolds_0 = manifolds_70;
    (&kernelContext_201)->bonds_0 = bonds_70;
    (&kernelContext_201)->args_0 = args_70;
    (&kernelContext_201)->info_0 = info_70;
    (&kernelContext_201)->scan_0 = scan_70;
    (&kernelContext_201)->parts_0 = parts_70;
    (&kernelContext_201)->colliders_0 = colliders_70;
    (&kernelContext_201)->collider_info_0 = collider_info_70;
    (&kernelContext_201)->view_chunks_0 = view_chunks_70;
    (&kernelContext_201)->view_0 = view_70;
    (&kernelContext_201)->objects_0 = objects_70;
    (&kernelContext_201)->shot_bodies_0 = shot_bodies_70;
    (&kernelContext_201)->lines_0 = lines_70;
    (&kernelContext_201)->geometry_0 = geometry_70;
    (&kernelContext_201)->shots_0 = shots_70;
    (&kernelContext_201)->lp_0 = lp_70;
    (&kernelContext_201)->ext_0 = ext_73;
    (&kernelContext_201)->engine_contacts_0 = engine_contacts_70;
    (&kernelContext_201)->crush_0 = crush_70;
    (&kernelContext_201)->crush_rw_0 = crush_rw_70;
    (&kernelContext_201)->crush_tab_0 = crush_tab_70;
    (&kernelContext_201)->sw_0 = sw_70;
    threadgroup array<uint, int(1024)> g_scan_70;
    (&kernelContext_201)->g_scan_0 = &g_scan_70;
    threadgroup array<float, int(64)> g_il_best_70;
    (&kernelContext_201)->g_il_best_0 = &g_il_best_70;
    threadgroup array<float, int(256)> g_gi_x_70;
    (&kernelContext_201)->g_gi_x_0 = &g_gi_x_70;
    threadgroup array<float, int(256)> g_gi_m_70;
    (&kernelContext_201)->g_gi_m_0 = &g_gi_m_70;
    threadgroup array<uint, int(1280)> g_gi_lo_70;
    (&kernelContext_201)->g_gi_lo_0 = &g_gi_lo_70;
    threadgroup array<uint, int(1280)> g_gi_hi_70;
    (&kernelContext_201)->g_gi_hi_0 = &g_gi_hi_70;
    cs_pick_2(id_65.x, &kernelContext_201);
    return;
}

[[kernel]] void fr_cs_pick_c(uint3 id_66 [[thread_position_in_grid]], FractureParams_0 constant* params_71 [[buffer(0)]], atomic<uint> device* atom_71 [[buffer(5)]], uint device* work_71 [[buffer(4)]], uint device* sort_71 [[buffer(11)]], packed_float4 device* loads_71 [[buffer(12)]], packed_float4 device* frames_71 [[buffer(6)]], packed_float4 device* bodies_71 [[buffer(7)]], packed_float4 device* chunks_71 [[buffer(1)]], Record_natural_0 device* manifolds_71 [[buffer(10)]], packed_uint4 device* bonds_71 [[buffer(2)]], uint device* args_71 [[buffer(13)]], uint device* info_71 [[buffer(15)]], ScanParams_0 constant* scan_71 [[buffer(14)]], packed_float4 device* parts_71 [[buffer(3)]], packed_float4 device* colliders_71 [[buffer(8)]], packed_uint4 device* collider_info_71 [[buffer(9)]], packed_float4 device* view_chunks_71 [[buffer(17)]], ViewParams_0 constant* view_71 [[buffer(16)]], packed_float4 device* objects_71 [[buffer(18)]], uint device* shot_bodies_71 [[buffer(20)]], float device* lines_71 [[buffer(19)]], packed_float4 device* geometry_71 [[buffer(21)]], packed_float4 device* shots_71 [[buffer(22)]], packed_float4 device* lp_71 [[buffer(24)]], packed_float4 device* ext_74 [[buffer(23)]], packed_float4 device* engine_contacts_71 [[buffer(25)]], CrushParams_0 constant* crush_71 [[buffer(28)]], packed_float4 device* crush_rw_71 [[buffer(27)]], packed_float4 device* crush_tab_71 [[buffer(26)]], packed_float4 device* sw_71 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_202;
    (&kernelContext_202)->params_0 = params_71;
    (&kernelContext_202)->atom_0 = atom_71;
    (&kernelContext_202)->work_0 = work_71;
    (&kernelContext_202)->sort_0 = sort_71;
    (&kernelContext_202)->loads_0 = loads_71;
    (&kernelContext_202)->frames_0 = frames_71;
    (&kernelContext_202)->bodies_0 = bodies_71;
    (&kernelContext_202)->chunks_0 = chunks_71;
    (&kernelContext_202)->manifolds_0 = manifolds_71;
    (&kernelContext_202)->bonds_0 = bonds_71;
    (&kernelContext_202)->args_0 = args_71;
    (&kernelContext_202)->info_0 = info_71;
    (&kernelContext_202)->scan_0 = scan_71;
    (&kernelContext_202)->parts_0 = parts_71;
    (&kernelContext_202)->colliders_0 = colliders_71;
    (&kernelContext_202)->collider_info_0 = collider_info_71;
    (&kernelContext_202)->view_chunks_0 = view_chunks_71;
    (&kernelContext_202)->view_0 = view_71;
    (&kernelContext_202)->objects_0 = objects_71;
    (&kernelContext_202)->shot_bodies_0 = shot_bodies_71;
    (&kernelContext_202)->lines_0 = lines_71;
    (&kernelContext_202)->geometry_0 = geometry_71;
    (&kernelContext_202)->shots_0 = shots_71;
    (&kernelContext_202)->lp_0 = lp_71;
    (&kernelContext_202)->ext_0 = ext_74;
    (&kernelContext_202)->engine_contacts_0 = engine_contacts_71;
    (&kernelContext_202)->crush_0 = crush_71;
    (&kernelContext_202)->crush_rw_0 = crush_rw_71;
    (&kernelContext_202)->crush_tab_0 = crush_tab_71;
    (&kernelContext_202)->sw_0 = sw_71;
    threadgroup array<uint, int(1024)> g_scan_71;
    (&kernelContext_202)->g_scan_0 = &g_scan_71;
    threadgroup array<float, int(64)> g_il_best_71;
    (&kernelContext_202)->g_il_best_0 = &g_il_best_71;
    threadgroup array<float, int(256)> g_gi_x_71;
    (&kernelContext_202)->g_gi_x_0 = &g_gi_x_71;
    threadgroup array<float, int(256)> g_gi_m_71;
    (&kernelContext_202)->g_gi_m_0 = &g_gi_m_71;
    threadgroup array<uint, int(1280)> g_gi_lo_71;
    (&kernelContext_202)->g_gi_lo_0 = &g_gi_lo_71;
    threadgroup array<uint, int(1280)> g_gi_hi_71;
    (&kernelContext_202)->g_gi_hi_0 = &g_gi_hi_71;
    cs_pick_1(id_66.x, &kernelContext_202);
    return;
}

[[kernel]] void fr_cs_pick_d(uint3 id_67 [[thread_position_in_grid]], FractureParams_0 constant* params_72 [[buffer(0)]], atomic<uint> device* atom_72 [[buffer(5)]], uint device* work_72 [[buffer(4)]], uint device* sort_72 [[buffer(11)]], packed_float4 device* loads_72 [[buffer(12)]], packed_float4 device* frames_72 [[buffer(6)]], packed_float4 device* bodies_72 [[buffer(7)]], packed_float4 device* chunks_72 [[buffer(1)]], Record_natural_0 device* manifolds_72 [[buffer(10)]], packed_uint4 device* bonds_72 [[buffer(2)]], uint device* args_72 [[buffer(13)]], uint device* info_72 [[buffer(15)]], ScanParams_0 constant* scan_72 [[buffer(14)]], packed_float4 device* parts_72 [[buffer(3)]], packed_float4 device* colliders_72 [[buffer(8)]], packed_uint4 device* collider_info_72 [[buffer(9)]], packed_float4 device* view_chunks_72 [[buffer(17)]], ViewParams_0 constant* view_72 [[buffer(16)]], packed_float4 device* objects_72 [[buffer(18)]], uint device* shot_bodies_72 [[buffer(20)]], float device* lines_72 [[buffer(19)]], packed_float4 device* geometry_72 [[buffer(21)]], packed_float4 device* shots_72 [[buffer(22)]], packed_float4 device* lp_72 [[buffer(24)]], packed_float4 device* ext_75 [[buffer(23)]], packed_float4 device* engine_contacts_72 [[buffer(25)]], CrushParams_0 constant* crush_72 [[buffer(28)]], packed_float4 device* crush_rw_72 [[buffer(27)]], packed_float4 device* crush_tab_72 [[buffer(26)]], packed_float4 device* sw_72 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_203;
    (&kernelContext_203)->params_0 = params_72;
    (&kernelContext_203)->atom_0 = atom_72;
    (&kernelContext_203)->work_0 = work_72;
    (&kernelContext_203)->sort_0 = sort_72;
    (&kernelContext_203)->loads_0 = loads_72;
    (&kernelContext_203)->frames_0 = frames_72;
    (&kernelContext_203)->bodies_0 = bodies_72;
    (&kernelContext_203)->chunks_0 = chunks_72;
    (&kernelContext_203)->manifolds_0 = manifolds_72;
    (&kernelContext_203)->bonds_0 = bonds_72;
    (&kernelContext_203)->args_0 = args_72;
    (&kernelContext_203)->info_0 = info_72;
    (&kernelContext_203)->scan_0 = scan_72;
    (&kernelContext_203)->parts_0 = parts_72;
    (&kernelContext_203)->colliders_0 = colliders_72;
    (&kernelContext_203)->collider_info_0 = collider_info_72;
    (&kernelContext_203)->view_chunks_0 = view_chunks_72;
    (&kernelContext_203)->view_0 = view_72;
    (&kernelContext_203)->objects_0 = objects_72;
    (&kernelContext_203)->shot_bodies_0 = shot_bodies_72;
    (&kernelContext_203)->lines_0 = lines_72;
    (&kernelContext_203)->geometry_0 = geometry_72;
    (&kernelContext_203)->shots_0 = shots_72;
    (&kernelContext_203)->lp_0 = lp_72;
    (&kernelContext_203)->ext_0 = ext_75;
    (&kernelContext_203)->engine_contacts_0 = engine_contacts_72;
    (&kernelContext_203)->crush_0 = crush_72;
    (&kernelContext_203)->crush_rw_0 = crush_rw_72;
    (&kernelContext_203)->crush_tab_0 = crush_tab_72;
    (&kernelContext_203)->sw_0 = sw_72;
    threadgroup array<uint, int(1024)> g_scan_72;
    (&kernelContext_203)->g_scan_0 = &g_scan_72;
    threadgroup array<float, int(64)> g_il_best_72;
    (&kernelContext_203)->g_il_best_0 = &g_il_best_72;
    threadgroup array<float, int(256)> g_gi_x_72;
    (&kernelContext_203)->g_gi_x_0 = &g_gi_x_72;
    threadgroup array<float, int(256)> g_gi_m_72;
    (&kernelContext_203)->g_gi_m_0 = &g_gi_m_72;
    threadgroup array<uint, int(1280)> g_gi_lo_72;
    (&kernelContext_203)->g_gi_lo_0 = &g_gi_lo_72;
    threadgroup array<uint, int(1280)> g_gi_hi_72;
    (&kernelContext_203)->g_gi_hi_0 = &g_gi_hi_72;
    cs_pick_0(id_67.x, &kernelContext_203);
    return;
}

[[kernel]] void fr_cs_record(uint3 id_68 [[thread_position_in_grid]], FractureParams_0 constant* params_73 [[buffer(0)]], atomic<uint> device* atom_73 [[buffer(5)]], uint device* work_73 [[buffer(4)]], uint device* sort_73 [[buffer(11)]], packed_float4 device* loads_73 [[buffer(12)]], packed_float4 device* frames_73 [[buffer(6)]], packed_float4 device* bodies_73 [[buffer(7)]], packed_float4 device* chunks_73 [[buffer(1)]], Record_natural_0 device* manifolds_73 [[buffer(10)]], packed_uint4 device* bonds_73 [[buffer(2)]], uint device* args_73 [[buffer(13)]], uint device* info_73 [[buffer(15)]], ScanParams_0 constant* scan_73 [[buffer(14)]], packed_float4 device* parts_73 [[buffer(3)]], packed_float4 device* colliders_73 [[buffer(8)]], packed_uint4 device* collider_info_73 [[buffer(9)]], packed_float4 device* view_chunks_73 [[buffer(17)]], ViewParams_0 constant* view_73 [[buffer(16)]], packed_float4 device* objects_73 [[buffer(18)]], uint device* shot_bodies_73 [[buffer(20)]], float device* lines_73 [[buffer(19)]], packed_float4 device* geometry_73 [[buffer(21)]], packed_float4 device* shots_73 [[buffer(22)]], packed_float4 device* lp_73 [[buffer(24)]], packed_float4 device* ext_76 [[buffer(23)]], packed_float4 device* engine_contacts_73 [[buffer(25)]], CrushParams_0 constant* crush_73 [[buffer(28)]], packed_float4 device* crush_rw_73 [[buffer(27)]], packed_float4 device* crush_tab_73 [[buffer(26)]], packed_float4 device* sw_73 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_204;
    (&kernelContext_204)->params_0 = params_73;
    (&kernelContext_204)->atom_0 = atom_73;
    (&kernelContext_204)->work_0 = work_73;
    (&kernelContext_204)->sort_0 = sort_73;
    (&kernelContext_204)->loads_0 = loads_73;
    (&kernelContext_204)->frames_0 = frames_73;
    (&kernelContext_204)->bodies_0 = bodies_73;
    (&kernelContext_204)->chunks_0 = chunks_73;
    (&kernelContext_204)->manifolds_0 = manifolds_73;
    (&kernelContext_204)->bonds_0 = bonds_73;
    (&kernelContext_204)->args_0 = args_73;
    (&kernelContext_204)->info_0 = info_73;
    (&kernelContext_204)->scan_0 = scan_73;
    (&kernelContext_204)->parts_0 = parts_73;
    (&kernelContext_204)->colliders_0 = colliders_73;
    (&kernelContext_204)->collider_info_0 = collider_info_73;
    (&kernelContext_204)->view_chunks_0 = view_chunks_73;
    (&kernelContext_204)->view_0 = view_73;
    (&kernelContext_204)->objects_0 = objects_73;
    (&kernelContext_204)->shot_bodies_0 = shot_bodies_73;
    (&kernelContext_204)->lines_0 = lines_73;
    (&kernelContext_204)->geometry_0 = geometry_73;
    (&kernelContext_204)->shots_0 = shots_73;
    (&kernelContext_204)->lp_0 = lp_73;
    (&kernelContext_204)->ext_0 = ext_76;
    (&kernelContext_204)->engine_contacts_0 = engine_contacts_73;
    (&kernelContext_204)->crush_0 = crush_73;
    (&kernelContext_204)->crush_rw_0 = crush_rw_73;
    (&kernelContext_204)->crush_tab_0 = crush_tab_73;
    (&kernelContext_204)->sw_0 = sw_73;
    threadgroup array<uint, int(1024)> g_scan_73;
    (&kernelContext_204)->g_scan_0 = &g_scan_73;
    threadgroup array<float, int(64)> g_il_best_73;
    (&kernelContext_204)->g_il_best_0 = &g_il_best_73;
    threadgroup array<float, int(256)> g_gi_x_73;
    (&kernelContext_204)->g_gi_x_0 = &g_gi_x_73;
    threadgroup array<float, int(256)> g_gi_m_73;
    (&kernelContext_204)->g_gi_m_0 = &g_gi_m_73;
    threadgroup array<uint, int(1280)> g_gi_lo_73;
    (&kernelContext_204)->g_gi_lo_0 = &g_gi_lo_73;
    threadgroup array<uint, int(1280)> g_gi_hi_73;
    (&kernelContext_204)->g_gi_hi_0 = &g_gi_hi_73;
    uint _S1388 = id_68.x;
    uint _S1389 = a_counters_1(&kernelContext_204);
    uint _S1390 = atomic_load_explicit((&kernelContext_204)->atom_0+(_S1389 + 18U), memory_order_relaxed);
    if(_S1388 >= _S1390)
    {
        return;
    }
    uint _S1391 = w_cs_bodies_0(&kernelContext_204);
    uint device* _S1392 = (&kernelContext_204)->work_0+(_S1391 + _S1388);
    uint s_21 = *_S1392;
    uint _S1393 = a_cs_0(*_S1392, &kernelContext_204);
    uint _S1394 = atomic_load_explicit((&kernelContext_204)->atom_0+(_S1393 + 11U), memory_order_relaxed);
    uint key_2 = _S1394 - 1U;
    thread uint k_51;
    thread uint s2_0;
    thread uint ob_6;
    thread uint co_6;
    thread float3 p_21;
    thread float3 u_12;
    thread float v_17;
    thread float m_eff_8;
    thread float t_in_9;
    bool _S1395 = cs_side_0(key_2 / 2U, key_2 % 2U, &k_51, &s2_0, &ob_6, &co_6, &p_21, &u_12, &v_17, &m_eff_8, &t_in_9, &kernelContext_204);
    if(!_S1395)
    {
        return;
    }
    uint4 _S1396 = uint4(*((&kernelContext_204)->collider_info_0+(2U * co_6 + 1U))) ;
    float e_o_0 = (as_type<float>((_S1396.y)));
    float _S1397 = max((as_type<float>((_S1396.z))), 0.00100000004749745f);
    float j_11 = m_eff_8 * v_17;
    float tau_3 = hertz_duration_0(m_eff_8, _S1397, 1.0f / (1.0f / max(e_o_0, 1.0f) + 1.0f / (float4(*((&kernelContext_204)->geometry_0+(3U * k_51 + 1U))) ).w), v_17);
    uint _S1398 = lp_body_0(s_21, &kernelContext_204);
    *((&kernelContext_204)->lp_0+(_S1398 + 2U)) = packed_float4(float4(from_rubble_0(p_21), 3.14159274101257324f * j_11 / (2.0f * tau_3))) ;
    *((&kernelContext_204)->lp_0+(_S1398 + 3U)) = packed_float4(float4(from_rubble_0(u_12), v_17)) ;
    *((&kernelContext_204)->lp_0+(_S1398 + 4U)) = packed_float4(float4(m_eff_8, _S1397, e_o_0, (as_type<float>((ob_6))))) ;
    *((&kernelContext_204)->lp_0+(_S1398 + 5U)) = packed_float4(float4((as_type<float>((k_51))), j_11 / tau_3, 1.0f / (float4(*((&kernelContext_204)->bodies_0+7U * ob_6)) ).w, t_in_9)) ;
    *((&kernelContext_204)->lp_0+(_S1398 + 6U)) = packed_float4(float4((as_type<float>((co_6))), (as_type<float>((_S1396.w))), tau_3, 0.0f)) ;
    atomic_store_explicit((&kernelContext_204)->atom_0+(_S1393 + 1U), k_51 + 1U, memory_order_relaxed);
    uint _S1399 = atomic_fetch_add_explicit((&kernelContext_204)->atom_0+(_S1389 + 16U), 1U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_cs_hertz(uint3 id_69 [[thread_position_in_grid]], FractureParams_0 constant* params_74 [[buffer(0)]], atomic<uint> device* atom_74 [[buffer(5)]], uint device* work_74 [[buffer(4)]], uint device* sort_74 [[buffer(11)]], packed_float4 device* loads_74 [[buffer(12)]], packed_float4 device* frames_74 [[buffer(6)]], packed_float4 device* bodies_74 [[buffer(7)]], packed_float4 device* chunks_74 [[buffer(1)]], Record_natural_0 device* manifolds_74 [[buffer(10)]], packed_uint4 device* bonds_74 [[buffer(2)]], uint device* args_74 [[buffer(13)]], uint device* info_74 [[buffer(15)]], ScanParams_0 constant* scan_74 [[buffer(14)]], packed_float4 device* parts_74 [[buffer(3)]], packed_float4 device* colliders_74 [[buffer(8)]], packed_uint4 device* collider_info_74 [[buffer(9)]], packed_float4 device* view_chunks_74 [[buffer(17)]], ViewParams_0 constant* view_74 [[buffer(16)]], packed_float4 device* objects_74 [[buffer(18)]], uint device* shot_bodies_74 [[buffer(20)]], float device* lines_74 [[buffer(19)]], packed_float4 device* geometry_74 [[buffer(21)]], packed_float4 device* shots_74 [[buffer(22)]], packed_float4 device* lp_74 [[buffer(24)]], packed_float4 device* ext_77 [[buffer(23)]], packed_float4 device* engine_contacts_74 [[buffer(25)]], CrushParams_0 constant* crush_74 [[buffer(28)]], packed_float4 device* crush_rw_74 [[buffer(27)]], packed_float4 device* crush_tab_74 [[buffer(26)]], packed_float4 device* sw_74 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_205;
    (&kernelContext_205)->params_0 = params_74;
    (&kernelContext_205)->atom_0 = atom_74;
    (&kernelContext_205)->work_0 = work_74;
    (&kernelContext_205)->sort_0 = sort_74;
    (&kernelContext_205)->loads_0 = loads_74;
    (&kernelContext_205)->frames_0 = frames_74;
    (&kernelContext_205)->bodies_0 = bodies_74;
    (&kernelContext_205)->chunks_0 = chunks_74;
    (&kernelContext_205)->manifolds_0 = manifolds_74;
    (&kernelContext_205)->bonds_0 = bonds_74;
    (&kernelContext_205)->args_0 = args_74;
    (&kernelContext_205)->info_0 = info_74;
    (&kernelContext_205)->scan_0 = scan_74;
    (&kernelContext_205)->parts_0 = parts_74;
    (&kernelContext_205)->colliders_0 = colliders_74;
    (&kernelContext_205)->collider_info_0 = collider_info_74;
    (&kernelContext_205)->view_chunks_0 = view_chunks_74;
    (&kernelContext_205)->view_0 = view_74;
    (&kernelContext_205)->objects_0 = objects_74;
    (&kernelContext_205)->shot_bodies_0 = shot_bodies_74;
    (&kernelContext_205)->lines_0 = lines_74;
    (&kernelContext_205)->geometry_0 = geometry_74;
    (&kernelContext_205)->shots_0 = shots_74;
    (&kernelContext_205)->lp_0 = lp_74;
    (&kernelContext_205)->ext_0 = ext_77;
    (&kernelContext_205)->engine_contacts_0 = engine_contacts_74;
    (&kernelContext_205)->crush_0 = crush_74;
    (&kernelContext_205)->crush_rw_0 = crush_rw_74;
    (&kernelContext_205)->crush_tab_0 = crush_tab_74;
    (&kernelContext_205)->sw_0 = sw_74;
    threadgroup array<uint, int(1024)> g_scan_74;
    (&kernelContext_205)->g_scan_0 = &g_scan_74;
    threadgroup array<float, int(64)> g_il_best_74;
    (&kernelContext_205)->g_il_best_0 = &g_il_best_74;
    threadgroup array<float, int(256)> g_gi_x_74;
    (&kernelContext_205)->g_gi_x_0 = &g_gi_x_74;
    threadgroup array<float, int(256)> g_gi_m_74;
    (&kernelContext_205)->g_gi_m_0 = &g_gi_m_74;
    threadgroup array<uint, int(1280)> g_gi_lo_74;
    (&kernelContext_205)->g_gi_lo_0 = &g_gi_lo_74;
    threadgroup array<uint, int(1280)> g_gi_hi_74;
    (&kernelContext_205)->g_gi_hi_0 = &g_gi_hi_74;
    uint i_24 = id_69.x;
    bool _S1400;
    if(i_24 >= (params_74->bond_count_0))
    {
        _S1400 = true;
    }
    else
    {
        uint _S1401 = w_alive_0(&kernelContext_205);
        _S1400 = (*((&kernelContext_205)->work_0+(_S1401 + i_24))) == 0U;
    }
    if(_S1400)
    {
        return;
    }
    uint4 _S1402 = uint4(*((&kernelContext_205)->bonds_0+i_24)) ;
    uint _S1403 = body_of_0(_S1402.x, &kernelContext_205);
    bool _S1404 = cs_struck_1(_S1403, &kernelContext_205);
    if(!_S1404)
    {
        return;
    }
    uint _S1405 = lp_body_0(_S1403, &kernelContext_205);
    bool _S1406 = strike_share_breaks_0(_S1402, (float4(*((&kernelContext_205)->lp_0+(_S1405 + 2U))) ).xyz, (float4(*((&kernelContext_205)->lp_0+(_S1405 + 5U))) ).y, &kernelContext_205);
    if(_S1406)
    {
        uint _S1407 = w_alive_0(&kernelContext_205);
        *((&kernelContext_205)->work_0+(_S1407 + i_24)) = 0U;
        uint _S1408 = a_dirty_0(&kernelContext_205);
        uint _S1409 = atomic_fetch_or_explicit((&kernelContext_205)->atom_0+(_S1408 + _S1403), 1U, memory_order_relaxed);
        uint _S1410 = a_counters_1(&kernelContext_205);
        uint _S1411 = atomic_fetch_add_explicit((&kernelContext_205)->atom_0+_S1410, 1U, memory_order_relaxed);
        uint _S1412 = atomic_fetch_add_explicit((&kernelContext_205)->atom_0+(_S1410 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_24, &kernelContext_205);
        uint _S1413 = atomic_fetch_add_explicit((&kernelContext_205)->atom_0+(_S1410 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_cs_gate2(uint3 id_70 [[thread_position_in_grid]], FractureParams_0 constant* params_75 [[buffer(0)]], atomic<uint> device* atom_75 [[buffer(5)]], uint device* work_75 [[buffer(4)]], uint device* sort_75 [[buffer(11)]], packed_float4 device* loads_75 [[buffer(12)]], packed_float4 device* frames_75 [[buffer(6)]], packed_float4 device* bodies_75 [[buffer(7)]], packed_float4 device* chunks_75 [[buffer(1)]], Record_natural_0 device* manifolds_75 [[buffer(10)]], packed_uint4 device* bonds_75 [[buffer(2)]], uint device* args_75 [[buffer(13)]], uint device* info_75 [[buffer(15)]], ScanParams_0 constant* scan_75 [[buffer(14)]], packed_float4 device* parts_75 [[buffer(3)]], packed_float4 device* colliders_75 [[buffer(8)]], packed_uint4 device* collider_info_75 [[buffer(9)]], packed_float4 device* view_chunks_75 [[buffer(17)]], ViewParams_0 constant* view_75 [[buffer(16)]], packed_float4 device* objects_75 [[buffer(18)]], uint device* shot_bodies_75 [[buffer(20)]], float device* lines_75 [[buffer(19)]], packed_float4 device* geometry_75 [[buffer(21)]], packed_float4 device* shots_75 [[buffer(22)]], packed_float4 device* lp_75 [[buffer(24)]], packed_float4 device* ext_78 [[buffer(23)]], packed_float4 device* engine_contacts_75 [[buffer(25)]], CrushParams_0 constant* crush_75 [[buffer(28)]], packed_float4 device* crush_rw_75 [[buffer(27)]], packed_float4 device* crush_tab_75 [[buffer(26)]], packed_float4 device* sw_75 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_206;
    (&kernelContext_206)->params_0 = params_75;
    (&kernelContext_206)->atom_0 = atom_75;
    (&kernelContext_206)->work_0 = work_75;
    (&kernelContext_206)->sort_0 = sort_75;
    (&kernelContext_206)->loads_0 = loads_75;
    (&kernelContext_206)->frames_0 = frames_75;
    (&kernelContext_206)->bodies_0 = bodies_75;
    (&kernelContext_206)->chunks_0 = chunks_75;
    (&kernelContext_206)->manifolds_0 = manifolds_75;
    (&kernelContext_206)->bonds_0 = bonds_75;
    (&kernelContext_206)->args_0 = args_75;
    (&kernelContext_206)->info_0 = info_75;
    (&kernelContext_206)->scan_0 = scan_75;
    (&kernelContext_206)->parts_0 = parts_75;
    (&kernelContext_206)->colliders_0 = colliders_75;
    (&kernelContext_206)->collider_info_0 = collider_info_75;
    (&kernelContext_206)->view_chunks_0 = view_chunks_75;
    (&kernelContext_206)->view_0 = view_75;
    (&kernelContext_206)->objects_0 = objects_75;
    (&kernelContext_206)->shot_bodies_0 = shot_bodies_75;
    (&kernelContext_206)->lines_0 = lines_75;
    (&kernelContext_206)->geometry_0 = geometry_75;
    (&kernelContext_206)->shots_0 = shots_75;
    (&kernelContext_206)->lp_0 = lp_75;
    (&kernelContext_206)->ext_0 = ext_78;
    (&kernelContext_206)->engine_contacts_0 = engine_contacts_75;
    (&kernelContext_206)->crush_0 = crush_75;
    (&kernelContext_206)->crush_rw_0 = crush_rw_75;
    (&kernelContext_206)->crush_tab_0 = crush_tab_75;
    (&kernelContext_206)->sw_0 = sw_75;
    threadgroup array<uint, int(1024)> g_scan_75;
    (&kernelContext_206)->g_scan_0 = &g_scan_75;
    threadgroup array<float, int(64)> g_il_best_75;
    (&kernelContext_206)->g_il_best_0 = &g_il_best_75;
    threadgroup array<float, int(256)> g_gi_x_75;
    (&kernelContext_206)->g_gi_x_0 = &g_gi_x_75;
    threadgroup array<float, int(256)> g_gi_m_75;
    (&kernelContext_206)->g_gi_m_0 = &g_gi_m_75;
    threadgroup array<uint, int(1280)> g_gi_lo_75;
    (&kernelContext_206)->g_gi_lo_0 = &g_gi_lo_75;
    threadgroup array<uint, int(1280)> g_gi_hi_75;
    (&kernelContext_206)->g_gi_hi_0 = &g_gi_hi_75;
    uint _S1414 = a_counters_1(&kernelContext_206);
    uint _S1415 = atomic_load_explicit((&kernelContext_206)->atom_0+_S1414, memory_order_relaxed);
    uint _S1416;
    if(_S1415 > 0U)
    {
        uint _S1417 = cs_rows_0(&kernelContext_206);
        uint _S1418 = groups_of_0(_S1417, 64U);
        _S1416 = _S1418;
    }
    else
    {
        _S1416 = 0U;
    }
    set_args_0(13U, _S1416, &kernelContext_206);
    return;
}

uint lp_anchor_0(uint r_28, uint side_7, KernelContext_0 thread* kernelContext_207)
{
    return 22U * kernelContext_207->params_0->chunk_count_0 + 7U * kernelContext_207->params_0->body_count_0 + kernelContext_207->params_0->chunk_count_0 + 2U * r_28 + side_7;
}

[[kernel]] void fr_cs_save(uint3 id_71 [[thread_position_in_grid]], FractureParams_0 constant* params_76 [[buffer(0)]], atomic<uint> device* atom_76 [[buffer(5)]], uint device* work_76 [[buffer(4)]], uint device* sort_76 [[buffer(11)]], packed_float4 device* loads_76 [[buffer(12)]], packed_float4 device* frames_76 [[buffer(6)]], packed_float4 device* bodies_76 [[buffer(7)]], packed_float4 device* chunks_76 [[buffer(1)]], Record_natural_0 device* manifolds_76 [[buffer(10)]], packed_uint4 device* bonds_76 [[buffer(2)]], uint device* args_76 [[buffer(13)]], uint device* info_76 [[buffer(15)]], ScanParams_0 constant* scan_76 [[buffer(14)]], packed_float4 device* parts_76 [[buffer(3)]], packed_float4 device* colliders_76 [[buffer(8)]], packed_uint4 device* collider_info_76 [[buffer(9)]], packed_float4 device* view_chunks_76 [[buffer(17)]], ViewParams_0 constant* view_76 [[buffer(16)]], packed_float4 device* objects_76 [[buffer(18)]], uint device* shot_bodies_76 [[buffer(20)]], float device* lines_76 [[buffer(19)]], packed_float4 device* geometry_76 [[buffer(21)]], packed_float4 device* shots_76 [[buffer(22)]], packed_float4 device* lp_76 [[buffer(24)]], packed_float4 device* ext_79 [[buffer(23)]], packed_float4 device* engine_contacts_76 [[buffer(25)]], CrushParams_0 constant* crush_76 [[buffer(28)]], packed_float4 device* crush_rw_76 [[buffer(27)]], packed_float4 device* crush_tab_76 [[buffer(26)]], packed_float4 device* sw_76 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_208;
    (&kernelContext_208)->params_0 = params_76;
    (&kernelContext_208)->atom_0 = atom_76;
    (&kernelContext_208)->work_0 = work_76;
    (&kernelContext_208)->sort_0 = sort_76;
    (&kernelContext_208)->loads_0 = loads_76;
    (&kernelContext_208)->frames_0 = frames_76;
    (&kernelContext_208)->bodies_0 = bodies_76;
    (&kernelContext_208)->chunks_0 = chunks_76;
    (&kernelContext_208)->manifolds_0 = manifolds_76;
    (&kernelContext_208)->bonds_0 = bonds_76;
    (&kernelContext_208)->args_0 = args_76;
    (&kernelContext_208)->info_0 = info_76;
    (&kernelContext_208)->scan_0 = scan_76;
    (&kernelContext_208)->parts_0 = parts_76;
    (&kernelContext_208)->colliders_0 = colliders_76;
    (&kernelContext_208)->collider_info_0 = collider_info_76;
    (&kernelContext_208)->view_chunks_0 = view_chunks_76;
    (&kernelContext_208)->view_0 = view_76;
    (&kernelContext_208)->objects_0 = objects_76;
    (&kernelContext_208)->shot_bodies_0 = shot_bodies_76;
    (&kernelContext_208)->lines_0 = lines_76;
    (&kernelContext_208)->geometry_0 = geometry_76;
    (&kernelContext_208)->shots_0 = shots_76;
    (&kernelContext_208)->lp_0 = lp_76;
    (&kernelContext_208)->ext_0 = ext_79;
    (&kernelContext_208)->engine_contacts_0 = engine_contacts_76;
    (&kernelContext_208)->crush_0 = crush_76;
    (&kernelContext_208)->crush_rw_0 = crush_rw_76;
    (&kernelContext_208)->crush_tab_0 = crush_tab_76;
    (&kernelContext_208)->sw_0 = sw_76;
    threadgroup array<uint, int(1024)> g_scan_76;
    (&kernelContext_208)->g_scan_0 = &g_scan_76;
    threadgroup array<float, int(64)> g_il_best_76;
    (&kernelContext_208)->g_il_best_0 = &g_il_best_76;
    threadgroup array<float, int(256)> g_gi_x_76;
    (&kernelContext_208)->g_gi_x_0 = &g_gi_x_76;
    threadgroup array<float, int(256)> g_gi_m_76;
    (&kernelContext_208)->g_gi_m_0 = &g_gi_m_76;
    threadgroup array<uint, int(1280)> g_gi_lo_76;
    (&kernelContext_208)->g_gi_lo_0 = &g_gi_lo_76;
    threadgroup array<uint, int(1280)> g_gi_hi_76;
    (&kernelContext_208)->g_gi_hi_0 = &g_gi_hi_76;
    uint r_29 = id_71.x;
    uint _S1419 = cs_rows_0(&kernelContext_208);
    if(r_29 >= _S1419)
    {
        return;
    }
    uint _S1420 = cs_row_0(r_29, &kernelContext_208);
    uint4 _S1421 = (as_type<uint4>((float4(*((&kernelContext_208)->engine_contacts_0+_S1420)) )));
    uint side_8 = 0U;
    for(;;)
    {
        if(side_8 < 2U)
        {
        }
        else
        {
            break;
        }
        float4 _S1422 = float4(0.0f) ;
        bool _S1423 = side_8 == 0U;
        uint col_1;
        if(_S1423)
        {
            col_1 = _S1421.x;
        }
        else
        {
            col_1 = _S1421.y;
        }
        uint k_52;
        if((_S1421.w) != 0U)
        {
            k_52 = (uint4(*((&kernelContext_208)->collider_info_0+2U * col_1)) ).x;
        }
        else
        {
            k_52 = 4294967295U;
        }
        bool _S1424;
        if(k_52 != 4294967295U)
        {
            _S1424 = k_52 < ((&kernelContext_208)->params_0->chunk_count_0);
        }
        else
        {
            _S1424 = false;
        }
        bool _S1425;
        if(_S1424)
        {
            uint _S1426 = body_of_0(k_52, &kernelContext_208);
            bool _S1427 = dirty_0(_S1426, &kernelContext_208);
            _S1425 = _S1427;
        }
        else
        {
            _S1425 = false;
        }
        float4 saved_0;
        if(_S1425)
        {
            uint _S1428 = body_of_0(k_52, &kernelContext_208);
            uint at_22 = 7U * _S1428;
            float3 anchor_0;
            if(_S1423)
            {
                anchor_0 = (float4(*((&kernelContext_208)->engine_contacts_0+(_S1420 + 2U))) ).xyz;
            }
            else
            {
                anchor_0 = (float4(*((&kernelContext_208)->engine_contacts_0+(_S1420 + 3U))) ).xyz;
            }
            float3 _S1429 = (float4(*((&kernelContext_208)->bodies_0+at_22)) ).xyz;
            thread Quat_0 _S1430 = quat_of_0(float4(*((&kernelContext_208)->bodies_0+(at_22 + 1U))) );
            float3 _S1431 = rotate_0(&_S1430, anchor_0);
            saved_0 = float4(_S1429 + _S1431, 1.0f);
        }
        else
        {
            saved_0 = _S1422;
        }
        uint _S1432 = lp_anchor_0(r_29, side_8, &kernelContext_208);
        *((&kernelContext_208)->lp_0+_S1432) = packed_float4(saved_0) ;
        side_8 = side_8 + 1U;
    }
    return;
}

[[kernel]] void fr_cs_clean(uint3 id_72 [[thread_position_in_grid]], FractureParams_0 constant* params_77 [[buffer(0)]], atomic<uint> device* atom_77 [[buffer(5)]], uint device* work_77 [[buffer(4)]], uint device* sort_77 [[buffer(11)]], packed_float4 device* loads_77 [[buffer(12)]], packed_float4 device* frames_77 [[buffer(6)]], packed_float4 device* bodies_77 [[buffer(7)]], packed_float4 device* chunks_77 [[buffer(1)]], Record_natural_0 device* manifolds_77 [[buffer(10)]], packed_uint4 device* bonds_77 [[buffer(2)]], uint device* args_77 [[buffer(13)]], uint device* info_77 [[buffer(15)]], ScanParams_0 constant* scan_77 [[buffer(14)]], packed_float4 device* parts_77 [[buffer(3)]], packed_float4 device* colliders_77 [[buffer(8)]], packed_uint4 device* collider_info_77 [[buffer(9)]], packed_float4 device* view_chunks_77 [[buffer(17)]], ViewParams_0 constant* view_77 [[buffer(16)]], packed_float4 device* objects_77 [[buffer(18)]], uint device* shot_bodies_77 [[buffer(20)]], float device* lines_77 [[buffer(19)]], packed_float4 device* geometry_77 [[buffer(21)]], packed_float4 device* shots_77 [[buffer(22)]], packed_float4 device* lp_77 [[buffer(24)]], packed_float4 device* ext_80 [[buffer(23)]], packed_float4 device* engine_contacts_77 [[buffer(25)]], CrushParams_0 constant* crush_77 [[buffer(28)]], packed_float4 device* crush_rw_77 [[buffer(27)]], packed_float4 device* crush_tab_77 [[buffer(26)]], packed_float4 device* sw_77 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_209;
    (&kernelContext_209)->params_0 = params_77;
    (&kernelContext_209)->atom_0 = atom_77;
    (&kernelContext_209)->work_0 = work_77;
    (&kernelContext_209)->sort_0 = sort_77;
    (&kernelContext_209)->loads_0 = loads_77;
    (&kernelContext_209)->frames_0 = frames_77;
    (&kernelContext_209)->bodies_0 = bodies_77;
    (&kernelContext_209)->chunks_0 = chunks_77;
    (&kernelContext_209)->manifolds_0 = manifolds_77;
    (&kernelContext_209)->bonds_0 = bonds_77;
    (&kernelContext_209)->args_0 = args_77;
    (&kernelContext_209)->info_0 = info_77;
    (&kernelContext_209)->scan_0 = scan_77;
    (&kernelContext_209)->parts_0 = parts_77;
    (&kernelContext_209)->colliders_0 = colliders_77;
    (&kernelContext_209)->collider_info_0 = collider_info_77;
    (&kernelContext_209)->view_chunks_0 = view_chunks_77;
    (&kernelContext_209)->view_0 = view_77;
    (&kernelContext_209)->objects_0 = objects_77;
    (&kernelContext_209)->shot_bodies_0 = shot_bodies_77;
    (&kernelContext_209)->lines_0 = lines_77;
    (&kernelContext_209)->geometry_0 = geometry_77;
    (&kernelContext_209)->shots_0 = shots_77;
    (&kernelContext_209)->lp_0 = lp_77;
    (&kernelContext_209)->ext_0 = ext_80;
    (&kernelContext_209)->engine_contacts_0 = engine_contacts_77;
    (&kernelContext_209)->crush_0 = crush_77;
    (&kernelContext_209)->crush_rw_0 = crush_rw_77;
    (&kernelContext_209)->crush_tab_0 = crush_tab_77;
    (&kernelContext_209)->sw_0 = sw_77;
    threadgroup array<uint, int(1024)> g_scan_77;
    (&kernelContext_209)->g_scan_0 = &g_scan_77;
    threadgroup array<float, int(64)> g_il_best_77;
    (&kernelContext_209)->g_il_best_0 = &g_il_best_77;
    threadgroup array<float, int(256)> g_gi_x_77;
    (&kernelContext_209)->g_gi_x_0 = &g_gi_x_77;
    threadgroup array<float, int(256)> g_gi_m_77;
    (&kernelContext_209)->g_gi_m_0 = &g_gi_m_77;
    threadgroup array<uint, int(1280)> g_gi_lo_77;
    (&kernelContext_209)->g_gi_lo_0 = &g_gi_lo_77;
    threadgroup array<uint, int(1280)> g_gi_hi_77;
    (&kernelContext_209)->g_gi_hi_0 = &g_gi_hi_77;
    uint _S1433 = id_72.x;
    uint _S1434 = a_counters_1(&kernelContext_209);
    uint _S1435 = atomic_load_explicit((&kernelContext_209)->atom_0+(_S1434 + 18U), memory_order_relaxed);
    if(_S1433 >= _S1435)
    {
        return;
    }
    uint _S1436 = w_cs_bodies_0(&kernelContext_209);
    uint _S1437 = a_cs_0(*((&kernelContext_209)->work_0+(_S1436 + _S1433)), &kernelContext_209);
    uint w_8 = 0U;
    for(;;)
    {
        if(w_8 < 12U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_209)->atom_0+(_S1437 + w_8), 0U, memory_order_relaxed);
        w_8 = w_8 + 1U;
    }
    return;
}

[[kernel]] void fr_cs_fix(uint3 id_73 [[thread_position_in_grid]], FractureParams_0 constant* params_78 [[buffer(0)]], atomic<uint> device* atom_78 [[buffer(5)]], uint device* work_78 [[buffer(4)]], uint device* sort_78 [[buffer(11)]], packed_float4 device* loads_78 [[buffer(12)]], packed_float4 device* frames_78 [[buffer(6)]], packed_float4 device* bodies_78 [[buffer(7)]], packed_float4 device* chunks_78 [[buffer(1)]], Record_natural_0 device* manifolds_78 [[buffer(10)]], packed_uint4 device* bonds_78 [[buffer(2)]], uint device* args_78 [[buffer(13)]], uint device* info_78 [[buffer(15)]], ScanParams_0 constant* scan_78 [[buffer(14)]], packed_float4 device* parts_78 [[buffer(3)]], packed_float4 device* colliders_78 [[buffer(8)]], packed_uint4 device* collider_info_78 [[buffer(9)]], packed_float4 device* view_chunks_78 [[buffer(17)]], ViewParams_0 constant* view_78 [[buffer(16)]], packed_float4 device* objects_78 [[buffer(18)]], uint device* shot_bodies_78 [[buffer(20)]], float device* lines_78 [[buffer(19)]], packed_float4 device* geometry_78 [[buffer(21)]], packed_float4 device* shots_78 [[buffer(22)]], packed_float4 device* lp_78 [[buffer(24)]], packed_float4 device* ext_81 [[buffer(23)]], packed_float4 device* engine_contacts_78 [[buffer(25)]], CrushParams_0 constant* crush_78 [[buffer(28)]], packed_float4 device* crush_rw_78 [[buffer(27)]], packed_float4 device* crush_tab_78 [[buffer(26)]], packed_float4 device* sw_78 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_210;
    (&kernelContext_210)->params_0 = params_78;
    (&kernelContext_210)->atom_0 = atom_78;
    (&kernelContext_210)->work_0 = work_78;
    (&kernelContext_210)->sort_0 = sort_78;
    (&kernelContext_210)->loads_0 = loads_78;
    (&kernelContext_210)->frames_0 = frames_78;
    (&kernelContext_210)->bodies_0 = bodies_78;
    (&kernelContext_210)->chunks_0 = chunks_78;
    (&kernelContext_210)->manifolds_0 = manifolds_78;
    (&kernelContext_210)->bonds_0 = bonds_78;
    (&kernelContext_210)->args_0 = args_78;
    (&kernelContext_210)->info_0 = info_78;
    (&kernelContext_210)->scan_0 = scan_78;
    (&kernelContext_210)->parts_0 = parts_78;
    (&kernelContext_210)->colliders_0 = colliders_78;
    (&kernelContext_210)->collider_info_0 = collider_info_78;
    (&kernelContext_210)->view_chunks_0 = view_chunks_78;
    (&kernelContext_210)->view_0 = view_78;
    (&kernelContext_210)->objects_0 = objects_78;
    (&kernelContext_210)->shot_bodies_0 = shot_bodies_78;
    (&kernelContext_210)->lines_0 = lines_78;
    (&kernelContext_210)->geometry_0 = geometry_78;
    (&kernelContext_210)->shots_0 = shots_78;
    (&kernelContext_210)->lp_0 = lp_78;
    (&kernelContext_210)->ext_0 = ext_81;
    (&kernelContext_210)->engine_contacts_0 = engine_contacts_78;
    (&kernelContext_210)->crush_0 = crush_78;
    (&kernelContext_210)->crush_rw_0 = crush_rw_78;
    (&kernelContext_210)->crush_tab_0 = crush_tab_78;
    (&kernelContext_210)->sw_0 = sw_78;
    threadgroup array<uint, int(1024)> g_scan_78;
    (&kernelContext_210)->g_scan_0 = &g_scan_78;
    threadgroup array<float, int(64)> g_il_best_78;
    (&kernelContext_210)->g_il_best_0 = &g_il_best_78;
    threadgroup array<float, int(256)> g_gi_x_78;
    (&kernelContext_210)->g_gi_x_0 = &g_gi_x_78;
    threadgroup array<float, int(256)> g_gi_m_78;
    (&kernelContext_210)->g_gi_m_0 = &g_gi_m_78;
    threadgroup array<uint, int(1280)> g_gi_lo_78;
    (&kernelContext_210)->g_gi_lo_0 = &g_gi_lo_78;
    threadgroup array<uint, int(1280)> g_gi_hi_78;
    (&kernelContext_210)->g_gi_hi_0 = &g_gi_hi_78;
    uint r_30 = id_73.x;
    uint _S1438 = cs_rows_0(&kernelContext_210);
    if(r_30 >= _S1438)
    {
        return;
    }
    uint _S1439 = cs_row_0(r_30, &kernelContext_210);
    uint4 _S1440 = (as_type<uint4>((float4(*((&kernelContext_210)->engine_contacts_0+_S1439)) )));
    bool moved_0 = false;
    uint side_9 = 0U;
    for(;;)
    {
        if(side_9 < 2U)
        {
        }
        else
        {
            break;
        }
        uint _S1441 = lp_anchor_0(r_30, side_9, &kernelContext_210);
        float4 _S1442 = float4(*((&kernelContext_210)->lp_0+_S1441)) ;
        if((_S1442.w) == 0.0f)
        {
            side_9 = side_9 + 1U;
            continue;
        }
        uint col_2;
        if(side_9 == 0U)
        {
            col_2 = _S1440.x;
        }
        else
        {
            col_2 = _S1440.y;
        }
        uint at_23 = 7U * (as_type<uint>(((float4(*((&kernelContext_210)->colliders_0+4U * col_2)) ).x)));
        thread Quat_0 _S1443 = quat_of_0(float4(*((&kernelContext_210)->bodies_0+(at_23 + 1U))) );
        Quat_0 _S1444 = conj_0(&_S1443);
        float3 _S1445 = _S1442.xyz - (float4(*((&kernelContext_210)->bodies_0+at_23)) ).xyz;
        thread Quat_0 _S1446 = _S1444;
        float3 _S1447 = rotate_0(&_S1446, _S1445);
        (*((&kernelContext_210)->engine_contacts_0+(_S1439 + 2U + side_9))).xyz = _S1447;
        moved_0 = true;
        side_9 = side_9 + 1U;
    }
    if(moved_0)
    {
        (*((&kernelContext_210)->engine_contacts_0+(_S1439 + 4U)))[int(3)] = 0.0f;
        (*((&kernelContext_210)->engine_contacts_0+(_S1439 + 5U)))[int(3)] = 0.0f;
        uint _S1448 = _S1439 + 6U;
        *((&kernelContext_210)->engine_contacts_0+_S1448) = packed_float4(float4(1.0f, 1.0f, 0.0f, (float4(*((&kernelContext_210)->engine_contacts_0+_S1448)) ).w)) ;
        (*((&kernelContext_210)->engine_contacts_0+(_S1439 + 7U)))[int(1)] = 0.0f;
    }
    return;
}

[[kernel]] void fr_cs_count(uint3 id_74 [[thread_position_in_grid]], FractureParams_0 constant* params_79 [[buffer(0)]], atomic<uint> device* atom_79 [[buffer(5)]], uint device* work_79 [[buffer(4)]], uint device* sort_79 [[buffer(11)]], packed_float4 device* loads_79 [[buffer(12)]], packed_float4 device* frames_79 [[buffer(6)]], packed_float4 device* bodies_79 [[buffer(7)]], packed_float4 device* chunks_79 [[buffer(1)]], Record_natural_0 device* manifolds_79 [[buffer(10)]], packed_uint4 device* bonds_79 [[buffer(2)]], uint device* args_79 [[buffer(13)]], uint device* info_79 [[buffer(15)]], ScanParams_0 constant* scan_79 [[buffer(14)]], packed_float4 device* parts_79 [[buffer(3)]], packed_float4 device* colliders_79 [[buffer(8)]], packed_uint4 device* collider_info_79 [[buffer(9)]], packed_float4 device* view_chunks_79 [[buffer(17)]], ViewParams_0 constant* view_79 [[buffer(16)]], packed_float4 device* objects_79 [[buffer(18)]], uint device* shot_bodies_79 [[buffer(20)]], float device* lines_79 [[buffer(19)]], packed_float4 device* geometry_79 [[buffer(21)]], packed_float4 device* shots_79 [[buffer(22)]], packed_float4 device* lp_79 [[buffer(24)]], packed_float4 device* ext_82 [[buffer(23)]], packed_float4 device* engine_contacts_79 [[buffer(25)]], CrushParams_0 constant* crush_79 [[buffer(28)]], packed_float4 device* crush_rw_79 [[buffer(27)]], packed_float4 device* crush_tab_79 [[buffer(26)]], packed_float4 device* sw_79 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_211;
    (&kernelContext_211)->params_0 = params_79;
    (&kernelContext_211)->atom_0 = atom_79;
    (&kernelContext_211)->work_0 = work_79;
    (&kernelContext_211)->sort_0 = sort_79;
    (&kernelContext_211)->loads_0 = loads_79;
    (&kernelContext_211)->frames_0 = frames_79;
    (&kernelContext_211)->bodies_0 = bodies_79;
    (&kernelContext_211)->chunks_0 = chunks_79;
    (&kernelContext_211)->manifolds_0 = manifolds_79;
    (&kernelContext_211)->bonds_0 = bonds_79;
    (&kernelContext_211)->args_0 = args_79;
    (&kernelContext_211)->info_0 = info_79;
    (&kernelContext_211)->scan_0 = scan_79;
    (&kernelContext_211)->parts_0 = parts_79;
    (&kernelContext_211)->colliders_0 = colliders_79;
    (&kernelContext_211)->collider_info_0 = collider_info_79;
    (&kernelContext_211)->view_chunks_0 = view_chunks_79;
    (&kernelContext_211)->view_0 = view_79;
    (&kernelContext_211)->objects_0 = objects_79;
    (&kernelContext_211)->shot_bodies_0 = shot_bodies_79;
    (&kernelContext_211)->lines_0 = lines_79;
    (&kernelContext_211)->geometry_0 = geometry_79;
    (&kernelContext_211)->shots_0 = shots_79;
    (&kernelContext_211)->lp_0 = lp_79;
    (&kernelContext_211)->ext_0 = ext_82;
    (&kernelContext_211)->engine_contacts_0 = engine_contacts_79;
    (&kernelContext_211)->crush_0 = crush_79;
    (&kernelContext_211)->crush_rw_0 = crush_rw_79;
    (&kernelContext_211)->crush_tab_0 = crush_tab_79;
    (&kernelContext_211)->sw_0 = sw_79;
    threadgroup array<uint, int(1024)> g_scan_79;
    (&kernelContext_211)->g_scan_0 = &g_scan_79;
    threadgroup array<float, int(64)> g_il_best_79;
    (&kernelContext_211)->g_il_best_0 = &g_il_best_79;
    threadgroup array<float, int(256)> g_gi_x_79;
    (&kernelContext_211)->g_gi_x_0 = &g_gi_x_79;
    threadgroup array<float, int(256)> g_gi_m_79;
    (&kernelContext_211)->g_gi_m_0 = &g_gi_m_79;
    threadgroup array<uint, int(1280)> g_gi_lo_79;
    (&kernelContext_211)->g_gi_lo_0 = &g_gi_lo_79;
    threadgroup array<uint, int(1280)> g_gi_hi_79;
    (&kernelContext_211)->g_gi_hi_0 = &g_gi_hi_79;
    uint k_53 = id_74.x;
    if(k_53 >= (params_79->chunk_count_0))
    {
        return;
    }
    uint _S1449 = body_of_0(k_53, &kernelContext_211);
    bool _S1450 = cs_struck_1(_S1449, &kernelContext_211);
    if(!_S1450)
    {
        return;
    }
    uint _S1451 = a_cs_0(_S1449, &kernelContext_211);
    uint _S1452 = atomic_fetch_max_explicit((&kernelContext_211)->atom_0+(_S1451 + 3U), ~k_53, memory_order_relaxed);
    if(((&kernelContext_211)->info_0[k_53] & 1U) != 0U)
    {
        atomic_store_explicit((&kernelContext_211)->atom_0+(_S1451 + 4U), 1U, memory_order_relaxed);
    }
    uint _S1453 = atomic_fetch_add_explicit((&kernelContext_211)->atom_0+(_S1451 + 5U), 1U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_cs_base(uint3 id_75 [[thread_position_in_grid]], FractureParams_0 constant* params_80 [[buffer(0)]], atomic<uint> device* atom_80 [[buffer(5)]], uint device* work_80 [[buffer(4)]], uint device* sort_80 [[buffer(11)]], packed_float4 device* loads_80 [[buffer(12)]], packed_float4 device* frames_80 [[buffer(6)]], packed_float4 device* bodies_80 [[buffer(7)]], packed_float4 device* chunks_80 [[buffer(1)]], Record_natural_0 device* manifolds_80 [[buffer(10)]], packed_uint4 device* bonds_80 [[buffer(2)]], uint device* args_80 [[buffer(13)]], uint device* info_80 [[buffer(15)]], ScanParams_0 constant* scan_80 [[buffer(14)]], packed_float4 device* parts_80 [[buffer(3)]], packed_float4 device* colliders_80 [[buffer(8)]], packed_uint4 device* collider_info_80 [[buffer(9)]], packed_float4 device* view_chunks_80 [[buffer(17)]], ViewParams_0 constant* view_80 [[buffer(16)]], packed_float4 device* objects_80 [[buffer(18)]], uint device* shot_bodies_80 [[buffer(20)]], float device* lines_80 [[buffer(19)]], packed_float4 device* geometry_80 [[buffer(21)]], packed_float4 device* shots_80 [[buffer(22)]], packed_float4 device* lp_80 [[buffer(24)]], packed_float4 device* ext_83 [[buffer(23)]], packed_float4 device* engine_contacts_80 [[buffer(25)]], CrushParams_0 constant* crush_80 [[buffer(28)]], packed_float4 device* crush_rw_80 [[buffer(27)]], packed_float4 device* crush_tab_80 [[buffer(26)]], packed_float4 device* sw_80 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_212;
    (&kernelContext_212)->params_0 = params_80;
    (&kernelContext_212)->atom_0 = atom_80;
    (&kernelContext_212)->work_0 = work_80;
    (&kernelContext_212)->sort_0 = sort_80;
    (&kernelContext_212)->loads_0 = loads_80;
    (&kernelContext_212)->frames_0 = frames_80;
    (&kernelContext_212)->bodies_0 = bodies_80;
    (&kernelContext_212)->chunks_0 = chunks_80;
    (&kernelContext_212)->manifolds_0 = manifolds_80;
    (&kernelContext_212)->bonds_0 = bonds_80;
    (&kernelContext_212)->args_0 = args_80;
    (&kernelContext_212)->info_0 = info_80;
    (&kernelContext_212)->scan_0 = scan_80;
    (&kernelContext_212)->parts_0 = parts_80;
    (&kernelContext_212)->colliders_0 = colliders_80;
    (&kernelContext_212)->collider_info_0 = collider_info_80;
    (&kernelContext_212)->view_chunks_0 = view_chunks_80;
    (&kernelContext_212)->view_0 = view_80;
    (&kernelContext_212)->objects_0 = objects_80;
    (&kernelContext_212)->shot_bodies_0 = shot_bodies_80;
    (&kernelContext_212)->lines_0 = lines_80;
    (&kernelContext_212)->geometry_0 = geometry_80;
    (&kernelContext_212)->shots_0 = shots_80;
    (&kernelContext_212)->lp_0 = lp_80;
    (&kernelContext_212)->ext_0 = ext_83;
    (&kernelContext_212)->engine_contacts_0 = engine_contacts_80;
    (&kernelContext_212)->crush_0 = crush_80;
    (&kernelContext_212)->crush_rw_0 = crush_rw_80;
    (&kernelContext_212)->crush_tab_0 = crush_tab_80;
    (&kernelContext_212)->sw_0 = sw_80;
    threadgroup array<uint, int(1024)> g_scan_80;
    (&kernelContext_212)->g_scan_0 = &g_scan_80;
    threadgroup array<float, int(64)> g_il_best_80;
    (&kernelContext_212)->g_il_best_0 = &g_il_best_80;
    threadgroup array<float, int(256)> g_gi_x_80;
    (&kernelContext_212)->g_gi_x_0 = &g_gi_x_80;
    threadgroup array<float, int(256)> g_gi_m_80;
    (&kernelContext_212)->g_gi_m_0 = &g_gi_m_80;
    threadgroup array<uint, int(1280)> g_gi_lo_80;
    (&kernelContext_212)->g_gi_lo_0 = &g_gi_lo_80;
    threadgroup array<uint, int(1280)> g_gi_hi_80;
    (&kernelContext_212)->g_gi_hi_0 = &g_gi_hi_80;
    uint _S1454 = id_75.x;
    uint _S1455 = a_counters_1(&kernelContext_212);
    uint _S1456 = atomic_load_explicit((&kernelContext_212)->atom_0+(_S1455 + 18U), memory_order_relaxed);
    if(_S1454 >= _S1456)
    {
        return;
    }
    uint _S1457 = w_cs_bodies_0(&kernelContext_212);
    uint _S1458 = a_cs_0(*((&kernelContext_212)->work_0+(_S1457 + _S1454)), &kernelContext_212);
    atomic<uint> device* _S1459 = (&kernelContext_212)->atom_0+(_S1458 + 6U);
    atomic<uint> device* _S1460 = (&kernelContext_212)->atom_0+(_S1455 + 19U);
    uint _S1461 = atomic_load_explicit((&kernelContext_212)->atom_0+(_S1458 + 5U), memory_order_relaxed);
    uint _S1462 = atomic_fetch_add_explicit(_S1460, _S1461, memory_order_relaxed);
    atomic_store_explicit(_S1459, _S1462, memory_order_relaxed);
    return;
}

[[kernel]] void fr_cs_collect(uint3 id_76 [[thread_position_in_grid]], FractureParams_0 constant* params_81 [[buffer(0)]], atomic<uint> device* atom_81 [[buffer(5)]], uint device* work_81 [[buffer(4)]], uint device* sort_81 [[buffer(11)]], packed_float4 device* loads_81 [[buffer(12)]], packed_float4 device* frames_81 [[buffer(6)]], packed_float4 device* bodies_81 [[buffer(7)]], packed_float4 device* chunks_81 [[buffer(1)]], Record_natural_0 device* manifolds_81 [[buffer(10)]], packed_uint4 device* bonds_81 [[buffer(2)]], uint device* args_81 [[buffer(13)]], uint device* info_81 [[buffer(15)]], ScanParams_0 constant* scan_81 [[buffer(14)]], packed_float4 device* parts_81 [[buffer(3)]], packed_float4 device* colliders_81 [[buffer(8)]], packed_uint4 device* collider_info_81 [[buffer(9)]], packed_float4 device* view_chunks_81 [[buffer(17)]], ViewParams_0 constant* view_81 [[buffer(16)]], packed_float4 device* objects_81 [[buffer(18)]], uint device* shot_bodies_81 [[buffer(20)]], float device* lines_81 [[buffer(19)]], packed_float4 device* geometry_81 [[buffer(21)]], packed_float4 device* shots_81 [[buffer(22)]], packed_float4 device* lp_81 [[buffer(24)]], packed_float4 device* ext_84 [[buffer(23)]], packed_float4 device* engine_contacts_81 [[buffer(25)]], CrushParams_0 constant* crush_81 [[buffer(28)]], packed_float4 device* crush_rw_81 [[buffer(27)]], packed_float4 device* crush_tab_81 [[buffer(26)]], packed_float4 device* sw_81 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_213;
    (&kernelContext_213)->params_0 = params_81;
    (&kernelContext_213)->atom_0 = atom_81;
    (&kernelContext_213)->work_0 = work_81;
    (&kernelContext_213)->sort_0 = sort_81;
    (&kernelContext_213)->loads_0 = loads_81;
    (&kernelContext_213)->frames_0 = frames_81;
    (&kernelContext_213)->bodies_0 = bodies_81;
    (&kernelContext_213)->chunks_0 = chunks_81;
    (&kernelContext_213)->manifolds_0 = manifolds_81;
    (&kernelContext_213)->bonds_0 = bonds_81;
    (&kernelContext_213)->args_0 = args_81;
    (&kernelContext_213)->info_0 = info_81;
    (&kernelContext_213)->scan_0 = scan_81;
    (&kernelContext_213)->parts_0 = parts_81;
    (&kernelContext_213)->colliders_0 = colliders_81;
    (&kernelContext_213)->collider_info_0 = collider_info_81;
    (&kernelContext_213)->view_chunks_0 = view_chunks_81;
    (&kernelContext_213)->view_0 = view_81;
    (&kernelContext_213)->objects_0 = objects_81;
    (&kernelContext_213)->shot_bodies_0 = shot_bodies_81;
    (&kernelContext_213)->lines_0 = lines_81;
    (&kernelContext_213)->geometry_0 = geometry_81;
    (&kernelContext_213)->shots_0 = shots_81;
    (&kernelContext_213)->lp_0 = lp_81;
    (&kernelContext_213)->ext_0 = ext_84;
    (&kernelContext_213)->engine_contacts_0 = engine_contacts_81;
    (&kernelContext_213)->crush_0 = crush_81;
    (&kernelContext_213)->crush_rw_0 = crush_rw_81;
    (&kernelContext_213)->crush_tab_0 = crush_tab_81;
    (&kernelContext_213)->sw_0 = sw_81;
    threadgroup array<uint, int(1024)> g_scan_81;
    (&kernelContext_213)->g_scan_0 = &g_scan_81;
    threadgroup array<float, int(64)> g_il_best_81;
    (&kernelContext_213)->g_il_best_0 = &g_il_best_81;
    threadgroup array<float, int(256)> g_gi_x_81;
    (&kernelContext_213)->g_gi_x_0 = &g_gi_x_81;
    threadgroup array<float, int(256)> g_gi_m_81;
    (&kernelContext_213)->g_gi_m_0 = &g_gi_m_81;
    threadgroup array<uint, int(1280)> g_gi_lo_81;
    (&kernelContext_213)->g_gi_lo_0 = &g_gi_lo_81;
    threadgroup array<uint, int(1280)> g_gi_hi_81;
    (&kernelContext_213)->g_gi_hi_0 = &g_gi_hi_81;
    uint k_54 = id_76.x;
    if(k_54 >= (params_81->chunk_count_0))
    {
        return;
    }
    uint _S1463 = body_of_0(k_54, &kernelContext_213);
    bool _S1464 = cs_struck_1(_S1463, &kernelContext_213);
    if(!_S1464)
    {
        return;
    }
    uint _S1465 = w_cs_list_0(&kernelContext_213);
    uint _S1466 = a_cs_0(_S1463, &kernelContext_213);
    uint _S1467 = atomic_load_explicit((&kernelContext_213)->atom_0+(_S1466 + 6U), memory_order_relaxed);
    uint _S1468 = _S1465 + _S1467;
    uint _S1469 = atomic_fetch_add_explicit((&kernelContext_213)->atom_0+(_S1466 + 7U), 1U, memory_order_relaxed);
    *((&kernelContext_213)->work_0+(_S1468 + _S1469)) = k_54;
    return;
}

void cs_load_0(uint k_55, uint s_22, KernelContext_0 thread* kernelContext_214)
{
    uint _S1470 = a_cs_0(s_22, kernelContext_214);
    uint _S1471 = atomic_load_explicit(kernelContext_214->atom_0+(_S1470 + 4U), memory_order_relaxed);
    bool supported_1 = _S1471 != 0U;
    bool fixed_2;
    if((kernelContext_214->info_0[k_55] & 1U) != 0U)
    {
        fixed_2 = true;
    }
    else
    {
        if(!supported_1)
        {
            uint _S1472 = atomic_load_explicit(kernelContext_214->atom_0+(_S1470 + 3U), memory_order_relaxed);
            fixed_2 = (~_S1472) == k_55;
        }
        else
        {
            fixed_2 = false;
        }
    }
    uint _S1473 = lp_body_0(s_22, kernelContext_214);
    float4 _S1474 = float4(*(kernelContext_214->lp_0+(_S1473 + 2U))) ;
    float4 _S1475 = float4(*(kernelContext_214->lp_0+(_S1473 + 3U))) ;
    uint _S1476 = 7U * s_22;
    thread Quat_0 q_32;
    thread float3 origin_8;
    structure_pose_0(s_22, _S1476, &q_32, &origin_8, kernelContext_214);
    thread Quat_0 _S1477 = q_32;
    Quat_0 _S1478 = conj_0(&_S1477);
    float3 _S1479 = _S1475.xyz * float3(_S1474.w) ;
    thread Quat_0 _S1480 = _S1478;
    float3 _S1481 = rotate_0(&_S1480, _S1479);
    float3 _S1482 = _S1474.xyz - origin_8;
    thread Quat_0 _S1483 = _S1478;
    float3 _S1484 = rotate_0(&_S1483, _S1482);
    uint _S1485 = 4U * k_55;
    float4 _S1486 = float4(*(kernelContext_214->chunks_0+_S1485)) ;
    float3 _S1487 = float3(0.0f) ;
    uint _S1488 = atomic_load_explicit(kernelContext_214->atom_0+(_S1470 + 1U), memory_order_relaxed);
    float3 f_13;
    float3 t_14;
    if(_S1488 == (k_55 + 1U))
    {
        float3 _S1489 = cross(_S1484 - _S1486.xyz, _S1481);
        f_13 = _S1481;
        t_14 = _S1489;
    }
    else
    {
        f_13 = _S1487;
        t_14 = _S1487;
    }
    float inv_mass_7 = (float4(*(kernelContext_214->bodies_0+_S1476)) ).w;
    bool _S1490;
    if(!supported_1)
    {
        _S1490 = inv_mass_7 > 0.0f;
    }
    else
    {
        _S1490 = false;
    }
    if(_S1490)
    {
        uint _S1491 = 2U * s_22;
        float3 com_2 = (float4(*(kernelContext_214->frames_0+_S1491)) ).xyz;
        Quat_0 p_22 = quat_of_0(float4(*(kernelContext_214->frames_0+(_S1491 + 1U))) );
        float3 _S1492 = (float4(*(kernelContext_214->bodies_0+(_S1476 + 2U))) ).xyz;
        thread Quat_0 _S1493 = p_22;
        Quat_0 _S1494 = conj_0(&_S1493);
        float3 _S1495 = cross(_S1484 - com_2, _S1481);
        thread Quat_0 _S1496 = _S1494;
        float3 _S1497 = rotate_0(&_S1496, _S1495);
        float3 _S1498 = _S1492 * _S1497;
        thread Quat_0 _S1499 = p_22;
        float3 _S1500 = rotate_0(&_S1499, _S1498);
        float4 _S1501 = float4(*(kernelContext_214->chunks_0+(_S1485 + 1U))) ;
        float4 _S1502 = float4(*(kernelContext_214->chunks_0+(_S1485 + 2U))) ;
        float _S1503 = _S1500.x;
        float _S1504 = _S1501.w;
        float _S1505 = _S1500.y;
        float _S1506 = _S1502.x;
        float _S1507 = _S1500.z;
        float _S1508 = _S1502.y;
        float3 t_15 = t_14 - float3(_S1501.x * _S1503 + _S1504 * _S1505 + _S1506 * _S1507, _S1504 * _S1503 + _S1501.y * _S1505 + _S1508 * _S1507, _S1506 * _S1503 + _S1508 * _S1505 + _S1501.z * _S1507);
        f_13 = f_13 - float3(_S1486.w)  * (_S1481 * float3(inv_mass_7)  + cross(_S1500, _S1486.xyz - com_2));
        t_14 = t_15;
    }
    uint _S1509 = st_f_0(k_55, 14U);
    packed_float4 device* _S1510 = kernelContext_214->lp_0+_S1509;
    float _S1511;
    if(fixed_2)
    {
        _S1511 = 1.0f;
    }
    else
    {
        _S1511 = 0.0f;
    }
    *_S1510 = packed_float4(float4(f_13, _S1511)) ;
    *(kernelContext_214->lp_0+(_S1509 + 1U)) = packed_float4(float4(t_14, 0.0f)) ;
    uint c_27 = 0U;
    for(;;)
    {
        if(c_27 < 2U)
        {
        }
        else
        {
            break;
        }
        uint _S1512 = st_x_0(k_55, 14U, c_27);
        packed_float4 _S1513 = packed_float4(float4(0.0f) ) ;
        *(kernelContext_214->lp_0+_S1512) = _S1513;
        *(kernelContext_214->lp_0+(_S1512 + 1U)) = _S1513;
        c_27 = c_27 + 1U;
    }
    uint _S1514 = st_d_0(k_55, 14U);
    packed_float4 _S1515 = packed_float4(float4(0.0f) ) ;
    *(kernelContext_214->lp_0+_S1514) = _S1515;
    *(kernelContext_214->lp_0+(_S1514 + 1U)) = _S1515;
    return;
}

void cs_break_0(uint i_25, uint s_23, KernelContext_0 thread* kernelContext_215)
{
    uint4 _S1516 = uint4(*(kernelContext_215->bonds_0+i_25)) ;
    LpBond_0 _S1517 = lp_bond_0(i_25, kernelContext_215);
    uint _S1518 = _S1516.x;
    uint _S1519 = _S1516.y;
    thread LpBond_0 _S1520 = _S1517;
    thread float3 q_lin_6;
    thread float3 q_ang_6;
    st_force_0(&_S1520, _S1518, _S1519, 14U, 0U, &q_lin_6, &q_ang_6, kernelContext_215);
    if((kernelContext_215->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1521 = _S1517;
        thread float3 b_lin_0;
        thread float3 b_ang_0;
        lp_force_0(&_S1521, _S1518, _S1519, 0U, &b_lin_0, &b_ang_0, kernelContext_215);
        q_lin_6 = q_lin_6 + b_lin_0;
        q_ang_6 = q_ang_6 + b_ang_0;
    }
    thread JointBond_0 _S1522 = _S1517.law_0;
    Measures_0 _S1523 = stress_measures_0(&_S1522, q_lin_6, q_ang_6);
    JointMaterial_0 _S1524 = lp_material_0(_S1517.law_0.ids_3.x, kernelContext_215);
    float _S1525 = _S1517.law_0.geom1_0.w;
    thread JointMaterial_0 _S1526 = _S1524;
    thread JointBond_0 _S1527 = _S1517.law_0;
    thread Measures_0 _S1528 = _S1523;
    float4 _S1529 = failure_indices_0(&_S1526, &_S1527, &_S1528, _S1525);
    if((max(max(_S1529.x, _S1529.y), max(_S1529.z, _S1529.w))) >= 1.0f)
    {
        uint _S1530 = w_alive_0(kernelContext_215);
        *(kernelContext_215->work_0+(_S1530 + i_25)) = 0U;
        uint _S1531 = a_dirty_0(kernelContext_215);
        uint _S1532 = atomic_fetch_or_explicit(kernelContext_215->atom_0+(_S1531 + s_23), 1U, memory_order_relaxed);
        uint _S1533 = a_counters_1(kernelContext_215);
        uint _S1534 = atomic_fetch_add_explicit(kernelContext_215->atom_0+_S1533, 1U, memory_order_relaxed);
        uint _S1535 = atomic_fetch_add_explicit(kernelContext_215->atom_0+(_S1533 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_25, kernelContext_215);
        uint _S1536 = atomic_fetch_add_explicit(kernelContext_215->atom_0+(_S1533 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_cs_solve(uint3 group_3 [[threadgroup_position_in_grid]], uint3 thread_6 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_82 [[buffer(0)]], atomic<uint> device* atom_82 [[buffer(5)]], uint device* work_82 [[buffer(4)]], uint device* sort_82 [[buffer(11)]], packed_float4 device* loads_82 [[buffer(12)]], packed_float4 device* frames_82 [[buffer(6)]], packed_float4 device* bodies_82 [[buffer(7)]], packed_float4 device* chunks_82 [[buffer(1)]], Record_natural_0 device* manifolds_82 [[buffer(10)]], packed_uint4 device* bonds_82 [[buffer(2)]], uint device* args_82 [[buffer(13)]], uint device* info_82 [[buffer(15)]], ScanParams_0 constant* scan_82 [[buffer(14)]], packed_float4 device* parts_82 [[buffer(3)]], packed_float4 device* colliders_82 [[buffer(8)]], packed_uint4 device* collider_info_82 [[buffer(9)]], packed_float4 device* view_chunks_82 [[buffer(17)]], ViewParams_0 constant* view_82 [[buffer(16)]], packed_float4 device* objects_82 [[buffer(18)]], uint device* shot_bodies_82 [[buffer(20)]], float device* lines_82 [[buffer(19)]], packed_float4 device* geometry_82 [[buffer(21)]], packed_float4 device* shots_82 [[buffer(22)]], packed_float4 device* lp_82 [[buffer(24)]], packed_float4 device* ext_85 [[buffer(23)]], packed_float4 device* engine_contacts_82 [[buffer(25)]], CrushParams_0 constant* crush_82 [[buffer(28)]], packed_float4 device* crush_rw_82 [[buffer(27)]], packed_float4 device* crush_tab_82 [[buffer(26)]], packed_float4 device* sw_82 [[buffer(29)]])
{
    bool _S1537;
    uint j3_0;
    thread KernelContext_0 kernelContext_216;
    (&kernelContext_216)->params_0 = params_82;
    (&kernelContext_216)->atom_0 = atom_82;
    (&kernelContext_216)->work_0 = work_82;
    (&kernelContext_216)->sort_0 = sort_82;
    (&kernelContext_216)->loads_0 = loads_82;
    (&kernelContext_216)->frames_0 = frames_82;
    (&kernelContext_216)->bodies_0 = bodies_82;
    (&kernelContext_216)->chunks_0 = chunks_82;
    (&kernelContext_216)->manifolds_0 = manifolds_82;
    (&kernelContext_216)->bonds_0 = bonds_82;
    (&kernelContext_216)->args_0 = args_82;
    (&kernelContext_216)->info_0 = info_82;
    (&kernelContext_216)->scan_0 = scan_82;
    (&kernelContext_216)->parts_0 = parts_82;
    (&kernelContext_216)->colliders_0 = colliders_82;
    (&kernelContext_216)->collider_info_0 = collider_info_82;
    (&kernelContext_216)->view_chunks_0 = view_chunks_82;
    (&kernelContext_216)->view_0 = view_82;
    (&kernelContext_216)->objects_0 = objects_82;
    (&kernelContext_216)->shot_bodies_0 = shot_bodies_82;
    (&kernelContext_216)->lines_0 = lines_82;
    (&kernelContext_216)->geometry_0 = geometry_82;
    (&kernelContext_216)->shots_0 = shots_82;
    (&kernelContext_216)->lp_0 = lp_82;
    (&kernelContext_216)->ext_0 = ext_85;
    (&kernelContext_216)->engine_contacts_0 = engine_contacts_82;
    (&kernelContext_216)->crush_0 = crush_82;
    (&kernelContext_216)->crush_rw_0 = crush_rw_82;
    (&kernelContext_216)->crush_tab_0 = crush_tab_82;
    (&kernelContext_216)->sw_0 = sw_82;
    threadgroup array<uint, int(1024)> g_scan_82;
    (&kernelContext_216)->g_scan_0 = &g_scan_82;
    threadgroup array<float, int(64)> g_il_best_82;
    (&kernelContext_216)->g_il_best_0 = &g_il_best_82;
    threadgroup array<float, int(256)> g_gi_x_82;
    (&kernelContext_216)->g_gi_x_0 = &g_gi_x_82;
    threadgroup array<float, int(256)> g_gi_m_82;
    (&kernelContext_216)->g_gi_m_0 = &g_gi_m_82;
    threadgroup array<uint, int(1280)> g_gi_lo_82;
    (&kernelContext_216)->g_gi_lo_0 = &g_gi_lo_82;
    threadgroup array<uint, int(1280)> g_gi_hi_82;
    (&kernelContext_216)->g_gi_hi_0 = &g_gi_hi_82;
    uint _S1538 = w_cs_bodies_0(&kernelContext_216);
    uint device* _S1539 = (&kernelContext_216)->work_0+(_S1538 + group_3.x);
    uint s_24 = *_S1539;
    uint t_16 = thread_6.x;
    uint _S1540 = a_cs_0(*_S1539, &kernelContext_216);
    uint _S1541 = atomic_load_explicit((&kernelContext_216)->atom_0+(_S1540 + 6U), memory_order_relaxed);
    uint _S1542 = atomic_load_explicit((&kernelContext_216)->atom_0+(_S1540 + 5U), memory_order_relaxed);
    uint j_12 = t_16;
    for(;;)
    {
        if(j_12 < _S1542)
        {
        }
        else
        {
            break;
        }
        uint _S1543 = w_cs_list_0(&kernelContext_216);
        cs_load_0(*((&kernelContext_216)->work_0+(_S1543 + _S1541 + j_12)), s_24, &kernelContext_216);
        j_12 = j_12 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint j2_1 = t_16;
    for(;;)
    {
        if(j2_1 < _S1542)
        {
        }
        else
        {
            break;
        }
        uint _S1544 = w_cs_list_0(&kernelContext_216);
        uint device* _S1545 = (&kernelContext_216)->work_0+(_S1544 + _S1541 + j2_1);
        uint k_56 = *_S1545;
        uint _S1546 = st_f_0(*_S1545, 14U);
        if(((float4(*((&kernelContext_216)->lp_0+_S1546)) ).w) == 0.0f)
        {
            bool _S1547 = lp_factor_0(k_56, &kernelContext_216);
            _S1537 = !_S1547;
        }
        else
        {
            _S1537 = false;
        }
        if(_S1537)
        {
            (*((&kernelContext_216)->lp_0+_S1546))[int(3)] = 1.0f;
            uint _S1548 = a_counters_1(&kernelContext_216);
            uint _S1549 = atomic_fetch_or_explicit((&kernelContext_216)->atom_0+(_S1548 + 3U), 64U, memory_order_relaxed);
        }
        j2_1 = j2_1 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint sweep_0 = 0U;
    for(;;)
    {
        if(sweep_0 < ((&kernelContext_216)->params_0->cs_sweeps_0))
        {
        }
        else
        {
            break;
        }
        j3_0 = t_16;
        for(;;)
        {
            if(j3_0 < _S1542)
            {
            }
            else
            {
                break;
            }
            uint _S1550 = w_cs_list_0(&kernelContext_216);
            st_sweep_0(*((&kernelContext_216)->work_0+(_S1550 + _S1541 + j3_0)), 14U, sweep_0 % 2U, (&kernelContext_216)->params_0->cs_c1_0, (&kernelContext_216)->params_0->cs_c2_0, &kernelContext_216);
            j3_0 = j3_0 + 256U;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        sweep_0 = sweep_0 + 1U;
    }
    j3_0 = t_16;
    for(;;)
    {
        if(j3_0 < _S1542)
        {
        }
        else
        {
            break;
        }
        uint _S1551 = w_cs_list_0(&kernelContext_216);
        uint device* _S1552 = (&kernelContext_216)->work_0+(_S1551 + _S1541 + j3_0);
        uint k_57 = *_S1552;
        float4 _S1553 = float4(*((&kernelContext_216)->ext_0+((&kernelContext_216)->params_0->ext_chunks_0 + 4U * *_S1552))) ;
        uint _S1554 = (as_type<uint>((_S1553.x)));
        uint _S1555 = (as_type<uint>((_S1553.y)));
        uint e_8 = 0U;
        for(;;)
        {
            if(e_8 < _S1555)
            {
            }
            else
            {
                break;
            }
            uint _S1556 = adj_bond_0(_S1554 + e_8, &kernelContext_216);
            if(((uint4(*((&kernelContext_216)->bonds_0+_S1556)) ).x) == k_57)
            {
                uint _S1557 = w_alive_0(&kernelContext_216);
                _S1537 = (*((&kernelContext_216)->work_0+(_S1557 + _S1556))) != 0U;
            }
            else
            {
                _S1537 = false;
            }
            if(_S1537)
            {
                cs_break_0(_S1556, s_24, &kernelContext_216);
            }
            e_8 = e_8 + 1U;
        }
        j3_0 = j3_0 + 256U;
    }
    return;
}

[[kernel]] void fr_gp_pieces(uint3 id_77 [[thread_position_in_grid]], FractureParams_0 constant* params_83 [[buffer(0)]], atomic<uint> device* atom_83 [[buffer(5)]], uint device* work_83 [[buffer(4)]], uint device* sort_83 [[buffer(11)]], packed_float4 device* loads_83 [[buffer(12)]], packed_float4 device* frames_83 [[buffer(6)]], packed_float4 device* bodies_83 [[buffer(7)]], packed_float4 device* chunks_83 [[buffer(1)]], Record_natural_0 device* manifolds_83 [[buffer(10)]], packed_uint4 device* bonds_83 [[buffer(2)]], uint device* args_83 [[buffer(13)]], uint device* info_83 [[buffer(15)]], ScanParams_0 constant* scan_83 [[buffer(14)]], packed_float4 device* parts_83 [[buffer(3)]], packed_float4 device* colliders_83 [[buffer(8)]], packed_uint4 device* collider_info_83 [[buffer(9)]], packed_float4 device* view_chunks_83 [[buffer(17)]], ViewParams_0 constant* view_83 [[buffer(16)]], packed_float4 device* objects_83 [[buffer(18)]], uint device* shot_bodies_83 [[buffer(20)]], float device* lines_83 [[buffer(19)]], packed_float4 device* geometry_83 [[buffer(21)]], packed_float4 device* shots_83 [[buffer(22)]], packed_float4 device* lp_83 [[buffer(24)]], packed_float4 device* ext_86 [[buffer(23)]], packed_float4 device* engine_contacts_83 [[buffer(25)]], CrushParams_0 constant* crush_83 [[buffer(28)]], packed_float4 device* crush_rw_83 [[buffer(27)]], packed_float4 device* crush_tab_83 [[buffer(26)]], packed_float4 device* sw_83 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_217;
    (&kernelContext_217)->params_0 = params_83;
    (&kernelContext_217)->atom_0 = atom_83;
    (&kernelContext_217)->work_0 = work_83;
    (&kernelContext_217)->sort_0 = sort_83;
    (&kernelContext_217)->loads_0 = loads_83;
    (&kernelContext_217)->frames_0 = frames_83;
    (&kernelContext_217)->bodies_0 = bodies_83;
    (&kernelContext_217)->chunks_0 = chunks_83;
    (&kernelContext_217)->manifolds_0 = manifolds_83;
    (&kernelContext_217)->bonds_0 = bonds_83;
    (&kernelContext_217)->args_0 = args_83;
    (&kernelContext_217)->info_0 = info_83;
    (&kernelContext_217)->scan_0 = scan_83;
    (&kernelContext_217)->parts_0 = parts_83;
    (&kernelContext_217)->colliders_0 = colliders_83;
    (&kernelContext_217)->collider_info_0 = collider_info_83;
    (&kernelContext_217)->view_chunks_0 = view_chunks_83;
    (&kernelContext_217)->view_0 = view_83;
    (&kernelContext_217)->objects_0 = objects_83;
    (&kernelContext_217)->shot_bodies_0 = shot_bodies_83;
    (&kernelContext_217)->lines_0 = lines_83;
    (&kernelContext_217)->geometry_0 = geometry_83;
    (&kernelContext_217)->shots_0 = shots_83;
    (&kernelContext_217)->lp_0 = lp_83;
    (&kernelContext_217)->ext_0 = ext_86;
    (&kernelContext_217)->engine_contacts_0 = engine_contacts_83;
    (&kernelContext_217)->crush_0 = crush_83;
    (&kernelContext_217)->crush_rw_0 = crush_rw_83;
    (&kernelContext_217)->crush_tab_0 = crush_tab_83;
    (&kernelContext_217)->sw_0 = sw_83;
    threadgroup array<uint, int(1024)> g_scan_83;
    (&kernelContext_217)->g_scan_0 = &g_scan_83;
    threadgroup array<float, int(64)> g_il_best_83;
    (&kernelContext_217)->g_il_best_0 = &g_il_best_83;
    threadgroup array<float, int(256)> g_gi_x_83;
    (&kernelContext_217)->g_gi_x_0 = &g_gi_x_83;
    threadgroup array<float, int(256)> g_gi_m_83;
    (&kernelContext_217)->g_gi_m_0 = &g_gi_m_83;
    threadgroup array<uint, int(1280)> g_gi_lo_83;
    (&kernelContext_217)->g_gi_lo_0 = &g_gi_lo_83;
    threadgroup array<uint, int(1280)> g_gi_hi_83;
    (&kernelContext_217)->g_gi_hi_0 = &g_gi_hi_83;
    uint k_58 = id_77.x;
    if(k_58 >= (params_83->chunk_count_0))
    {
        return;
    }
    uint _S1558 = w_carry_0(&kernelContext_217);
    uint device* _S1559 = (&kernelContext_217)->work_0+(_S1558 + k_58);
    uint mark_0 = *_S1559;
    bool _S1560;
    if((*_S1559) != 0U)
    {
        _S1560 = (mark_0 & 2147483648U) != 0U;
    }
    else
    {
        _S1560 = false;
    }
    if(_S1560)
    {
        uint _S1561 = body_of_0(k_58, &kernelContext_217);
        uint _S1562 = a_il_0(_S1561, &kernelContext_217);
        atomic_store_explicit((&kernelContext_217)->atom_0+_S1562, 1U, memory_order_relaxed);
    }
    return;
}

bool gp_plug_chunk_0(uint k_59, uint mark_1, KernelContext_0 thread* kernelContext_218)
{
    uint _S1563 = body_of_0(k_59, kernelContext_218);
    bool _S1564;
    if((mark_1 & 2147483648U) == 0U)
    {
        uint _S1565 = a_il_0(_S1563, kernelContext_218);
        uint _S1566 = atomic_load_explicit(kernelContext_218->atom_0+_S1565, memory_order_relaxed);
        _S1564 = _S1566 == 0U;
    }
    else
    {
        _S1564 = false;
    }
    if(_S1564)
    {
        _S1564 = ((float4(*(kernelContext_218->bodies_0+7U * _S1563)) ).w) > 0.0f;
    }
    else
    {
        _S1564 = false;
    }
    return _S1564;
}

[[kernel]] void fr_gp_mass(uint3 id_78 [[thread_position_in_grid]], FractureParams_0 constant* params_84 [[buffer(0)]], atomic<uint> device* atom_84 [[buffer(5)]], uint device* work_84 [[buffer(4)]], uint device* sort_84 [[buffer(11)]], packed_float4 device* loads_84 [[buffer(12)]], packed_float4 device* frames_84 [[buffer(6)]], packed_float4 device* bodies_84 [[buffer(7)]], packed_float4 device* chunks_84 [[buffer(1)]], Record_natural_0 device* manifolds_84 [[buffer(10)]], packed_uint4 device* bonds_84 [[buffer(2)]], uint device* args_84 [[buffer(13)]], uint device* info_84 [[buffer(15)]], ScanParams_0 constant* scan_84 [[buffer(14)]], packed_float4 device* parts_84 [[buffer(3)]], packed_float4 device* colliders_84 [[buffer(8)]], packed_uint4 device* collider_info_84 [[buffer(9)]], packed_float4 device* view_chunks_84 [[buffer(17)]], ViewParams_0 constant* view_84 [[buffer(16)]], packed_float4 device* objects_84 [[buffer(18)]], uint device* shot_bodies_84 [[buffer(20)]], float device* lines_84 [[buffer(19)]], packed_float4 device* geometry_84 [[buffer(21)]], packed_float4 device* shots_84 [[buffer(22)]], packed_float4 device* lp_84 [[buffer(24)]], packed_float4 device* ext_87 [[buffer(23)]], packed_float4 device* engine_contacts_84 [[buffer(25)]], CrushParams_0 constant* crush_84 [[buffer(28)]], packed_float4 device* crush_rw_84 [[buffer(27)]], packed_float4 device* crush_tab_84 [[buffer(26)]], packed_float4 device* sw_84 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_219;
    (&kernelContext_219)->params_0 = params_84;
    (&kernelContext_219)->atom_0 = atom_84;
    (&kernelContext_219)->work_0 = work_84;
    (&kernelContext_219)->sort_0 = sort_84;
    (&kernelContext_219)->loads_0 = loads_84;
    (&kernelContext_219)->frames_0 = frames_84;
    (&kernelContext_219)->bodies_0 = bodies_84;
    (&kernelContext_219)->chunks_0 = chunks_84;
    (&kernelContext_219)->manifolds_0 = manifolds_84;
    (&kernelContext_219)->bonds_0 = bonds_84;
    (&kernelContext_219)->args_0 = args_84;
    (&kernelContext_219)->info_0 = info_84;
    (&kernelContext_219)->scan_0 = scan_84;
    (&kernelContext_219)->parts_0 = parts_84;
    (&kernelContext_219)->colliders_0 = colliders_84;
    (&kernelContext_219)->collider_info_0 = collider_info_84;
    (&kernelContext_219)->view_chunks_0 = view_chunks_84;
    (&kernelContext_219)->view_0 = view_84;
    (&kernelContext_219)->objects_0 = objects_84;
    (&kernelContext_219)->shot_bodies_0 = shot_bodies_84;
    (&kernelContext_219)->lines_0 = lines_84;
    (&kernelContext_219)->geometry_0 = geometry_84;
    (&kernelContext_219)->shots_0 = shots_84;
    (&kernelContext_219)->lp_0 = lp_84;
    (&kernelContext_219)->ext_0 = ext_87;
    (&kernelContext_219)->engine_contacts_0 = engine_contacts_84;
    (&kernelContext_219)->crush_0 = crush_84;
    (&kernelContext_219)->crush_rw_0 = crush_rw_84;
    (&kernelContext_219)->crush_tab_0 = crush_tab_84;
    (&kernelContext_219)->sw_0 = sw_84;
    threadgroup array<uint, int(1024)> g_scan_84;
    (&kernelContext_219)->g_scan_0 = &g_scan_84;
    threadgroup array<float, int(64)> g_il_best_84;
    (&kernelContext_219)->g_il_best_0 = &g_il_best_84;
    threadgroup array<float, int(256)> g_gi_x_84;
    (&kernelContext_219)->g_gi_x_0 = &g_gi_x_84;
    threadgroup array<float, int(256)> g_gi_m_84;
    (&kernelContext_219)->g_gi_m_0 = &g_gi_m_84;
    threadgroup array<uint, int(1280)> g_gi_lo_84;
    (&kernelContext_219)->g_gi_lo_0 = &g_gi_lo_84;
    threadgroup array<uint, int(1280)> g_gi_hi_84;
    (&kernelContext_219)->g_gi_hi_0 = &g_gi_hi_84;
    uint k_60 = id_78.x;
    if(k_60 >= (params_84->chunk_count_0))
    {
        return;
    }
    uint _S1567 = w_carry_0(&kernelContext_219);
    uint device* _S1568 = (&kernelContext_219)->work_0+(_S1567 + k_60);
    uint mark_2 = *_S1568;
    if((*_S1568) == 0U)
    {
        return;
    }
    uint s_25 = (mark_2 & 1073741823U) - 1U;
    bool _S1569 = gp_plug_chunk_0(k_60, mark_2, &kernelContext_219);
    if(_S1569)
    {
        uint _S1570 = a_il_0(s_25, &kernelContext_219);
        add64_0(_S1570 + 2U, (float4(*((&kernelContext_219)->chunks_0+4U * k_60)) ).w, (&kernelContext_219)->params_0->scale_m_0, &kernelContext_219);
    }
    uint _S1571 = a_cs_0(s_25, &kernelContext_219);
    uint _S1572 = atomic_load_explicit((&kernelContext_219)->atom_0+(_S1571 + 1U), memory_order_relaxed);
    bool _S1573;
    if(k_60 == (_S1572 - 1U))
    {
        _S1573 = _S1569;
    }
    else
    {
        _S1573 = false;
    }
    if(_S1573)
    {
        uint _S1574 = a_il_0(s_25, &kernelContext_219);
        uint _S1575 = atomic_fetch_or_explicit((&kernelContext_219)->atom_0+(_S1574 + 1U), 1U, memory_order_relaxed);
    }
    if((mark_2 & 1073741824U) != 0U)
    {
        _S1573 = !_S1569;
    }
    else
    {
        _S1573 = false;
    }
    if(_S1573)
    {
        uint _S1576 = a_il_0(s_25, &kernelContext_219);
        uint _S1577 = atomic_fetch_or_explicit((&kernelContext_219)->atom_0+(_S1576 + 1U), 2U, memory_order_relaxed);
    }
    return;
}

bool gp_exchange_0(uint s_26, float3 thread* d_26, float3 thread* v_wall_2, float thread* v_r_2, float thread* closing_2, KernelContext_0 thread* kernelContext_220)
{
    uint _S1578 = lp_body_0(s_26, kernelContext_220);
    *d_26 = to_rubble_0((float4(*(kernelContext_220->lp_0+(_S1578 + 3U))) ).xyz);
    float3 _S1579 = (float4(*(kernelContext_220->lp_0+_S1578)) ).xyz;
    *v_wall_2 = _S1579;
    float m_s_0 = (float4(*(kernelContext_220->lp_0+(_S1578 + 5U))) ).z;
    uint _S1580 = a_il_0(s_26, kernelContext_220);
    float _S1581 = read64_0(_S1580 + 2U, kernelContext_220->params_0->scale_m_0, kernelContext_220);
    float _S1582 = max(dot((float4(*(kernelContext_220->bodies_0+(7U * (as_type<uint>(((float4(*(kernelContext_220->lp_0+(_S1578 + 4U))) ).w))) + 3U))) ).xyz - _S1579, *d_26), 0.0f);
    *closing_2 = _S1582;
    *v_r_2 = m_s_0 * _S1582 / (m_s_0 + _S1581);
    uint _S1583 = atomic_load_explicit(kernelContext_220->atom_0+(_S1580 + 1U), memory_order_relaxed);
    bool _S1584;
    if(_S1583 == 1U)
    {
        _S1584 = _S1581 > 0.0f;
    }
    else
    {
        _S1584 = false;
    }
    return _S1584;
}

[[kernel]] void fr_gp_carry(uint3 id_79 [[thread_position_in_grid]], FractureParams_0 constant* params_85 [[buffer(0)]], atomic<uint> device* atom_85 [[buffer(5)]], uint device* work_85 [[buffer(4)]], uint device* sort_85 [[buffer(11)]], packed_float4 device* loads_85 [[buffer(12)]], packed_float4 device* frames_85 [[buffer(6)]], packed_float4 device* bodies_85 [[buffer(7)]], packed_float4 device* chunks_85 [[buffer(1)]], Record_natural_0 device* manifolds_85 [[buffer(10)]], packed_uint4 device* bonds_85 [[buffer(2)]], uint device* args_85 [[buffer(13)]], uint device* info_85 [[buffer(15)]], ScanParams_0 constant* scan_85 [[buffer(14)]], packed_float4 device* parts_85 [[buffer(3)]], packed_float4 device* colliders_85 [[buffer(8)]], packed_uint4 device* collider_info_85 [[buffer(9)]], packed_float4 device* view_chunks_85 [[buffer(17)]], ViewParams_0 constant* view_85 [[buffer(16)]], packed_float4 device* objects_85 [[buffer(18)]], uint device* shot_bodies_85 [[buffer(20)]], float device* lines_85 [[buffer(19)]], packed_float4 device* geometry_85 [[buffer(21)]], packed_float4 device* shots_85 [[buffer(22)]], packed_float4 device* lp_85 [[buffer(24)]], packed_float4 device* ext_88 [[buffer(23)]], packed_float4 device* engine_contacts_85 [[buffer(25)]], CrushParams_0 constant* crush_85 [[buffer(28)]], packed_float4 device* crush_rw_85 [[buffer(27)]], packed_float4 device* crush_tab_85 [[buffer(26)]], packed_float4 device* sw_85 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_221;
    (&kernelContext_221)->params_0 = params_85;
    (&kernelContext_221)->atom_0 = atom_85;
    (&kernelContext_221)->work_0 = work_85;
    (&kernelContext_221)->sort_0 = sort_85;
    (&kernelContext_221)->loads_0 = loads_85;
    (&kernelContext_221)->frames_0 = frames_85;
    (&kernelContext_221)->bodies_0 = bodies_85;
    (&kernelContext_221)->chunks_0 = chunks_85;
    (&kernelContext_221)->manifolds_0 = manifolds_85;
    (&kernelContext_221)->bonds_0 = bonds_85;
    (&kernelContext_221)->args_0 = args_85;
    (&kernelContext_221)->info_0 = info_85;
    (&kernelContext_221)->scan_0 = scan_85;
    (&kernelContext_221)->parts_0 = parts_85;
    (&kernelContext_221)->colliders_0 = colliders_85;
    (&kernelContext_221)->collider_info_0 = collider_info_85;
    (&kernelContext_221)->view_chunks_0 = view_chunks_85;
    (&kernelContext_221)->view_0 = view_85;
    (&kernelContext_221)->objects_0 = objects_85;
    (&kernelContext_221)->shot_bodies_0 = shot_bodies_85;
    (&kernelContext_221)->lines_0 = lines_85;
    (&kernelContext_221)->geometry_0 = geometry_85;
    (&kernelContext_221)->shots_0 = shots_85;
    (&kernelContext_221)->lp_0 = lp_85;
    (&kernelContext_221)->ext_0 = ext_88;
    (&kernelContext_221)->engine_contacts_0 = engine_contacts_85;
    (&kernelContext_221)->crush_0 = crush_85;
    (&kernelContext_221)->crush_rw_0 = crush_rw_85;
    (&kernelContext_221)->crush_tab_0 = crush_tab_85;
    (&kernelContext_221)->sw_0 = sw_85;
    threadgroup array<uint, int(1024)> g_scan_85;
    (&kernelContext_221)->g_scan_0 = &g_scan_85;
    threadgroup array<float, int(64)> g_il_best_85;
    (&kernelContext_221)->g_il_best_0 = &g_il_best_85;
    threadgroup array<float, int(256)> g_gi_x_85;
    (&kernelContext_221)->g_gi_x_0 = &g_gi_x_85;
    threadgroup array<float, int(256)> g_gi_m_85;
    (&kernelContext_221)->g_gi_m_0 = &g_gi_m_85;
    threadgroup array<uint, int(1280)> g_gi_lo_85;
    (&kernelContext_221)->g_gi_lo_0 = &g_gi_lo_85;
    threadgroup array<uint, int(1280)> g_gi_hi_85;
    (&kernelContext_221)->g_gi_hi_0 = &g_gi_hi_85;
    uint k_61 = id_79.x;
    if(k_61 >= (params_85->chunk_count_0))
    {
        return;
    }
    uint _S1585 = w_carry_0(&kernelContext_221);
    uint device* _S1586 = (&kernelContext_221)->work_0+(_S1585 + k_61);
    uint mark_3 = *_S1586;
    bool _S1587;
    if((*_S1586) == 0U)
    {
        _S1587 = true;
    }
    else
    {
        bool _S1588 = gp_plug_chunk_0(k_61, mark_3, &kernelContext_221);
        _S1587 = !_S1588;
    }
    if(_S1587)
    {
        return;
    }
    thread float3 d_27;
    thread float3 v_wall_3;
    thread float v_r_3;
    thread float closing_3;
    bool _S1589 = gp_exchange_0((mark_3 & 1073741823U) - 1U, &d_27, &v_wall_3, &v_r_3, &closing_3, &kernelContext_221);
    if(!_S1589)
    {
        return;
    }
    uint _S1590 = body_of_0(k_61, &kernelContext_221);
    uint region_6 = 0U;
    for(;;)
    {
        if(region_6 < 2U)
        {
        }
        else
        {
            break;
        }
        (*((&kernelContext_221)->bodies_0+(7U * (_S1590 + region_6 * (&kernelContext_221)->params_0->max_bodies_0) + 3U))).xyz = v_wall_3 + d_27 * float3(v_r_3) ;
        region_6 = region_6 + 1U;
    }
    return;
}

[[kernel]] void fr_gp_striker(uint3 id_80 [[thread_position_in_grid]], FractureParams_0 constant* params_86 [[buffer(0)]], atomic<uint> device* atom_86 [[buffer(5)]], uint device* work_86 [[buffer(4)]], uint device* sort_86 [[buffer(11)]], packed_float4 device* loads_86 [[buffer(12)]], packed_float4 device* frames_86 [[buffer(6)]], packed_float4 device* bodies_86 [[buffer(7)]], packed_float4 device* chunks_86 [[buffer(1)]], Record_natural_0 device* manifolds_86 [[buffer(10)]], packed_uint4 device* bonds_86 [[buffer(2)]], uint device* args_86 [[buffer(13)]], uint device* info_86 [[buffer(15)]], ScanParams_0 constant* scan_86 [[buffer(14)]], packed_float4 device* parts_86 [[buffer(3)]], packed_float4 device* colliders_86 [[buffer(8)]], packed_uint4 device* collider_info_86 [[buffer(9)]], packed_float4 device* view_chunks_86 [[buffer(17)]], ViewParams_0 constant* view_86 [[buffer(16)]], packed_float4 device* objects_86 [[buffer(18)]], uint device* shot_bodies_86 [[buffer(20)]], float device* lines_86 [[buffer(19)]], packed_float4 device* geometry_86 [[buffer(21)]], packed_float4 device* shots_86 [[buffer(22)]], packed_float4 device* lp_86 [[buffer(24)]], packed_float4 device* ext_89 [[buffer(23)]], packed_float4 device* engine_contacts_86 [[buffer(25)]], CrushParams_0 constant* crush_86 [[buffer(28)]], packed_float4 device* crush_rw_86 [[buffer(27)]], packed_float4 device* crush_tab_86 [[buffer(26)]], packed_float4 device* sw_86 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_222;
    (&kernelContext_222)->params_0 = params_86;
    (&kernelContext_222)->atom_0 = atom_86;
    (&kernelContext_222)->work_0 = work_86;
    (&kernelContext_222)->sort_0 = sort_86;
    (&kernelContext_222)->loads_0 = loads_86;
    (&kernelContext_222)->frames_0 = frames_86;
    (&kernelContext_222)->bodies_0 = bodies_86;
    (&kernelContext_222)->chunks_0 = chunks_86;
    (&kernelContext_222)->manifolds_0 = manifolds_86;
    (&kernelContext_222)->bonds_0 = bonds_86;
    (&kernelContext_222)->args_0 = args_86;
    (&kernelContext_222)->info_0 = info_86;
    (&kernelContext_222)->scan_0 = scan_86;
    (&kernelContext_222)->parts_0 = parts_86;
    (&kernelContext_222)->colliders_0 = colliders_86;
    (&kernelContext_222)->collider_info_0 = collider_info_86;
    (&kernelContext_222)->view_chunks_0 = view_chunks_86;
    (&kernelContext_222)->view_0 = view_86;
    (&kernelContext_222)->objects_0 = objects_86;
    (&kernelContext_222)->shot_bodies_0 = shot_bodies_86;
    (&kernelContext_222)->lines_0 = lines_86;
    (&kernelContext_222)->geometry_0 = geometry_86;
    (&kernelContext_222)->shots_0 = shots_86;
    (&kernelContext_222)->lp_0 = lp_86;
    (&kernelContext_222)->ext_0 = ext_89;
    (&kernelContext_222)->engine_contacts_0 = engine_contacts_86;
    (&kernelContext_222)->crush_0 = crush_86;
    (&kernelContext_222)->crush_rw_0 = crush_rw_86;
    (&kernelContext_222)->crush_tab_0 = crush_tab_86;
    (&kernelContext_222)->sw_0 = sw_86;
    threadgroup array<uint, int(1024)> g_scan_86;
    (&kernelContext_222)->g_scan_0 = &g_scan_86;
    threadgroup array<float, int(64)> g_il_best_86;
    (&kernelContext_222)->g_il_best_0 = &g_il_best_86;
    threadgroup array<float, int(256)> g_gi_x_86;
    (&kernelContext_222)->g_gi_x_0 = &g_gi_x_86;
    threadgroup array<float, int(256)> g_gi_m_86;
    (&kernelContext_222)->g_gi_m_0 = &g_gi_m_86;
    threadgroup array<uint, int(1280)> g_gi_lo_86;
    (&kernelContext_222)->g_gi_lo_0 = &g_gi_lo_86;
    threadgroup array<uint, int(1280)> g_gi_hi_86;
    (&kernelContext_222)->g_gi_hi_0 = &g_gi_hi_86;
    uint _S1591 = id_80.x;
    uint _S1592 = a_counters_1(&kernelContext_222);
    uint _S1593 = atomic_load_explicit((&kernelContext_222)->atom_0+(_S1592 + 18U), memory_order_relaxed);
    if(_S1591 >= _S1593)
    {
        return;
    }
    uint _S1594 = w_cs_bodies_0(&kernelContext_222);
    uint device* _S1595 = (&kernelContext_222)->work_0+(_S1594 + _S1591);
    uint s_27 = *_S1595;
    thread float3 d_28;
    thread float3 v_wall_4;
    thread float v_r_4;
    thread float closing_4;
    bool _S1596 = gp_exchange_0(*_S1595, &d_28, &v_wall_4, &v_r_4, &closing_4, &kernelContext_222);
    if(!_S1596)
    {
        return;
    }
    uint _S1597 = lp_body_0(s_27, &kernelContext_222);
    uint sb_2 = (as_type<uint>(((float4(*((&kernelContext_222)->lp_0+(_S1597 + 4U))) ).w)));
    uint _S1598 = 7U * sb_2;
    float3 _S1599 = (float4(*((&kernelContext_222)->bodies_0+(_S1598 + 3U))) ).xyz + d_28 * float3((v_r_4 - closing_4)) ;
    float3 _S1600 = (float4(*((&kernelContext_222)->bodies_0+_S1598)) ).xyz + d_28 * float3(((closing_4 - v_r_4) * clamp((float4(*((&kernelContext_222)->lp_0+(_S1597 + 5U))) ).w, 0.0f, (&kernelContext_222)->params_0->dt_0))) ;
    uint region_7 = 0U;
    for(;;)
    {
        if(region_7 < 2U)
        {
        }
        else
        {
            break;
        }
        uint at_24 = 7U * (sb_2 + region_7 * (&kernelContext_222)->params_0->max_bodies_0);
        (*((&kernelContext_222)->bodies_0+at_24)).xyz = _S1600;
        (*((&kernelContext_222)->bodies_0+(at_24 + 3U))).xyz = _S1599;
        region_7 = region_7 + 1U;
    }
    return;
}

[[kernel]] void fr_gp_clean(uint3 id_81 [[thread_position_in_grid]], FractureParams_0 constant* params_87 [[buffer(0)]], atomic<uint> device* atom_87 [[buffer(5)]], uint device* work_87 [[buffer(4)]], uint device* sort_87 [[buffer(11)]], packed_float4 device* loads_87 [[buffer(12)]], packed_float4 device* frames_87 [[buffer(6)]], packed_float4 device* bodies_87 [[buffer(7)]], packed_float4 device* chunks_87 [[buffer(1)]], Record_natural_0 device* manifolds_87 [[buffer(10)]], packed_uint4 device* bonds_87 [[buffer(2)]], uint device* args_87 [[buffer(13)]], uint device* info_87 [[buffer(15)]], ScanParams_0 constant* scan_87 [[buffer(14)]], packed_float4 device* parts_87 [[buffer(3)]], packed_float4 device* colliders_87 [[buffer(8)]], packed_uint4 device* collider_info_87 [[buffer(9)]], packed_float4 device* view_chunks_87 [[buffer(17)]], ViewParams_0 constant* view_87 [[buffer(16)]], packed_float4 device* objects_87 [[buffer(18)]], uint device* shot_bodies_87 [[buffer(20)]], float device* lines_87 [[buffer(19)]], packed_float4 device* geometry_87 [[buffer(21)]], packed_float4 device* shots_87 [[buffer(22)]], packed_float4 device* lp_87 [[buffer(24)]], packed_float4 device* ext_90 [[buffer(23)]], packed_float4 device* engine_contacts_87 [[buffer(25)]], CrushParams_0 constant* crush_87 [[buffer(28)]], packed_float4 device* crush_rw_87 [[buffer(27)]], packed_float4 device* crush_tab_87 [[buffer(26)]], packed_float4 device* sw_87 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_223;
    (&kernelContext_223)->params_0 = params_87;
    (&kernelContext_223)->atom_0 = atom_87;
    (&kernelContext_223)->work_0 = work_87;
    (&kernelContext_223)->sort_0 = sort_87;
    (&kernelContext_223)->loads_0 = loads_87;
    (&kernelContext_223)->frames_0 = frames_87;
    (&kernelContext_223)->bodies_0 = bodies_87;
    (&kernelContext_223)->chunks_0 = chunks_87;
    (&kernelContext_223)->manifolds_0 = manifolds_87;
    (&kernelContext_223)->bonds_0 = bonds_87;
    (&kernelContext_223)->args_0 = args_87;
    (&kernelContext_223)->info_0 = info_87;
    (&kernelContext_223)->scan_0 = scan_87;
    (&kernelContext_223)->parts_0 = parts_87;
    (&kernelContext_223)->colliders_0 = colliders_87;
    (&kernelContext_223)->collider_info_0 = collider_info_87;
    (&kernelContext_223)->view_chunks_0 = view_chunks_87;
    (&kernelContext_223)->view_0 = view_87;
    (&kernelContext_223)->objects_0 = objects_87;
    (&kernelContext_223)->shot_bodies_0 = shot_bodies_87;
    (&kernelContext_223)->lines_0 = lines_87;
    (&kernelContext_223)->geometry_0 = geometry_87;
    (&kernelContext_223)->shots_0 = shots_87;
    (&kernelContext_223)->lp_0 = lp_87;
    (&kernelContext_223)->ext_0 = ext_90;
    (&kernelContext_223)->engine_contacts_0 = engine_contacts_87;
    (&kernelContext_223)->crush_0 = crush_87;
    (&kernelContext_223)->crush_rw_0 = crush_rw_87;
    (&kernelContext_223)->crush_tab_0 = crush_tab_87;
    (&kernelContext_223)->sw_0 = sw_87;
    threadgroup array<uint, int(1024)> g_scan_87;
    (&kernelContext_223)->g_scan_0 = &g_scan_87;
    threadgroup array<float, int(64)> g_il_best_87;
    (&kernelContext_223)->g_il_best_0 = &g_il_best_87;
    threadgroup array<float, int(256)> g_gi_x_87;
    (&kernelContext_223)->g_gi_x_0 = &g_gi_x_87;
    threadgroup array<float, int(256)> g_gi_m_87;
    (&kernelContext_223)->g_gi_m_0 = &g_gi_m_87;
    threadgroup array<uint, int(1280)> g_gi_lo_87;
    (&kernelContext_223)->g_gi_lo_0 = &g_gi_lo_87;
    threadgroup array<uint, int(1280)> g_gi_hi_87;
    (&kernelContext_223)->g_gi_hi_0 = &g_gi_hi_87;
    uint k_62 = id_81.x;
    if(k_62 >= (params_87->chunk_count_0))
    {
        return;
    }
    uint _S1601 = w_carry_0(&kernelContext_223);
    uint _S1602 = _S1601 + k_62;
    uint device* _S1603 = (&kernelContext_223)->work_0+_S1602;
    uint mark_4 = *_S1603;
    if((*_S1603) == 0U)
    {
        return;
    }
    *((&kernelContext_223)->work_0+_S1602) = 0U;
    uint _S1604 = body_of_0(k_62, &kernelContext_223);
    uint _S1605 = a_il_0(_S1604, &kernelContext_223);
    atomic_store_explicit((&kernelContext_223)->atom_0+_S1605, 0U, memory_order_relaxed);
    uint s_28 = (mark_4 & 1073741823U) - 1U;
    uint w_9 = 1U;
    for(;;)
    {
        if(w_9 < 6U)
        {
        }
        else
        {
            break;
        }
        uint _S1606 = a_il_0(s_28, &kernelContext_223);
        atomic_store_explicit((&kernelContext_223)->atom_0+(_S1606 + w_9), 0U, memory_order_relaxed);
        w_9 = w_9 + 1U;
    }
    uint _S1607 = lp_body_0(s_28, &kernelContext_223);
    *((&kernelContext_223)->lp_0+_S1607) = packed_float4(float4(0.0f) ) ;
    return;
}

[[kernel]] void fr_gi_begin(uint3 id_82 [[thread_position_in_grid]], FractureParams_0 constant* params_88 [[buffer(0)]], atomic<uint> device* atom_88 [[buffer(5)]], uint device* work_88 [[buffer(4)]], uint device* sort_88 [[buffer(11)]], packed_float4 device* loads_88 [[buffer(12)]], packed_float4 device* frames_88 [[buffer(6)]], packed_float4 device* bodies_88 [[buffer(7)]], packed_float4 device* chunks_88 [[buffer(1)]], Record_natural_0 device* manifolds_88 [[buffer(10)]], packed_uint4 device* bonds_88 [[buffer(2)]], uint device* args_88 [[buffer(13)]], uint device* info_88 [[buffer(15)]], ScanParams_0 constant* scan_88 [[buffer(14)]], packed_float4 device* parts_88 [[buffer(3)]], packed_float4 device* colliders_88 [[buffer(8)]], packed_uint4 device* collider_info_88 [[buffer(9)]], packed_float4 device* view_chunks_88 [[buffer(17)]], ViewParams_0 constant* view_88 [[buffer(16)]], packed_float4 device* objects_88 [[buffer(18)]], uint device* shot_bodies_88 [[buffer(20)]], float device* lines_88 [[buffer(19)]], packed_float4 device* geometry_88 [[buffer(21)]], packed_float4 device* shots_88 [[buffer(22)]], packed_float4 device* lp_88 [[buffer(24)]], packed_float4 device* ext_91 [[buffer(23)]], packed_float4 device* engine_contacts_88 [[buffer(25)]], CrushParams_0 constant* crush_88 [[buffer(28)]], packed_float4 device* crush_rw_88 [[buffer(27)]], packed_float4 device* crush_tab_88 [[buffer(26)]], packed_float4 device* sw_88 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_224;
    (&kernelContext_224)->params_0 = params_88;
    (&kernelContext_224)->atom_0 = atom_88;
    (&kernelContext_224)->work_0 = work_88;
    (&kernelContext_224)->sort_0 = sort_88;
    (&kernelContext_224)->loads_0 = loads_88;
    (&kernelContext_224)->frames_0 = frames_88;
    (&kernelContext_224)->bodies_0 = bodies_88;
    (&kernelContext_224)->chunks_0 = chunks_88;
    (&kernelContext_224)->manifolds_0 = manifolds_88;
    (&kernelContext_224)->bonds_0 = bonds_88;
    (&kernelContext_224)->args_0 = args_88;
    (&kernelContext_224)->info_0 = info_88;
    (&kernelContext_224)->scan_0 = scan_88;
    (&kernelContext_224)->parts_0 = parts_88;
    (&kernelContext_224)->colliders_0 = colliders_88;
    (&kernelContext_224)->collider_info_0 = collider_info_88;
    (&kernelContext_224)->view_chunks_0 = view_chunks_88;
    (&kernelContext_224)->view_0 = view_88;
    (&kernelContext_224)->objects_0 = objects_88;
    (&kernelContext_224)->shot_bodies_0 = shot_bodies_88;
    (&kernelContext_224)->lines_0 = lines_88;
    (&kernelContext_224)->geometry_0 = geometry_88;
    (&kernelContext_224)->shots_0 = shots_88;
    (&kernelContext_224)->lp_0 = lp_88;
    (&kernelContext_224)->ext_0 = ext_91;
    (&kernelContext_224)->engine_contacts_0 = engine_contacts_88;
    (&kernelContext_224)->crush_0 = crush_88;
    (&kernelContext_224)->crush_rw_0 = crush_rw_88;
    (&kernelContext_224)->crush_tab_0 = crush_tab_88;
    (&kernelContext_224)->sw_0 = sw_88;
    threadgroup array<uint, int(1024)> g_scan_88;
    (&kernelContext_224)->g_scan_0 = &g_scan_88;
    threadgroup array<float, int(64)> g_il_best_88;
    (&kernelContext_224)->g_il_best_0 = &g_il_best_88;
    threadgroup array<float, int(256)> g_gi_x_88;
    (&kernelContext_224)->g_gi_x_0 = &g_gi_x_88;
    threadgroup array<float, int(256)> g_gi_m_88;
    (&kernelContext_224)->g_gi_m_0 = &g_gi_m_88;
    threadgroup array<uint, int(1280)> g_gi_lo_88;
    (&kernelContext_224)->g_gi_lo_0 = &g_gi_lo_88;
    threadgroup array<uint, int(1280)> g_gi_hi_88;
    (&kernelContext_224)->g_gi_hi_0 = &g_gi_hi_88;
    uint _S1608 = a_counters_1(&kernelContext_224);
    atomic_store_explicit((&kernelContext_224)->atom_0+(_S1608 + 18U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_224)->atom_0+(_S1608 + 19U), 0U, memory_order_relaxed);
    return;
}

void gi_acc_0(uint thread* lo_10, uint thread* hi_10, float value_6)
{
    float x_10 = round(value_6 * 1.073741824e+09f);
    float x_11;
    if(!((abs(x_10)) < 3.99999993722699776e+18f))
    {
        x_11 = 0.0f;
    }
    else
    {
        x_11 = x_10;
    }
    float u_13 = abs(x_11);
    float h_8 = floor(u_13 * 2.32830643653869629e-10f);
    uint l_3 = uint(u_13 - h_8 * 4.294967296e+09f);
    uint g_0 = uint(h_8);
    uint l_4;
    uint g_1;
    if(x_11 < 0.0f)
    {
        uint l_5 = ~l_3 + 1U;
        uint _S1609 = ~g_0;
        if(l_5 == 0U)
        {
            l_4 = 1U;
        }
        else
        {
            l_4 = 0U;
        }
        uint _S1610 = _S1609 + l_4;
        l_4 = l_5;
        g_1 = _S1610;
    }
    else
    {
        l_4 = l_3;
        g_1 = g_0;
    }
    uint sum_4 = *lo_10 + l_4;
    if(sum_4 < (*lo_10))
    {
        l_4 = 1U;
    }
    else
    {
        l_4 = 0U;
    }
    *hi_10 = *hi_10 + (g_1 + l_4);
    *lo_10 = sum_4;
    return;
}

float gi_value_0(uint lo_11, uint hi_11)
{
    bool negative_0 = (hi_11 & 2147483648U) != 0U;
    uint _S1611;
    uint _S1612;
    if(negative_0)
    {
        uint _S1613 = ~lo_11 + 1U;
        uint _S1614 = ~hi_11;
        if(_S1613 == 0U)
        {
            _S1611 = 1U;
        }
        else
        {
            _S1611 = 0U;
        }
        _S1611 = _S1614 + _S1611;
        _S1612 = _S1613;
    }
    else
    {
        _S1611 = hi_11;
        _S1612 = lo_11;
    }
    float v_18 = (float(_S1611) * 4.294967296e+09f + float(_S1612)) / 1.073741824e+09f;
    float _S1615;
    if(negative_0)
    {
        _S1615 = - v_18;
    }
    else
    {
        _S1615 = v_18;
    }
    return _S1615;
}

float gi_dlf_0(float r_31)
{
    if(!(r_31 > 0.0f))
    {
        return 0.0f;
    }
    if(r_31 > 33.0f)
    {
        return r_31 / (r_31 - 1.0f);
    }
    if((abs(r_31 - 1.0f)) < 0.00009999999747379f)
    {
        return 1.57079637050628662f;
    }
    float _S1616 = r_31 * r_31;
    float _S1617 = r_31 + 1.0f;
    uint _S1618 = uint(floor(0.5f * _S1617));
    float best_2 = abs(2.0f * r_31 * cos(1.57079637050628662f * r_31) / (1.0f - _S1616));
    uint l_6 = 1U;
    for(;;)
    {
        if(l_6 <= _S1618)
        {
        }
        else
        {
            break;
        }
        float a_10 = 6.28318548202514648f * float(l_6) / _S1617;
        float _S1619 = max(best_2, abs((sin(a_10) - sin(r_31 * a_10) / r_31) / (1.0f - 1.0f / _S1616)));
        uint _S1620 = l_6 + 1U;
        best_2 = _S1619;
        l_6 = _S1620;
    }
    return best_2;
}

float gi_factor_0(uint s_29, uint t_17, uint base_3, uint count_2, KernelContext_0 thread* kernelContext_225)
{
    bool _S1621;
    float x2_0 = 0.0f;
    float mm_0 = 0.0f;
    uint j_13 = t_17;
    for(;;)
    {
        if(j_13 < count_2)
        {
        }
        else
        {
            break;
        }
        uint _S1622 = w_cs_list_0(kernelContext_225);
        uint device* _S1623 = kernelContext_225->work_0+(_S1622 + base_3 + j_13);
        float3 u_14 = (float4(*(kernelContext_225->lp_0+st_x_0(*_S1623, 14U, 0U))) ).xyz;
        float _S1624 = max(x2_0, dot(u_14, u_14));
        float _S1625 = max(mm_0, (float4(*(kernelContext_225->chunks_0+4U * *_S1623)) ).w);
        uint j_14 = j_13 + 256U;
        x2_0 = _S1624;
        mm_0 = _S1625;
        j_13 = j_14;
    }
    (*kernelContext_225->g_gi_x_0)[t_17] = x2_0;
    (*kernelContext_225->g_gi_m_0)[t_17] = mm_0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step_6 = 128U;
    for(;;)
    {
        if(step_6 > 0U)
        {
        }
        else
        {
            break;
        }
        if(t_17 < step_6)
        {
            uint _S1626 = t_17 + step_6;
            (*kernelContext_225->g_gi_x_0)[t_17] = max((*kernelContext_225->g_gi_x_0)[t_17], (*kernelContext_225->g_gi_x_0)[_S1626]);
            (*kernelContext_225->g_gi_m_0)[t_17] = max((*kernelContext_225->g_gi_m_0)[t_17], (*kernelContext_225->g_gi_m_0)[_S1626]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step_6 = step_6 >> 1U;
    }
    float x2_1 = (*kernelContext_225->g_gi_x_0)[int(0)];
    float mm_1 = (*kernelContext_225->g_gi_m_0)[int(0)];
    float xn_0 = sqrt((*kernelContext_225->g_gi_x_0)[int(0)]);
    uint _S1627 = lp_body_0(s_29, kernelContext_225);
    float f0_0 = (float4(*(kernelContext_225->lp_0+(_S1627 + 2U))) ).w;
    bool any_1;
    if(x2_1 > 0.0f)
    {
        any_1 = mm_1 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        any_1 = f0_0 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    thread array<uint, int(5)> lo_12;
    thread array<uint, int(5)> hi_12;
    uint i_26 = 0U;
    for(;;)
    {
        if(i_26 < 5U)
        {
        }
        else
        {
            break;
        }
        lo_12[i_26] = 0U;
        hi_12[i_26] = 0U;
        i_26 = i_26 + 1U;
    }
    uint j2_2 = t_17;
    for(;;)
    {
        if(any_1)
        {
            _S1621 = j2_2 < count_2;
        }
        else
        {
            _S1621 = false;
        }
        if(_S1621)
        {
        }
        else
        {
            break;
        }
        uint _S1628 = w_cs_list_0(kernelContext_225);
        uint device* _S1629 = kernelContext_225->work_0+(_S1628 + base_3 + j2_2);
        uint _S1630 = st_x_0(*_S1629, 14U, 0U);
        float3 u_15 = (float4(*(kernelContext_225->lp_0+_S1630)) ).xyz;
        float3 th_0 = (float4(*(kernelContext_225->lp_0+(_S1630 + 1U))) ).xyz;
        uint _S1631 = st_f_0(*_S1629, 14U);
        uint _S1632 = 4U * *_S1629;
        float4 _S1633 = float4(*(kernelContext_225->chunks_0+_S1632)) ;
        float4 _S1634 = float4(*(kernelContext_225->chunks_0+(_S1632 + 1U))) ;
        float4 _S1635 = float4(*(kernelContext_225->chunks_0+(_S1632 + 2U))) ;
        float _S1636 = th_0.x;
        float _S1637 = _S1634.w;
        float _S1638 = th_0.y;
        float _S1639 = _S1635.x;
        float _S1640 = th_0.z;
        float _S1641 = _S1635.y;
        float3 ith_0 = float3(_S1634.x * _S1636 + _S1637 * _S1638 + _S1639 * _S1640, _S1637 * _S1636 + _S1634.y * _S1638 + _S1641 * _S1640, _S1639 * _S1636 + _S1641 * _S1638 + _S1634.z * _S1640);
        gi_acc_0(&lo_12[int(0)], &hi_12[int(0)], (dot((float4(*(kernelContext_225->lp_0+_S1631)) ).xyz, u_15) + dot((float4(*(kernelContext_225->lp_0+(_S1631 + 1U))) ).xyz, th_0)) / (f0_0 * xn_0));
        float _S1642 = _S1633.w;
        gi_acc_0(&lo_12[int(1)], &hi_12[int(1)], (_S1642 * dot(u_15, u_15) + dot(th_0, ith_0)) / (mm_1 * x2_1));
        float3 p_23 = u_15 * float3((_S1642 / (mm_1 * xn_0))) ;
        gi_acc_0(&lo_12[int(2)], &hi_12[int(2)], p_23.x);
        gi_acc_0(&lo_12[int(3)], &hi_12[int(3)], p_23.y);
        gi_acc_0(&lo_12[int(4)], &hi_12[int(4)], p_23.z);
        j2_2 = j2_2 + 256U;
    }
    uint i2_2 = 0U;
    for(;;)
    {
        if(i2_2 < 5U)
        {
        }
        else
        {
            break;
        }
        uint _S1643 = 5U * t_17 + i2_2;
        (*kernelContext_225->g_gi_lo_0)[_S1643] = lo_12[i2_2];
        (*kernelContext_225->g_gi_hi_0)[_S1643] = hi_12[i2_2];
        i2_2 = i2_2 + 1U;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint step2_0 = 128U;
    for(;;)
    {
        if(step2_0 > 0U)
        {
        }
        else
        {
            break;
        }
        if(t_17 < step2_0)
        {
            uint i3_1 = 0U;
            for(;;)
            {
                if(i3_1 < 5U)
                {
                }
                else
                {
                    break;
                }
                uint a_11 = 5U * t_17 + i3_1;
                uint o_10 = 5U * (t_17 + step2_0) + i3_1;
                uint sum_5 = (*kernelContext_225->g_gi_lo_0)[a_11] + (*kernelContext_225->g_gi_lo_0)[o_10];
                uint _S1644 = (*kernelContext_225->g_gi_hi_0)[o_10];
                if(sum_5 < (*kernelContext_225->g_gi_lo_0)[a_11])
                {
                    j_13 = 1U;
                }
                else
                {
                    j_13 = 0U;
                }
                (*kernelContext_225->g_gi_hi_0)[a_11] = (*kernelContext_225->g_gi_hi_0)[a_11] + (_S1644 + j_13);
                (*kernelContext_225->g_gi_lo_0)[a_11] = sum_5;
                i3_1 = i3_1 + 1U;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        step2_0 = step2_0 >> 1U;
    }
    float work_sum_0 = gi_value_0((*kernelContext_225->g_gi_lo_0)[int(0)], (*kernelContext_225->g_gi_hi_0)[int(0)]);
    float inertia_0 = gi_value_0((*kernelContext_225->g_gi_lo_0)[int(1)], (*kernelContext_225->g_gi_hi_0)[int(1)]);
    float3 p_sum_0 = float3(gi_value_0((*kernelContext_225->g_gi_lo_0)[int(2)], (*kernelContext_225->g_gi_hi_0)[int(2)]), gi_value_0((*kernelContext_225->g_gi_lo_0)[int(3)], (*kernelContext_225->g_gi_hi_0)[int(3)]), gi_value_0((*kernelContext_225->g_gi_lo_0)[int(4)], (*kernelContext_225->g_gi_hi_0)[int(4)]));
    float inv_mass_8 = (float4(*(kernelContext_225->bodies_0+7U * s_29)) ).w;
    uint _S1645 = a_cs_0(s_29, kernelContext_225);
    uint _S1646 = atomic_load_explicit(kernelContext_225->atom_0+(_S1645 + 4U), memory_order_relaxed);
    if(_S1646 == 0U)
    {
        _S1621 = inv_mass_8 > 0.0f;
    }
    else
    {
        _S1621 = false;
    }
    float inertia_1;
    if(_S1621)
    {
        inertia_1 = inertia_0 - mm_1 * inv_mass_8 * dot(p_sum_0, p_sum_0);
    }
    else
    {
        inertia_1 = inertia_0;
    }
    float w_10 = f0_0 * xn_0 * work_sum_0;
    float m_6 = mm_1 * x2_1 * inertia_1;
    if(any_1)
    {
        any_1 = w_10 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        any_1 = m_6 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    float omega_0;
    if(any_1)
    {
        omega_0 = sqrt(w_10 / m_6);
    }
    else
    {
        omega_0 = 0.0f;
    }
    uint _S1647 = _S1627 + 6U;
    float tau_4 = (float4(*(kernelContext_225->lp_0+_S1647)) ).z;
    if(t_17 == 0U)
    {
        any_1 = count_2 > 0U;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        (*(kernelContext_225->lp_0+_S1647))[int(3)] = omega_0;
    }
    if(omega_0 > 0.0f)
    {
        any_1 = tau_4 > 0.0f;
    }
    else
    {
        any_1 = false;
    }
    if(any_1)
    {
        x2_0 = gi_dlf_0(omega_0 * tau_4 / 3.14159274101257324f);
    }
    else
    {
        x2_0 = 1.0f;
    }
    return x2_0;
}

float gi_depth_0(uint k_63, float3 contact_20, float3 u_16, KernelContext_0 thread* kernelContext_226)
{
    float _S1648 = max(dot((float4(*(kernelContext_226->chunks_0+4U * k_63)) ).xyz - contact_20, u_16), 0.0f);
    uint at_25 = k_63;
    uint hop_0 = 0U;
    for(;;)
    {
        if(hop_0 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S1649 = 4U * at_25;
        float3 _S1650 = (float4(*(kernelContext_226->chunks_0+_S1649)) ).xyz;
        float4 _S1651 = float4(*(kernelContext_226->ext_0+(kernelContext_226->params_0->ext_chunks_0 + _S1649))) ;
        uint _S1652 = (as_type<uint>((_S1651.x)));
        uint _S1653 = (as_type<uint>((_S1651.y)));
        float best_3 = 0.0f;
        uint next_2 = 4294967295U;
        uint e_9 = 0U;
        for(;;)
        {
            if(e_9 < _S1653)
            {
            }
            else
            {
                break;
            }
            uint _S1654 = adj_bond_0(_S1652 + e_9, kernelContext_226);
            uint _S1655 = w_alive_0(kernelContext_226);
            if((*(kernelContext_226->work_0+(_S1655 + _S1654))) == 0U)
            {
                e_9 = e_9 + 1U;
                continue;
            }
            uint4 _S1656 = uint4(*(kernelContext_226->bonds_0+_S1654)) ;
            uint _S1657 = _S1656.x;
            uint o_11;
            if(_S1657 == at_25)
            {
                o_11 = _S1656.y;
            }
            else
            {
                o_11 = _S1657;
            }
            float3 d_29 = (float4(*(kernelContext_226->chunks_0+4U * o_11)) ).xyz - _S1650;
            float along_2 = dot(d_29, u_16);
            bool _S1658;
            if(along_2 > 0.0f)
            {
                _S1658 = (along_2 * along_2) >= (0.25f * dot(d_29, d_29));
            }
            else
            {
                _S1658 = false;
            }
            bool _S1659;
            if(_S1658)
            {
                _S1659 = along_2 > best_3;
            }
            else
            {
                _S1659 = false;
            }
            uint next_3;
            float best_4;
            if(_S1659)
            {
                best_4 = along_2;
                next_3 = o_11;
            }
            else
            {
                best_4 = best_3;
                next_3 = next_2;
            }
            best_3 = best_4;
            next_2 = next_3;
            e_9 = e_9 + 1U;
        }
        if(next_2 == 4294967295U)
        {
            return dot((float4(*(kernelContext_226->chunks_0+_S1649)) ).xyz - contact_20, u_16) + _S1648;
        }
        uint _S1660 = hop_0 + 1U;
        at_25 = next_2;
        hop_0 = _S1660;
    }
    uint _S1661 = a_counters_1(kernelContext_226);
    uint _S1662 = atomic_fetch_or_explicit(kernelContext_226->atom_0+(_S1661 + 3U), 512U, memory_order_relaxed);
    return 0.0f;
}

bool gp_in_cylinder_0(float3 p_24, float3 contact_21, float3 axis_2, float depth_3, float radius_1)
{
    float3 d_30 = p_24 - contact_21;
    float along_3 = dot(d_30, axis_2);
    bool _S1663;
    if(along_3 >= -9.99999997475242708e-07f)
    {
        _S1663 = along_3 <= (depth_3 + 9.99999997475242708e-07f);
    }
    else
    {
        _S1663 = false;
    }
    if(_S1663)
    {
        _S1663 = (length(d_30 - axis_2 * float3(along_3) )) <= (radius_1 + 9.99999997475242708e-07f);
    }
    else
    {
        _S1663 = false;
    }
    return _S1663;
}

bool gi_energy_breaks_0(const JointMaterial_0 thread* mat_2, const JointBond_0 thread* law_1, float4 idx_1, float3 q_lin_7, float3 q_ang_7)
{
    float4 _S1664 = law_1->stiff0_0;
    float kn_0 = law_1->stiff0_0.x;
    float ks_0 = law_1->stiff0_0.y;
    float psi_c_0;
    if(ks_0 > 0.0f)
    {
        float _S1665 = q_lin_7.x;
        float _S1666 = q_lin_7.y;
        psi_c_0 = (_S1665 * _S1665 + _S1666 * _S1666) / ks_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1667 = _S1664.z;
    float l_ts_0;
    if(_S1667 > 0.0f)
    {
        float _S1668 = q_ang_7.x;
        l_ts_0 = _S1668 * _S1668 / _S1667;
    }
    else
    {
        l_ts_0 = 0.0f;
    }
    float _S1669 = psi_c_0 + l_ts_0;
    float _S1670 = _S1664.w;
    if(_S1670 > 0.0f)
    {
        float _S1671 = q_ang_7.y;
        psi_c_0 = _S1671 * _S1671 / _S1670;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1672 = _S1669 + psi_c_0;
    float _S1673 = law_1->stiff1_0.x;
    if(_S1673 > 0.0f)
    {
        float _S1674 = q_ang_7.z;
        psi_c_0 = _S1674 * _S1674 / _S1673;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1675 = _S1672 + psi_c_0;
    float _S1676 = q_lin_7.z;
    bool _S1677;
    if(_S1676 > 0.0f)
    {
        _S1677 = kn_0 > 0.0f;
    }
    else
    {
        _S1677 = false;
    }
    if(_S1677)
    {
        psi_c_0 = _S1676 * _S1676 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float psi_ts_0 = 0.5f * (_S1675 + psi_c_0);
    if(_S1676 < 0.0f)
    {
        _S1677 = kn_0 > 0.0f;
    }
    else
    {
        _S1677 = false;
    }
    if(_S1677)
    {
        psi_c_0 = 0.5f * _S1676 * _S1676 / kn_0;
    }
    else
    {
        psi_c_0 = 0.0f;
    }
    float _S1678 = idx_1.x;
    float _S1679 = idx_1.y;
    bool tension_1 = _S1678 >= _S1679;
    if(tension_1)
    {
        l_ts_0 = _S1678;
    }
    else
    {
        l_ts_0 = _S1679;
    }
    float g_ts_0;
    if(tension_1)
    {
        g_ts_0 = mat_2->energy_0.y;
    }
    else
    {
        g_ts_0 = mat_2->energy_0.z;
    }
    float _S1680 = max(idx_1.z, idx_1.w);
    float a_12 = law_1->geom0_0.x;
    if(l_ts_0 > 1.0f)
    {
        _S1677 = psi_ts_0 >= (g_ts_0 * a_12 * l_ts_0);
    }
    else
    {
        _S1677 = false;
    }
    if(_S1677)
    {
        _S1677 = true;
    }
    else
    {
        if(_S1680 > 1.0f)
        {
            _S1677 = psi_c_0 > 0.0f;
        }
        else
        {
            _S1677 = false;
        }
        if(_S1677)
        {
            _S1677 = psi_c_0 >= (mat_2->energy_0.w * a_12 * _S1680);
        }
        else
        {
            _S1677 = false;
        }
    }
    return _S1677;
}

float gp_fracture_energy_0(const JointMaterial_0 thread* mat_3, const JointBond_0 thread* law_2, float4 idx_2, float3 q_lin_8, float3 q_ang_8, bool energy_rule_0)
{
    float _S1681 = idx_2.x;
    float _S1682 = idx_2.y;
    bool tension_2 = _S1681 >= _S1682;
    float l_ts_1;
    if(tension_2)
    {
        l_ts_1 = _S1681;
    }
    else
    {
        l_ts_1 = _S1682;
    }
    float g_ts_1;
    if(tension_2)
    {
        g_ts_1 = mat_3->energy_0.y;
    }
    else
    {
        g_ts_1 = mat_3->energy_0.z;
    }
    float _S1683 = max(idx_2.z, idx_2.w);
    float a_13 = law_2->geom0_0.x;
    bool _S1684 = _S1683 > l_ts_1;
    bool crushing_0;
    if(energy_rule_0)
    {
        float4 _S1685 = law_2->stiff0_0;
        float kn_1 = law_2->stiff0_0.x;
        float ks_1 = law_2->stiff0_0.y;
        float psi_c_1;
        if(ks_1 > 0.0f)
        {
            float _S1686 = q_lin_8.x;
            float _S1687 = q_lin_8.y;
            psi_c_1 = (_S1686 * _S1686 + _S1687 * _S1687) / ks_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float _S1688 = _S1685.z;
        float r_ts_0;
        if(_S1688 > 0.0f)
        {
            float _S1689 = q_ang_8.x;
            r_ts_0 = _S1689 * _S1689 / _S1688;
        }
        else
        {
            r_ts_0 = 0.0f;
        }
        float _S1690 = psi_c_1 + r_ts_0;
        float _S1691 = _S1685.w;
        if(_S1691 > 0.0f)
        {
            float _S1692 = q_ang_8.y;
            psi_c_1 = _S1692 * _S1692 / _S1691;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float _S1693 = _S1690 + psi_c_1;
        float _S1694 = law_2->stiff1_0.x;
        if(_S1694 > 0.0f)
        {
            float _S1695 = q_ang_8.z;
            psi_c_1 = _S1695 * _S1695 / _S1694;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float _S1696 = _S1693 + psi_c_1;
        float _S1697 = q_lin_8.z;
        if(_S1697 > 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = _S1697 * _S1697 / kn_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        float psi_ts_1 = 0.5f * (_S1696 + psi_c_1);
        if(_S1697 < 0.0f)
        {
            crushing_0 = kn_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            psi_c_1 = 0.5f * _S1697 * _S1697 / kn_1;
        }
        else
        {
            psi_c_1 = 0.0f;
        }
        if(l_ts_1 > 1.0f)
        {
            crushing_0 = g_ts_1 > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        if(crushing_0)
        {
            r_ts_0 = psi_ts_1 / (g_ts_1 * a_13 * l_ts_1);
        }
        else
        {
            r_ts_0 = 0.0f;
        }
        if(_S1683 > 1.0f)
        {
            crushing_0 = (mat_3->energy_0.w) > 0.0f;
        }
        else
        {
            crushing_0 = false;
        }
        float r_c_0;
        if(crushing_0)
        {
            r_c_0 = psi_c_1 / (mat_3->energy_0.w * a_13 * _S1683);
        }
        else
        {
            r_c_0 = 0.0f;
        }
        crushing_0 = r_c_0 > r_ts_0;
    }
    else
    {
        crushing_0 = _S1684;
    }
    if(crushing_0)
    {
        l_ts_1 = mat_3->energy_0.w;
    }
    else
    {
        l_ts_1 = g_ts_1;
    }
    return l_ts_1 * a_13;
}

void gp_verdict_break_0(uint i_27, uint s_30, float scale_6, float3 contact_22, float3 axis_3, float depth_4, float radius_2, float local_1, KernelContext_0 thread* kernelContext_227)
{
    uint4 _S1698 = uint4(*(kernelContext_227->bonds_0+i_27)) ;
    LpBond_0 _S1699 = lp_bond_0(i_27, kernelContext_227);
    float r_32 = length(_S1699.centroid_0 - contact_22);
    if(r_32 <= local_1)
    {
        return;
    }
    bool near_0;
    if(r_32 <= depth_4)
    {
        near_0 = true;
    }
    else
    {
        near_0 = gp_in_cylinder_0(_S1699.centroid_0, contact_22, axis_3, depth_4, radius_2);
    }
    float f_14;
    if(near_0)
    {
        f_14 = kernelContext_227->params_0->gi_scale_0;
    }
    else
    {
        f_14 = scale_6;
    }
    uint _S1700 = _S1698.x;
    uint _S1701 = _S1698.y;
    thread LpBond_0 _S1702 = _S1699;
    thread float3 q_lin_9;
    thread float3 q_ang_9;
    st_force_0(&_S1702, _S1700, _S1701, 14U, 0U, &q_lin_9, &q_ang_9, kernelContext_227);
    q_lin_9 = q_lin_9 * float3(f_14) ;
    q_ang_9 = q_ang_9 * float3(f_14) ;
    if((kernelContext_227->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1703 = _S1699;
        thread float3 b_lin_1;
        thread float3 b_ang_1;
        lp_force_0(&_S1703, _S1700, _S1701, 0U, &b_lin_1, &b_ang_1, kernelContext_227);
        q_lin_9 = q_lin_9 + b_lin_1;
        q_ang_9 = q_ang_9 + b_ang_1;
    }
    thread JointBond_0 _S1704 = _S1699.law_0;
    Measures_0 _S1705 = stress_measures_0(&_S1704, q_lin_9, q_ang_9);
    JointMaterial_0 _S1706 = lp_material_0(_S1699.law_0.ids_3.x, kernelContext_227);
    float _S1707 = _S1699.law_0.geom1_0.w;
    thread JointMaterial_0 _S1708 = _S1706;
    thread JointBond_0 _S1709 = _S1699.law_0;
    thread Measures_0 _S1710 = _S1705;
    float4 _S1711 = failure_indices_0(&_S1708, &_S1709, &_S1710, _S1707);
    bool broken_0;
    if(near_0)
    {
        broken_0 = (max(max(_S1711.x, _S1711.y), max(_S1711.z, _S1711.w))) >= 1.0f;
    }
    else
    {
        thread JointMaterial_0 _S1712 = _S1706;
        thread JointBond_0 _S1713 = _S1699.law_0;
        bool _S1714 = gi_energy_breaks_0(&_S1712, &_S1713, _S1711, q_lin_9, q_ang_9);
        broken_0 = _S1714;
    }
    if(broken_0)
    {
        uint _S1715 = w_alive_0(kernelContext_227);
        *(kernelContext_227->work_0+(_S1715 + i_27)) = 0U;
        uint _S1716 = a_dirty_0(kernelContext_227);
        uint _S1717 = atomic_fetch_or_explicit(kernelContext_227->atom_0+(_S1716 + s_30), 1U, memory_order_relaxed);
        uint _S1718 = a_counters_1(kernelContext_227);
        uint _S1719 = atomic_fetch_add_explicit(kernelContext_227->atom_0+_S1718, 1U, memory_order_relaxed);
        uint _S1720 = atomic_fetch_add_explicit(kernelContext_227->atom_0+(_S1718 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_27, kernelContext_227);
        uint _S1721 = atomic_fetch_add_explicit(kernelContext_227->atom_0+(_S1718 + 17U), 1U, memory_order_relaxed);
        if((kernelContext_227->params_0->gi_mode_0) == 7U)
        {
            broken_0 = radius_2 >= 0.0f;
        }
        else
        {
            broken_0 = false;
        }
        if(broken_0)
        {
            uint _S1722 = a_il_0(s_30, kernelContext_227);
            uint _S1723 = _S1722 + 4U;
            bool _S1724 = !near_0;
            thread JointMaterial_0 _S1725 = _S1706;
            thread JointBond_0 _S1726 = _S1699.law_0;
            float _S1727 = gp_fracture_energy_0(&_S1725, &_S1726, _S1711, q_lin_9, q_ang_9, _S1724);
            add64_0(_S1723, _S1727, 1024.0f, kernelContext_227);
        }
    }
    return;
}

void gp_verdict_0(uint s_31, uint t_18, uint base_4, uint count_3, KernelContext_0 thread* kernelContext_228)
{
    float _S1728 = kernelContext_228->params_0->gi_scale_0;
    float _S1729 = gi_factor_0(s_31, t_18, base_4, count_3, kernelContext_228);
    float _S1730 = _S1728 * _S1729;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint _S1731 = 7U * s_31;
    thread Quat_0 sq_0;
    thread float3 s_origin_0;
    structure_pose_0(s_31, _S1731, &sq_0, &s_origin_0, kernelContext_228);
    uint _S1732 = lp_body_0(s_31, kernelContext_228);
    float4 _S1733 = float4(*(kernelContext_228->lp_0+(_S1732 + 2U))) ;
    float4 _S1734 = float4(*(kernelContext_228->lp_0+(_S1732 + 3U))) ;
    float4 _S1735 = float4(*(kernelContext_228->lp_0+(_S1732 + 4U))) ;
    float4 _S1736 = float4(*(kernelContext_228->lp_0+(_S1732 + 5U))) ;
    thread Quat_0 _S1737 = sq_0;
    Quat_0 _S1738 = conj_0(&_S1737);
    float3 _S1739 = _S1733.xyz;
    float3 _S1740 = _S1739 - s_origin_0;
    thread Quat_0 _S1741 = _S1738;
    float3 _S1742 = rotate_0(&_S1741, _S1740);
    thread Quat_0 _S1743 = sq_0;
    Quat_0 _S1744 = conj_0(&_S1743);
    float3 _S1745 = _S1734.xyz;
    thread Quat_0 _S1746 = _S1744;
    float3 _S1747 = rotate_0(&_S1746, _S1745);
    uint _S1748 = a_cs_0(s_31, kernelContext_228);
    uint _S1749 = atomic_load_explicit(kernelContext_228->atom_0+(_S1748 + 1U), memory_order_relaxed);
    uint entry_4 = _S1749 - 1U;
    uint _S1750 = atomic_load_explicit(kernelContext_228->atom_0+(_S1748 + 11U), memory_order_relaxed);
    bool instep_0 = _S1750 != 0U;
    float local_2;
    if(instep_0)
    {
        local_2 = 0.0f;
    }
    else
    {
        local_2 = _S1735.x;
    }
    bool _S1751;
    if(instep_0)
    {
        _S1751 = count_3 > 0U;
    }
    else
    {
        _S1751 = false;
    }
    float depth_5;
    if(_S1751)
    {
        float _S1752 = gi_depth_0(entry_4, _S1742, _S1747, kernelContext_228);
        depth_5 = _S1752;
    }
    else
    {
        depth_5 = local_2;
    }
    float _S1753 = max(_S1735.y, 0.00100000004749745f);
    float _S1754 = max(_S1734.w, 0.00100000004749745f);
    float radius_3;
    if(instep_0)
    {
        radius_3 = depth_5 + sqrt(_S1753 * pow(15.0f * _S1735.x * _S1754 * _S1754 / (16.0f * (1.0f / (1.0f / max(_S1735.z, 1.0f) + 1.0f / (float4(*(kernelContext_228->geometry_0+(3U * entry_4 + 1U))) ).w)) * sqrt(_S1753)), 0.40000000596046448f));
    }
    else
    {
        radius_3 = -1.0f;
    }
    if((kernelContext_228->params_0->gi_mode_0) == 7U)
    {
        _S1751 = instep_0;
    }
    else
    {
        _S1751 = false;
    }
    uint j_15;
    if(_S1751)
    {
        j_15 = 1U;
    }
    else
    {
        j_15 = 0U;
    }
    bool plug_2 = (group_uniform_0(j_15, t_18)) != 0U;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    j_15 = t_18;
    for(;;)
    {
        if(j_15 < count_3)
        {
        }
        else
        {
            break;
        }
        uint _S1755 = w_cs_list_0(kernelContext_228);
        uint k_64 = *(kernelContext_228->work_0+(_S1755 + base_4 + j_15));
        uint e_10;
        if(plug_2)
        {
            uint _S1756 = s_31 + 1U;
            if(gp_in_cylinder_0((float4(*(kernelContext_228->chunks_0+4U * k_64)) ).xyz, _S1742, _S1747, depth_5, radius_3))
            {
                e_10 = 0U;
            }
            else
            {
                e_10 = 2147483648U;
            }
            uint mark_5 = _S1756 | e_10;
            if(k_64 == entry_4)
            {
                _S1751 = true;
            }
            else
            {
                bool _S1757 = il_crossed_0(k_64, _S1739 - _S1745 * float3(_S1753) , _S1745, depth_5 + 2.0f * _S1753, _S1753, kernelContext_228);
                _S1751 = _S1757;
            }
            uint mark_6;
            if(_S1751)
            {
                mark_6 = mark_5 | 1073741824U;
            }
            else
            {
                mark_6 = mark_5;
            }
            uint _S1758 = w_carry_0(kernelContext_228);
            *(kernelContext_228->work_0+(_S1758 + k_64)) = mark_6;
        }
        float4 _S1759 = float4(*(kernelContext_228->ext_0+(kernelContext_228->params_0->ext_chunks_0 + 4U * k_64))) ;
        uint _S1760 = (as_type<uint>((_S1759.x)));
        uint _S1761 = (as_type<uint>((_S1759.y)));
        e_10 = 0U;
        for(;;)
        {
            if(e_10 < _S1761)
            {
            }
            else
            {
                break;
            }
            uint _S1762 = adj_bond_0(_S1760 + e_10, kernelContext_228);
            if(((uint4(*(kernelContext_228->bonds_0+_S1762)) ).x) == k_64)
            {
                uint _S1763 = w_alive_0(kernelContext_228);
                _S1751 = (*(kernelContext_228->work_0+(_S1763 + _S1762))) != 0U;
            }
            else
            {
                _S1751 = false;
            }
            if(_S1751)
            {
                gp_verdict_break_0(_S1762, s_31, _S1730, _S1742, _S1747, depth_5, radius_3, local_2, kernelContext_228);
            }
            e_10 = e_10 + 1U;
        }
        j_15 = j_15 + 256U;
    }
    if(!plug_2)
    {
        return;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if(t_18 == 0U)
    {
        uint _S1764 = a_dirty_0(kernelContext_228);
        uint _S1765 = atomic_load_explicit(kernelContext_228->atom_0+(_S1764 + s_31), memory_order_relaxed);
        _S1751 = _S1765 != 0U;
    }
    else
    {
        _S1751 = false;
    }
    if(_S1751)
    {
        uint _S1766 = a_il_0(s_31, kernelContext_228);
        float _S1767 = read64_0(_S1766 + 4U, 1024.0f, kernelContext_228);
        float m_s_1 = _S1736.z;
        il_impulse_0(s_31, (as_type<uint>((_S1735.w))), m_s_1, _S1739, _S1745, m_s_1 * (_S1754 - sqrt(max(_S1754 * _S1754 - 2.0f * _S1767 / m_s_1, 0.0f))), kernelContext_228);
        *(kernelContext_228->lp_0+_S1732) = packed_float4(float4((float4(*(kernelContext_228->bodies_0+(_S1731 + 3U))) ).xyz, 0.0f)) ;
    }
    return;
}

void gi_verdict_break_0(uint i_28, uint s_32, float scale_7, float3 contact_23, float depth_6, float local_3, KernelContext_0 thread* kernelContext_229)
{
    uint4 _S1768 = uint4(*(kernelContext_229->bonds_0+i_28)) ;
    LpBond_0 _S1769 = lp_bond_0(i_28, kernelContext_229);
    float r_33 = length(_S1769.centroid_0 - contact_23);
    if(r_33 <= local_3)
    {
        return;
    }
    bool near_1 = r_33 <= depth_6;
    bool energy_1;
    if((kernelContext_229->params_0->gi_mode_0) == 5U)
    {
        energy_1 = true;
    }
    else
    {
        energy_1 = near_1;
    }
    float f_15;
    if(energy_1)
    {
        f_15 = kernelContext_229->params_0->gi_scale_0;
    }
    else
    {
        f_15 = scale_7;
    }
    uint _S1770 = _S1768.x;
    uint _S1771 = _S1768.y;
    thread LpBond_0 _S1772 = _S1769;
    thread float3 q_lin_10;
    thread float3 q_ang_10;
    st_force_0(&_S1772, _S1770, _S1771, 14U, 0U, &q_lin_10, &q_ang_10, kernelContext_229);
    q_lin_10 = q_lin_10 * float3(f_15) ;
    q_ang_10 = q_ang_10 * float3(f_15) ;
    if((kernelContext_229->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1773 = _S1769;
        thread float3 b_lin_2;
        thread float3 b_ang_2;
        lp_force_0(&_S1773, _S1770, _S1771, 0U, &b_lin_2, &b_ang_2, kernelContext_229);
        q_lin_10 = q_lin_10 + b_lin_2;
        q_ang_10 = q_ang_10 + b_ang_2;
    }
    thread JointBond_0 _S1774 = _S1769.law_0;
    Measures_0 _S1775 = stress_measures_0(&_S1774, q_lin_10, q_ang_10);
    JointMaterial_0 _S1776 = lp_material_0(_S1769.law_0.ids_3.x, kernelContext_229);
    float _S1777 = _S1769.law_0.geom1_0.w;
    thread JointMaterial_0 _S1778 = _S1776;
    thread JointBond_0 _S1779 = _S1769.law_0;
    thread Measures_0 _S1780 = _S1775;
    float4 _S1781 = failure_indices_0(&_S1778, &_S1779, &_S1780, _S1777);
    if((kernelContext_229->params_0->gi_mode_0) == 5U)
    {
        energy_1 = true;
    }
    else
    {
        if((kernelContext_229->params_0->gi_mode_0) == 4U)
        {
            energy_1 = !near_1;
        }
        else
        {
            energy_1 = false;
        }
    }
    bool broken_1;
    if(energy_1)
    {
        thread JointMaterial_0 _S1782 = _S1776;
        thread JointBond_0 _S1783 = _S1769.law_0;
        bool _S1784 = gi_energy_breaks_0(&_S1782, &_S1783, _S1781, q_lin_10, q_ang_10);
        broken_1 = _S1784;
    }
    else
    {
        broken_1 = (max(max(_S1781.x, _S1781.y), max(_S1781.z, _S1781.w))) >= 1.0f;
    }
    if(broken_1)
    {
        uint _S1785 = w_alive_0(kernelContext_229);
        *(kernelContext_229->work_0+(_S1785 + i_28)) = 0U;
        uint _S1786 = a_dirty_0(kernelContext_229);
        uint _S1787 = atomic_fetch_or_explicit(kernelContext_229->atom_0+(_S1786 + s_32), 1U, memory_order_relaxed);
        uint _S1788 = a_counters_1(kernelContext_229);
        uint _S1789 = atomic_fetch_add_explicit(kernelContext_229->atom_0+_S1788, 1U, memory_order_relaxed);
        uint _S1790 = atomic_fetch_add_explicit(kernelContext_229->atom_0+(_S1788 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_28, kernelContext_229);
        uint _S1791 = atomic_fetch_add_explicit(kernelContext_229->atom_0+(_S1788 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

void gi_verdict_0(uint s_33, uint t_19, uint base_5, uint count_4, KernelContext_0 thread* kernelContext_230)
{
    if((kernelContext_230->params_0->gi_mode_0) >= 6U)
    {
        gp_verdict_0(s_33, t_19, base_5, count_4, kernelContext_230);
        return;
    }
    float scale_8 = kernelContext_230->params_0->gi_scale_0;
    float scale_9;
    if((kernelContext_230->params_0->gi_mode_0) != 5U)
    {
        float _S1792 = gi_factor_0(s_33, t_19, base_5, count_4, kernelContext_230);
        float scale_10 = scale_8 * _S1792;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        scale_9 = scale_10;
    }
    else
    {
        scale_9 = scale_8;
    }
    uint _S1793 = a_cs_0(s_33, kernelContext_230);
    uint _S1794 = atomic_load_explicit(kernelContext_230->atom_0+(_S1793 + 11U), memory_order_relaxed);
    bool predicted_0 = _S1794 == 0U;
    float local_4;
    if(predicted_0)
    {
        uint _S1795 = lp_body_0(s_33, kernelContext_230);
        local_4 = (float4(*(kernelContext_230->lp_0+(_S1795 + 4U))) ).x;
    }
    else
    {
        local_4 = 0.0f;
    }
    thread Quat_0 sq_1;
    thread float3 s_origin_1;
    structure_pose_0(s_33, 7U * s_33, &sq_1, &s_origin_1, kernelContext_230);
    thread Quat_0 _S1796 = sq_1;
    Quat_0 _S1797 = conj_0(&_S1796);
    uint _S1798 = lp_body_0(s_33, kernelContext_230);
    float3 _S1799 = (float4(*(kernelContext_230->lp_0+(_S1798 + 2U))) ).xyz - s_origin_1;
    thread Quat_0 _S1800 = _S1797;
    float3 _S1801 = rotate_0(&_S1800, _S1799);
    bool _S1802;
    if(!predicted_0)
    {
        _S1802 = count_4 > 0U;
    }
    else
    {
        _S1802 = false;
    }
    float depth_7;
    if(_S1802)
    {
        thread Quat_0 _S1803 = sq_1;
        Quat_0 _S1804 = conj_0(&_S1803);
        float3 _S1805 = (float4(*(kernelContext_230->lp_0+(_S1798 + 3U))) ).xyz;
        thread Quat_0 _S1806 = _S1804;
        float3 _S1807 = rotate_0(&_S1806, _S1805);
        uint _S1808 = atomic_load_explicit(kernelContext_230->atom_0+(_S1793 + 1U), memory_order_relaxed);
        float _S1809 = gi_depth_0(_S1808 - 1U, _S1801, _S1807, kernelContext_230);
        depth_7 = _S1809;
    }
    else
    {
        depth_7 = local_4;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint j_16 = t_19;
    for(;;)
    {
        if(j_16 < count_4)
        {
        }
        else
        {
            break;
        }
        uint _S1810 = w_cs_list_0(kernelContext_230);
        uint device* _S1811 = kernelContext_230->work_0+(_S1810 + base_5 + j_16);
        uint k_65 = *_S1811;
        float4 _S1812 = float4(*(kernelContext_230->ext_0+(kernelContext_230->params_0->ext_chunks_0 + 4U * *_S1811))) ;
        uint _S1813 = (as_type<uint>((_S1812.x)));
        uint _S1814 = (as_type<uint>((_S1812.y)));
        uint e_11 = 0U;
        for(;;)
        {
            if(e_11 < _S1814)
            {
            }
            else
            {
                break;
            }
            uint _S1815 = adj_bond_0(_S1813 + e_11, kernelContext_230);
            if(((uint4(*(kernelContext_230->bonds_0+_S1815)) ).x) == k_65)
            {
                uint _S1816 = w_alive_0(kernelContext_230);
                _S1802 = (*(kernelContext_230->work_0+(_S1816 + _S1815))) != 0U;
            }
            else
            {
                _S1802 = false;
            }
            if(_S1802)
            {
                gi_verdict_break_0(_S1815, s_33, scale_9, _S1801, depth_7, local_4, kernelContext_230);
            }
            e_11 = e_11 + 1U;
        }
        j_16 = j_16 + 256U;
    }
    return;
}

void gi_break_0(uint i_29, uint s_34, float scale_11, float3 contact_24, float local_5, KernelContext_0 thread* kernelContext_231)
{
    uint4 _S1817 = uint4(*(kernelContext_231->bonds_0+i_29)) ;
    LpBond_0 _S1818 = lp_bond_0(i_29, kernelContext_231);
    if((length(_S1818.centroid_0 - contact_24)) <= local_5)
    {
        return;
    }
    uint _S1819 = _S1817.x;
    uint _S1820 = _S1817.y;
    thread LpBond_0 _S1821 = _S1818;
    thread float3 q_lin_11;
    thread float3 q_ang_11;
    st_force_0(&_S1821, _S1819, _S1820, 14U, 0U, &q_lin_11, &q_ang_11, kernelContext_231);
    float3 _S1822 = float3(scale_11) ;
    q_lin_11 = q_lin_11 * _S1822;
    q_ang_11 = q_ang_11 * _S1822;
    if((kernelContext_231->params_0->load_model_0) == 1U)
    {
        thread LpBond_0 _S1823 = _S1818;
        thread float3 b_lin_3;
        thread float3 b_ang_3;
        lp_force_0(&_S1823, _S1819, _S1820, 0U, &b_lin_3, &b_ang_3, kernelContext_231);
        q_lin_11 = q_lin_11 + b_lin_3;
        q_ang_11 = q_ang_11 + b_ang_3;
    }
    thread JointBond_0 _S1824 = _S1818.law_0;
    Measures_0 _S1825 = stress_measures_0(&_S1824, q_lin_11, q_ang_11);
    JointMaterial_0 _S1826 = lp_material_0(_S1818.law_0.ids_3.x, kernelContext_231);
    float _S1827 = _S1818.law_0.geom1_0.w;
    thread JointMaterial_0 _S1828 = _S1826;
    thread JointBond_0 _S1829 = _S1818.law_0;
    thread Measures_0 _S1830 = _S1825;
    float4 _S1831 = failure_indices_0(&_S1828, &_S1829, &_S1830, _S1827);
    if((max(max(_S1831.x, _S1831.y), max(_S1831.z, _S1831.w))) >= 1.0f)
    {
        uint _S1832 = w_alive_0(kernelContext_231);
        *(kernelContext_231->work_0+(_S1832 + i_29)) = 0U;
        uint _S1833 = a_dirty_0(kernelContext_231);
        uint _S1834 = atomic_fetch_or_explicit(kernelContext_231->atom_0+(_S1833 + s_34), 1U, memory_order_relaxed);
        uint _S1835 = a_counters_1(kernelContext_231);
        uint _S1836 = atomic_fetch_add_explicit(kernelContext_231->atom_0+_S1835, 1U, memory_order_relaxed);
        uint _S1837 = atomic_fetch_add_explicit(kernelContext_231->atom_0+(_S1835 + 1U), 1U, memory_order_relaxed);
        event_broken_0(i_29, kernelContext_231);
        uint _S1838 = atomic_fetch_add_explicit(kernelContext_231->atom_0+(_S1835 + 17U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_gi_solve(uint3 group_4 [[threadgroup_position_in_grid]], uint3 thread_7 [[thread_position_in_threadgroup]], FractureParams_0 constant* params_89 [[buffer(0)]], atomic<uint> device* atom_89 [[buffer(5)]], uint device* work_89 [[buffer(4)]], uint device* sort_89 [[buffer(11)]], packed_float4 device* loads_89 [[buffer(12)]], packed_float4 device* frames_89 [[buffer(6)]], packed_float4 device* bodies_89 [[buffer(7)]], packed_float4 device* chunks_89 [[buffer(1)]], Record_natural_0 device* manifolds_89 [[buffer(10)]], packed_uint4 device* bonds_89 [[buffer(2)]], uint device* args_89 [[buffer(13)]], uint device* info_89 [[buffer(15)]], ScanParams_0 constant* scan_89 [[buffer(14)]], packed_float4 device* parts_89 [[buffer(3)]], packed_float4 device* colliders_89 [[buffer(8)]], packed_uint4 device* collider_info_89 [[buffer(9)]], packed_float4 device* view_chunks_89 [[buffer(17)]], ViewParams_0 constant* view_89 [[buffer(16)]], packed_float4 device* objects_89 [[buffer(18)]], uint device* shot_bodies_89 [[buffer(20)]], float device* lines_89 [[buffer(19)]], packed_float4 device* geometry_89 [[buffer(21)]], packed_float4 device* shots_89 [[buffer(22)]], packed_float4 device* lp_89 [[buffer(24)]], packed_float4 device* ext_92 [[buffer(23)]], packed_float4 device* engine_contacts_89 [[buffer(25)]], CrushParams_0 constant* crush_89 [[buffer(28)]], packed_float4 device* crush_rw_89 [[buffer(27)]], packed_float4 device* crush_tab_89 [[buffer(26)]], packed_float4 device* sw_89 [[buffer(29)]])
{
    bool _S1839;
    uint j3_1;
    thread KernelContext_0 kernelContext_232;
    (&kernelContext_232)->params_0 = params_89;
    (&kernelContext_232)->atom_0 = atom_89;
    (&kernelContext_232)->work_0 = work_89;
    (&kernelContext_232)->sort_0 = sort_89;
    (&kernelContext_232)->loads_0 = loads_89;
    (&kernelContext_232)->frames_0 = frames_89;
    (&kernelContext_232)->bodies_0 = bodies_89;
    (&kernelContext_232)->chunks_0 = chunks_89;
    (&kernelContext_232)->manifolds_0 = manifolds_89;
    (&kernelContext_232)->bonds_0 = bonds_89;
    (&kernelContext_232)->args_0 = args_89;
    (&kernelContext_232)->info_0 = info_89;
    (&kernelContext_232)->scan_0 = scan_89;
    (&kernelContext_232)->parts_0 = parts_89;
    (&kernelContext_232)->colliders_0 = colliders_89;
    (&kernelContext_232)->collider_info_0 = collider_info_89;
    (&kernelContext_232)->view_chunks_0 = view_chunks_89;
    (&kernelContext_232)->view_0 = view_89;
    (&kernelContext_232)->objects_0 = objects_89;
    (&kernelContext_232)->shot_bodies_0 = shot_bodies_89;
    (&kernelContext_232)->lines_0 = lines_89;
    (&kernelContext_232)->geometry_0 = geometry_89;
    (&kernelContext_232)->shots_0 = shots_89;
    (&kernelContext_232)->lp_0 = lp_89;
    (&kernelContext_232)->ext_0 = ext_92;
    (&kernelContext_232)->engine_contacts_0 = engine_contacts_89;
    (&kernelContext_232)->crush_0 = crush_89;
    (&kernelContext_232)->crush_rw_0 = crush_rw_89;
    (&kernelContext_232)->crush_tab_0 = crush_tab_89;
    (&kernelContext_232)->sw_0 = sw_89;
    threadgroup array<uint, int(1024)> g_scan_89;
    (&kernelContext_232)->g_scan_0 = &g_scan_89;
    threadgroup array<float, int(64)> g_il_best_89;
    (&kernelContext_232)->g_il_best_0 = &g_il_best_89;
    threadgroup array<float, int(256)> g_gi_x_89;
    (&kernelContext_232)->g_gi_x_0 = &g_gi_x_89;
    threadgroup array<float, int(256)> g_gi_m_89;
    (&kernelContext_232)->g_gi_m_0 = &g_gi_m_89;
    threadgroup array<uint, int(1280)> g_gi_lo_89;
    (&kernelContext_232)->g_gi_lo_0 = &g_gi_lo_89;
    threadgroup array<uint, int(1280)> g_gi_hi_89;
    (&kernelContext_232)->g_gi_hi_0 = &g_gi_hi_89;
    uint t_20 = thread_7.x;
    uint _S1840 = group_4.x;
    uint _S1841 = a_counters_1(&kernelContext_232);
    uint _S1842 = atomic_load_explicit((&kernelContext_232)->atom_0+(_S1841 + 18U), memory_order_relaxed);
    uint j_17;
    if(_S1840 < _S1842)
    {
        j_17 = 1U;
    }
    else
    {
        j_17 = 0U;
    }
    if((group_uniform_0(j_17, t_20)) == 0U)
    {
        return;
    }
    uint _S1843 = w_cs_bodies_0(&kernelContext_232);
    uint device* _S1844 = (&kernelContext_232)->work_0+(_S1843 + _S1840);
    uint s_35 = *_S1844;
    uint _S1845 = a_cs_0(*_S1844, &kernelContext_232);
    uint base_6 = atomic_load_explicit((&kernelContext_232)->atom_0+(_S1845 + 6U), memory_order_relaxed);
    uint count_5 = atomic_load_explicit((&kernelContext_232)->atom_0+(_S1845 + 5U), memory_order_relaxed);
    j_17 = t_20;
    for(;;)
    {
        if(j_17 < count_5)
        {
        }
        else
        {
            break;
        }
        uint _S1846 = w_cs_list_0(&kernelContext_232);
        cs_load_0(*((&kernelContext_232)->work_0+(_S1846 + base_6 + j_17)), s_35, &kernelContext_232);
        j_17 = j_17 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint j2_3 = t_20;
    for(;;)
    {
        if(j2_3 < count_5)
        {
        }
        else
        {
            break;
        }
        uint _S1847 = w_cs_list_0(&kernelContext_232);
        uint device* _S1848 = (&kernelContext_232)->work_0+(_S1847 + base_6 + j2_3);
        uint k_66 = *_S1848;
        uint _S1849 = st_f_0(*_S1848, 14U);
        if(((float4(*((&kernelContext_232)->lp_0+_S1849)) ).w) == 0.0f)
        {
            bool _S1850 = lp_factor_0(k_66, &kernelContext_232);
            _S1839 = !_S1850;
        }
        else
        {
            _S1839 = false;
        }
        if(_S1839)
        {
            (*((&kernelContext_232)->lp_0+_S1849))[int(3)] = 1.0f;
            uint _S1851 = lp_intact_0(k_66, &kernelContext_232);
            if(_S1851 != 0U)
            {
                uint _S1852 = atomic_fetch_or_explicit((&kernelContext_232)->atom_0+(_S1841 + 3U), 64U, memory_order_relaxed);
            }
        }
        j2_3 = j2_3 + 256U;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint _S1853 = group_uniform_0(clamp(2U * uint(ceil(32.0f * pow(float(max(count_5, 1U)), 0.3333333432674408f))), 256U, (&kernelContext_232)->params_0->gi_sweeps_0), t_20);
    uint sweep_1 = 0U;
    for(;;)
    {
        if(sweep_1 < _S1853)
        {
        }
        else
        {
            break;
        }
        j3_1 = t_20;
        for(;;)
        {
            if(j3_1 < count_5)
            {
            }
            else
            {
                break;
            }
            uint _S1854 = w_cs_list_0(&kernelContext_232);
            st_sweep_0(*((&kernelContext_232)->work_0+(_S1854 + base_6 + j3_1)), 14U, sweep_1 % 2U, (&kernelContext_232)->params_0->cs_c1_0, (&kernelContext_232)->params_0->cs_c2_0, &kernelContext_232);
            j3_1 = j3_1 + 256U;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        sweep_1 = sweep_1 + 1U;
    }
    if(((&kernelContext_232)->params_0->gi_mode_0) >= 3U)
    {
        gi_verdict_0(s_35, t_20, base_6, count_5, &kernelContext_232);
        return;
    }
    float scale_12 = (&kernelContext_232)->params_0->gi_scale_0;
    float scale_13;
    if(((&kernelContext_232)->params_0->gi_mode_0) == 2U)
    {
        float _S1855 = gi_factor_0(s_35, t_20, base_6, count_5, &kernelContext_232);
        float scale_14 = scale_12 * _S1855;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        scale_13 = scale_14;
    }
    else
    {
        scale_13 = scale_12;
    }
    uint _S1856 = atomic_load_explicit((&kernelContext_232)->atom_0+(_S1845 + 11U), memory_order_relaxed);
    float _S1857;
    if(_S1856 == 0U)
    {
        uint _S1858 = lp_body_0(s_35, &kernelContext_232);
        _S1857 = (float4(*((&kernelContext_232)->lp_0+(_S1858 + 4U))) ).x;
    }
    else
    {
        _S1857 = 0.0f;
    }
    thread Quat_0 sq_2;
    thread float3 s_origin_2;
    structure_pose_0(s_35, 7U * s_35, &sq_2, &s_origin_2, &kernelContext_232);
    thread Quat_0 _S1859 = sq_2;
    Quat_0 _S1860 = conj_0(&_S1859);
    uint _S1861 = lp_body_0(s_35, &kernelContext_232);
    float3 _S1862 = (float4(*((&kernelContext_232)->lp_0+(_S1861 + 2U))) ).xyz - s_origin_2;
    thread Quat_0 _S1863 = _S1860;
    float3 _S1864 = rotate_0(&_S1863, _S1862);
    j3_1 = t_20;
    for(;;)
    {
        if(j3_1 < count_5)
        {
        }
        else
        {
            break;
        }
        uint _S1865 = w_cs_list_0(&kernelContext_232);
        uint device* _S1866 = (&kernelContext_232)->work_0+(_S1865 + base_6 + j3_1);
        uint k_67 = *_S1866;
        float4 _S1867 = float4(*((&kernelContext_232)->ext_0+((&kernelContext_232)->params_0->ext_chunks_0 + 4U * *_S1866))) ;
        uint _S1868 = (as_type<uint>((_S1867.x)));
        uint _S1869 = (as_type<uint>((_S1867.y)));
        uint e_12 = 0U;
        for(;;)
        {
            if(e_12 < _S1869)
            {
            }
            else
            {
                break;
            }
            uint _S1870 = adj_bond_0(_S1868 + e_12, &kernelContext_232);
            if(((uint4(*((&kernelContext_232)->bonds_0+_S1870)) ).x) == k_67)
            {
                uint _S1871 = w_alive_0(&kernelContext_232);
                _S1839 = (*((&kernelContext_232)->work_0+(_S1871 + _S1870))) != 0U;
            }
            else
            {
                _S1839 = false;
            }
            if(_S1839)
            {
                gi_break_0(_S1870, s_35, scale_13, _S1864, _S1857, &kernelContext_232);
            }
            e_12 = e_12 + 1U;
        }
        j3_1 = j3_1 + 256U;
    }
    return;
}

bool crushable_0(uint k_68, KernelContext_0 thread* kernelContext_233)
{
    return ((as_type<uint>(((float4(*(kernelContext_233->crush_tab_0+(2U * k_68 + 1U))) ).z))) & 1U) != 0U;
}

uint crush_flags_0(uint k_69, KernelContext_0 thread* kernelContext_234)
{
    return (as_type<uint>(((float4(*(kernelContext_234->crush_rw_0+k_69)) ).w)));
}

void crush_record_0(uint k_70, float4 step_7, uint cause_0, KernelContext_0 thread* kernelContext_235)
{
    float4 _S1872 = float4(*(kernelContext_235->crush_rw_0+k_70)) ;
    uint flags_1 = (as_type<uint>((_S1872.w)));
    uint flags_2;
    if((step_7.w) != 0.0f)
    {
        uint _S1873 = ((flags_1 | 1U) | 2U) | (cause_0 << 4U);
        uint _S1874 = a_counters_1(kernelContext_235);
        uint _S1875 = atomic_fetch_add_explicit(kernelContext_235->atom_0+(_S1874 + 24U), 1U, memory_order_relaxed);
        flags_2 = _S1873;
    }
    else
    {
        flags_2 = flags_1;
    }
    *(kernelContext_235->crush_rw_0+k_70) = packed_float4(float4(step_7.x, max(_S1872.y, step_7.y), max(_S1872.z, step_7.z), (as_type<float>((flags_2))))) ;
    return;
}

[[kernel]] void fr_crush_blast(uint3 id_83 [[thread_position_in_grid]], FractureParams_0 constant* params_90 [[buffer(0)]], atomic<uint> device* atom_90 [[buffer(5)]], uint device* work_90 [[buffer(4)]], uint device* sort_90 [[buffer(11)]], packed_float4 device* loads_90 [[buffer(12)]], packed_float4 device* frames_90 [[buffer(6)]], packed_float4 device* bodies_90 [[buffer(7)]], packed_float4 device* chunks_90 [[buffer(1)]], Record_natural_0 device* manifolds_90 [[buffer(10)]], packed_uint4 device* bonds_90 [[buffer(2)]], uint device* args_90 [[buffer(13)]], uint device* info_90 [[buffer(15)]], ScanParams_0 constant* scan_90 [[buffer(14)]], packed_float4 device* parts_90 [[buffer(3)]], packed_float4 device* colliders_90 [[buffer(8)]], packed_uint4 device* collider_info_90 [[buffer(9)]], packed_float4 device* view_chunks_90 [[buffer(17)]], ViewParams_0 constant* view_90 [[buffer(16)]], packed_float4 device* objects_90 [[buffer(18)]], uint device* shot_bodies_90 [[buffer(20)]], float device* lines_90 [[buffer(19)]], packed_float4 device* geometry_90 [[buffer(21)]], packed_float4 device* shots_90 [[buffer(22)]], packed_float4 device* lp_90 [[buffer(24)]], packed_float4 device* ext_93 [[buffer(23)]], packed_float4 device* engine_contacts_90 [[buffer(25)]], CrushParams_0 constant* crush_90 [[buffer(28)]], packed_float4 device* crush_rw_90 [[buffer(27)]], packed_float4 device* crush_tab_90 [[buffer(26)]], packed_float4 device* sw_90 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_236;
    (&kernelContext_236)->params_0 = params_90;
    (&kernelContext_236)->atom_0 = atom_90;
    (&kernelContext_236)->work_0 = work_90;
    (&kernelContext_236)->sort_0 = sort_90;
    (&kernelContext_236)->loads_0 = loads_90;
    (&kernelContext_236)->frames_0 = frames_90;
    (&kernelContext_236)->bodies_0 = bodies_90;
    (&kernelContext_236)->chunks_0 = chunks_90;
    (&kernelContext_236)->manifolds_0 = manifolds_90;
    (&kernelContext_236)->bonds_0 = bonds_90;
    (&kernelContext_236)->args_0 = args_90;
    (&kernelContext_236)->info_0 = info_90;
    (&kernelContext_236)->scan_0 = scan_90;
    (&kernelContext_236)->parts_0 = parts_90;
    (&kernelContext_236)->colliders_0 = colliders_90;
    (&kernelContext_236)->collider_info_0 = collider_info_90;
    (&kernelContext_236)->view_chunks_0 = view_chunks_90;
    (&kernelContext_236)->view_0 = view_90;
    (&kernelContext_236)->objects_0 = objects_90;
    (&kernelContext_236)->shot_bodies_0 = shot_bodies_90;
    (&kernelContext_236)->lines_0 = lines_90;
    (&kernelContext_236)->geometry_0 = geometry_90;
    (&kernelContext_236)->shots_0 = shots_90;
    (&kernelContext_236)->lp_0 = lp_90;
    (&kernelContext_236)->ext_0 = ext_93;
    (&kernelContext_236)->engine_contacts_0 = engine_contacts_90;
    (&kernelContext_236)->crush_0 = crush_90;
    (&kernelContext_236)->crush_rw_0 = crush_rw_90;
    (&kernelContext_236)->crush_tab_0 = crush_tab_90;
    (&kernelContext_236)->sw_0 = sw_90;
    threadgroup array<uint, int(1024)> g_scan_90;
    (&kernelContext_236)->g_scan_0 = &g_scan_90;
    threadgroup array<float, int(64)> g_il_best_90;
    (&kernelContext_236)->g_il_best_0 = &g_il_best_90;
    threadgroup array<float, int(256)> g_gi_x_90;
    (&kernelContext_236)->g_gi_x_0 = &g_gi_x_90;
    threadgroup array<float, int(256)> g_gi_m_90;
    (&kernelContext_236)->g_gi_m_0 = &g_gi_m_90;
    threadgroup array<uint, int(1280)> g_gi_lo_90;
    (&kernelContext_236)->g_gi_lo_0 = &g_gi_lo_90;
    threadgroup array<uint, int(1280)> g_gi_hi_90;
    (&kernelContext_236)->g_gi_hi_0 = &g_gi_hi_90;
    uint k_71 = id_83.x;
    bool _S1876;
    if(k_71 >= (params_90->chunk_count_0))
    {
        _S1876 = true;
    }
    else
    {
        _S1876 = ((&kernelContext_236)->crush_0->enabled_0) == 0U;
    }
    if(_S1876)
    {
        return;
    }
    float4 _S1877 = float4(*((&kernelContext_236)->crush_rw_0+((&kernelContext_236)->crush_0->r_blast_0 + k_71))) ;
    float _S1878 = _S1877.x;
    if(!(_S1878 > 0.0f))
    {
        _S1876 = !((_S1877.y) > 0.0f);
    }
    else
    {
        _S1876 = false;
    }
    if(_S1876)
    {
        _S1876 = !((_S1877.z) > 0.0f);
    }
    else
    {
        _S1876 = false;
    }
    if(_S1876)
    {
        return;
    }
    *((&kernelContext_236)->crush_rw_0+((&kernelContext_236)->crush_0->r_blast_0 + k_71)) = packed_float4(float4(0.0f) ) ;
    bool _S1879 = crushable_0(k_71, &kernelContext_236);
    if(!_S1879)
    {
        _S1876 = true;
    }
    else
    {
        uint _S1880 = crush_flags_0(k_71, &kernelContext_236);
        _S1876 = (_S1880 & 1U) != 0U;
    }
    if(_S1876)
    {
        return;
    }
    float d_31 = (float4(*((&kernelContext_236)->crush_rw_0+k_71)) ).x + _S1878;
    float4 step_8;
    if(d_31 >= 1.0f)
    {
        step_8 = float4(1.0f, _S1877.y, _S1877.z, 1.0f);
    }
    else
    {
        step_8 = float4(d_31, _S1877.y, _S1877.z, 0.0f);
    }
    crush_record_0(k_71, step_8, 3U, &kernelContext_236);
    return;
}

struct Sym_0
{
    float3 d_32;
    float3 o_12;
};

Sym_0 sym_zero_0()
{
    thread Sym_0 s_36;
    float3 _S1881 = float3(0.0f) ;
    (&s_36)->d_32 = _S1881;
    (&s_36)->o_12 = _S1881;
    return s_36;
}

Sym_0 sym_outer_0(float3 r_34, float3 f_16)
{
    thread Sym_0 s_37;
    (&s_37)->d_32 = r_34 * f_16;
    float _S1882 = r_34.x;
    float _S1883 = f_16.y;
    float _S1884 = r_34.y;
    float _S1885 = f_16.x;
    float _S1886 = f_16.z;
    float _S1887 = r_34.z;
    (&s_37)->o_12 = float3(0.5f)  * float3(_S1882 * _S1883 + _S1884 * _S1885, _S1882 * _S1886 + _S1887 * _S1885, _S1884 * _S1886 + _S1887 * _S1883);
    return s_37;
}

Sym_0 sym_add_0(const Sym_0 thread* a_14, const Sym_0 thread* b_56)
{
    thread Sym_0 s_38;
    (&s_38)->d_32 = a_14->d_32 + b_56->d_32;
    (&s_38)->o_12 = a_14->o_12 + b_56->o_12;
    return s_38;
}

void add_load_0(Sym_0 thread* w_11, float3 thread* f_sum_0, float4 thread* spread_0, float3 r_35, float3 f_17)
{
    Sym_0 _S1888 = sym_outer_0(r_35, f_17);
    thread Sym_0 _S1889 = *w_11;
    thread Sym_0 _S1890 = _S1888;
    Sym_0 _S1891 = sym_add_0(&_S1889, &_S1890);
    *w_11 = _S1891;
    *f_sum_0 = *f_sum_0 + f_17;
    float m_7 = length(f_17);
    *spread_0 = *spread_0 + float4(float3(m_7)  * r_35, m_7);
    return;
}

void flow_virial_0(uint k_72, const Quat_0 thread* q_33, float3 origin_9, float3 centre_1, Sym_0 thread* wf_0, float thread* total_0, KernelContext_0 thread* kernelContext_237)
{
    *wf_0 = sym_zero_0();
    *total_0 = 0.0f;
    float4 _S1892 = float4(*(kernelContext_237->crush_tab_0+(kernelContext_237->crush_0->t_adj_0 + k_72))) ;
    uint first_2 = (as_type<uint>((_S1892.x)));
    uint _S1893 = (as_type<uint>((_S1892.y)));
    uint j_18 = first_2;
    for(;;)
    {
        if(j_18 < (first_2 + _S1893))
        {
        }
        else
        {
            break;
        }
        uint bi_0 = (as_type<uint>(((float4(*(kernelContext_237->crush_tab_0+(kernelContext_237->crush_0->t_list_0 + j_18 / 4U))) )[j_18 % 4U])));
        uint _S1894 = w_alive_0(kernelContext_237);
        if((*(kernelContext_237->work_0+(_S1894 + bi_0))) == 0U)
        {
            j_18 = j_18 + 1U;
            continue;
        }
        float l_7 = (*(kernelContext_237->crush_rw_0+(kernelContext_237->crush_0->r_flow_0 + bi_0 / 4U)))[bi_0 % 4U];
        if(!(((*(kernelContext_237->crush_rw_0+(kernelContext_237->crush_0->r_flow_0 + bi_0 / 4U)))[bi_0 % 4U]) > 0.0f))
        {
            j_18 = j_18 + 1U;
            continue;
        }
        float3 _S1895 = rotate_0(q_33, (float4(*(kernelContext_237->crush_tab_0+(kernelContext_237->crush_0->t_bonds_0 + bi_0))) ).xyz);
        float3 r_36 = origin_9 + _S1895 - centre_1;
        float3 _S1896 = rotate_0(q_33, (float4(*(kernelContext_237->crush_tab_0+(kernelContext_237->crush_0->t_normal_0 + bi_0))) ).xyz);
        float3 out_n_0;
        if((dot(_S1896, r_36)) >= 0.0f)
        {
            out_n_0 = _S1896;
        }
        else
        {
            out_n_0 = - _S1896;
        }
        Sym_0 _S1897 = sym_outer_0(r_36, float3(- l_7)  * out_n_0);
        thread Sym_0 _S1898 = *wf_0;
        thread Sym_0 _S1899 = _S1897;
        Sym_0 _S1900 = sym_add_0(&_S1898, &_S1899);
        *wf_0 = _S1900;
        *total_0 = *total_0 + l_7;
        j_18 = j_18 + 1U;
    }
    return;
}

float4 bond_centroid_0(uint k_73, const Quat_0 thread* q_34, float3 origin_10, float3 centre_2, KernelContext_0 thread* kernelContext_238)
{
    float4 _S1901 = float4(*(kernelContext_238->crush_tab_0+(kernelContext_238->crush_0->t_adj_0 + k_73))) ;
    uint first_3 = (as_type<uint>((_S1901.x)));
    uint _S1902 = (as_type<uint>((_S1901.y)));
    float3 _S1903 = float3(0.0f) ;
    uint j_19 = first_3;
    float3 sum_6 = _S1903;
    float area_1 = 0.0f;
    for(;;)
    {
        if(j_19 < (first_3 + _S1902))
        {
        }
        else
        {
            break;
        }
        uint bi_1 = (as_type<uint>(((float4(*(kernelContext_238->crush_tab_0+(kernelContext_238->crush_0->t_list_0 + j_19 / 4U))) )[j_19 % 4U])));
        uint _S1904 = w_alive_0(kernelContext_238);
        if((*(kernelContext_238->work_0+(_S1904 + bi_1))) == 0U)
        {
            j_19 = j_19 + 1U;
            continue;
        }
        float4 _S1905 = float4(*(kernelContext_238->crush_tab_0+(kernelContext_238->crush_0->t_bonds_0 + bi_1))) ;
        float3 _S1906 = rotate_0(q_34, _S1905.xyz);
        float _S1907 = _S1905.w;
        float area_2 = area_1 + _S1907;
        sum_6 = sum_6 + float3(_S1907)  * (origin_10 + _S1906 - centre_2);
        area_1 = area_2;
        j_19 = j_19 + 1U;
    }
    if(area_1 > 0.0f)
    {
        sum_6 = sum_6 / float3(area_1) ;
    }
    else
    {
        sum_6 = _S1903;
    }
    return float4(sum_6, area_1);
}

Sym_0 balanced_0(const Sym_0 thread* w_12, float3 f_18, float4 spread_1, float4 bonds_91)
{
    float3 at_26;
    if((bonds_91.w) > 0.0f)
    {
        at_26 = bonds_91.xyz;
    }
    else
    {
        float _S1908 = spread_1.w;
        if(_S1908 > 0.0f)
        {
            at_26 = spread_1.xyz / float3(_S1908) ;
        }
        else
        {
            at_26 = float3(0.0f) ;
        }
    }
    thread Sym_0 _S1909 = sym_outer_0(at_26, - f_18);
    Sym_0 _S1910 = sym_add_0(w_12, &_S1909);
    return _S1910;
}

float sym_norm2_0(const Sym_0 thread* s_39)
{
    return dot(s_39->d_32, s_39->d_32) + 2.0f * dot(s_39->o_12, s_39->o_12);
}

float2 crush_invariants_0(const Sym_0 thread* v_19, float volume_0)
{
    float inv_4 = 1.0f / volume_0;
    float xx_0 = v_19->d_32.x * inv_4;
    float yy_0 = v_19->d_32.y * inv_4;
    float zz_0 = v_19->d_32.z * inv_4;
    float xy_0 = v_19->o_12.x * inv_4;
    float xz_0 = v_19->o_12.y * inv_4;
    float yz_0 = v_19->o_12.z * inv_4;
    float p_25 = - (xx_0 + yy_0 + zz_0) / 3.0f;
    float dx_0 = xx_0 + p_25;
    float dy_0 = yy_0 + p_25;
    float dz_0 = zz_0 + p_25;
    return float2(p_25, sqrt(1.5f * max(dx_0 * dx_0 + dy_0 * dy_0 + dz_0 * dz_0 + 2.0f * (xy_0 * xy_0 + xz_0 * xz_0 + yz_0 * yz_0), 0.0f)));
}

float crush_excess_0(float2 pq_0, float4 m0_0)
{
    float _S1911 = pq_0.x;
    if(!(_S1911 > 0.0f))
    {
        return 0.0f;
    }
    float _S1912 = max(pq_0.y - (m0_0.y + m0_0.z * _S1911), _S1911 - m0_0.x);
    float _S1913;
    if(_S1912 > 0.0f)
    {
        _S1913 = _S1912;
    }
    else
    {
        _S1913 = 0.0f;
    }
    return _S1913;
}

float4 crush_two_0(const Sym_0 thread* a_15, float dt_a_0, const Sym_0 thread* b_57, float dt_b_0, uint k_74, float damage_2, KernelContext_0 thread* kernelContext_239)
{
    uint _S1914 = 2U * k_74;
    float4 _S1915 = float4(*(kernelContext_239->crush_tab_0+_S1914)) ;
    float4 _S1916 = float4(*(kernelContext_239->crush_tab_0+(_S1914 + 1U))) ;
    float _S1917 = _S1916.y;
    float2 _S1918 = crush_invariants_0(a_15, _S1917);
    float2 _S1919 = crush_invariants_0(b_57, _S1917);
    float ea_0 = crush_excess_0(_S1918, _S1915);
    bool _S1920 = dt_b_0 > 0.0f;
    float eb_0;
    if(_S1920)
    {
        eb_0 = crush_excess_0(_S1919, _S1915);
    }
    else
    {
        eb_0 = 0.0f;
    }
    float d_33 = damage_2 + (ea_0 * ea_0 * dt_a_0 + eb_0 * eb_0 * dt_b_0) / (_S1916.x * _S1915.w);
    float2 peak_2;
    if(_S1920)
    {
        peak_2 = max(_S1918, _S1919);
    }
    else
    {
        peak_2 = _S1918;
    }
    if(d_33 >= 1.0f)
    {
        return float4(1.0f, peak_2, 1.0f);
    }
    return float4(d_33, peak_2, 0.0f);
}

void crush_loads_flow_0(uint k_75, KernelContext_0 thread* kernelContext_240)
{
    uint _S1921 = body_of_0(k_75, kernelContext_240);
    uint b_58 = 7U * _S1921;
    thread Quat_0 q_35;
    thread float3 origin_11;
    structure_pose_0(_S1921, b_58, &q_35, &origin_11, kernelContext_240);
    uint _S1922 = 4U * k_75;
    float4 _S1923 = float4(*(kernelContext_240->chunks_0+_S1922)) ;
    float4 _S1924 = float4(*(kernelContext_240->chunks_0+(_S1922 + 3U))) ;
    float3 _S1925 = _S1923.xyz;
    thread Quat_0 _S1926 = q_35;
    float3 _S1927 = rotate_0(&_S1926, _S1925);
    float3 centre_3 = origin_11 + _S1927;
    float inv_mass_9 = (float4(*(kernelContext_240->bodies_0+b_58)) ).w;
    float _S1928;
    if(inv_mass_9 > 0.0f)
    {
        _S1928 = 1.0f / inv_mass_9;
    }
    else
    {
        _S1928 = float_bits_0(2139095040U);
    }
    float dt_2 = kernelContext_240->params_0->dt_0;
    Sym_0 _S1929 = sym_zero_0();
    thread Sym_0 wa_0 = _S1929;
    float3 _S1930 = float3(0.0f) ;
    thread float3 fa_0 = _S1930;
    float4 _S1931 = float4(0.0f) ;
    thread float4 sa_0 = _S1931;
    thread Sym_0 wb_0 = _S1929;
    thread float3 fb_1 = _S1930;
    thread float4 sb_3 = _S1931;
    uint _S1932 = kernelContext_240->sort_0[k_75];
    uint _S1933 = kernelContext_240->sort_0[kernelContext_240->params_0->chunk_count_0 + 1U + k_75];
    float tau_5 = 0.0f;
    uint i_30 = 0U;
    for(;;)
    {
        if(i_30 < _S1933)
        {
        }
        else
        {
            break;
        }
        Record_natural_0 r_37 = kernelContext_240->manifolds_0[_S1932 + i_30];
        float4 _S1934 = float4(r_37.impulse_0) ;
        float3 _S1935 = _S1934.xyz;
        float j_20 = length(_S1935);
        if(j_20 == 0.0f)
        {
            i_30 = i_30 + 1U;
            continue;
        }
        float4 _S1936 = float4(r_37.other_0) ;
        float m_other_2 = _S1936.x;
        float m_8;
        if(isinf(_S1928))
        {
            if(isinf(m_other_2))
            {
                m_8 = _S1923.w;
            }
            else
            {
                m_8 = m_other_2;
            }
        }
        else
        {
            if(isinf(m_other_2))
            {
                m_8 = _S1928;
            }
            else
            {
                m_8 = _S1928 * m_other_2 / (_S1928 + m_other_2);
            }
        }
        float _S1937 = _S1934.w;
        float _S1938 = min(j_20, 2.0f * m_8 * max(_S1937 - kernelContext_240->params_0->band_0, 0.0f));
        float3 rr_0 = (float4(r_37.point_0) ).xyz - centre_3;
        float3 dir_1 = _S1935 / float3(j_20) ;
        if(_S1938 < j_20)
        {
            add_load_0(&wa_0, &fa_0, &sa_0, rr_0, dir_1 * float3(((j_20 - _S1938) / dt_2)) );
        }
        float tau_6;
        if(_S1938 > 0.0f)
        {
            float _S1939 = _S1924.y;
            float duration_2 = hertz_duration_0(m_8, min(_S1936.z, _S1924.z), 1.0f / ((1.0f - _S1939 * _S1939) / _S1924.x + 1.0f / _S1936.y), _S1937);
            add_load_0(&wb_0, &fb_1, &sb_3, rr_0, dir_1 * float3((3.14159274101257324f * _S1938 / (2.0f * duration_2))) );
            tau_6 = max(tau_5, min(duration_2, dt_2));
        }
        else
        {
            tau_6 = tau_5;
        }
        tau_5 = tau_6;
        i_30 = i_30 + 1U;
    }
    uint _S1940 = frame_parity_0(kernelContext_240);
    uint _S1941 = w_pulses_0(kernelContext_240);
    uint _S1942 = _S1941 + _S1922 + 2U * _S1940;
    uint off_1 = *(kernelContext_240->work_0+_S1942);
    uint _S1943 = *(kernelContext_240->work_0+(_S1942 + 1U));
    uint _S1944 = l_pool_0(_S1940, kernelContext_240);
    uint _S1945 = _S1944 + 3U * off_1;
    uint p_26 = 0U;
    for(;;)
    {
        if(p_26 < _S1943)
        {
        }
        else
        {
            break;
        }
        uint _S1946 = _S1945 + 3U * p_26;
        float4 _S1947 = float4(*(kernelContext_240->loads_0+_S1946)) ;
        float4 _S1948 = float4(*(kernelContext_240->loads_0+(_S1946 + 1U))) ;
        float4 _S1949 = float4(*(kernelContext_240->loads_0+(_S1946 + 2U))) ;
        float mean_2 = pulse_mean_0(_S1947.x, _S1947.y, _S1947.z, _S1947.w, _S1948.w, dt_2);
        if(mean_2 != 0.0f)
        {
            add_load_0(&wa_0, &fa_0, &sa_0, _S1948.xyz - centre_3, _S1949.xyz * float3(mean_2) );
        }
        p_26 = p_26 + 1U;
    }
    thread Quat_0 _S1950 = q_35;
    thread Sym_0 wf_1;
    thread float flow_total_0;
    flow_virial_0(k_75, &_S1950, origin_11, centre_3, &wf_1, &flow_total_0, kernelContext_240);
    bool contact_25;
    if((sa_0.w) > 0.0f)
    {
        contact_25 = true;
    }
    else
    {
        contact_25 = (sb_3.w) > 0.0f;
    }
    bool _S1951;
    if(!contact_25)
    {
        _S1951 = !(flow_total_0 > 0.0f);
    }
    else
    {
        _S1951 = false;
    }
    if(_S1951)
    {
        return;
    }
    Sym_0 _S1952 = wf_1;
    Sym_0 _S1953 = wf_1;
    Sym_0 peak_contact_0;
    Sym_0 base_7;
    Sym_0 peak_3;
    if(contact_25)
    {
        thread Quat_0 _S1954 = q_35;
        float4 _S1955 = bond_centroid_0(k_75, &_S1954, origin_11, centre_3, kernelContext_240);
        thread Sym_0 _S1956 = wa_0;
        Sym_0 _S1957 = balanced_0(&_S1956, fa_0, sa_0, _S1955);
        thread Sym_0 _S1958 = _S1957;
        thread Sym_0 _S1959 = wf_1;
        Sym_0 _S1960 = sym_add_0(&_S1958, &_S1959);
        thread Sym_0 _S1961 = wa_0;
        thread Sym_0 _S1962 = wb_0;
        Sym_0 _S1963 = sym_add_0(&_S1961, &_S1962);
        float3 _S1964 = fa_0 + fb_1;
        float4 _S1965 = sa_0 + sb_3;
        thread Sym_0 _S1966 = _S1963;
        Sym_0 _S1967 = balanced_0(&_S1966, _S1964, _S1965, _S1955);
        thread Sym_0 _S1968 = _S1967;
        thread Sym_0 _S1969 = wf_1;
        Sym_0 _S1970 = sym_add_0(&_S1968, &_S1969);
        peak_contact_0 = _S1967;
        base_7 = _S1960;
        peak_3 = _S1970;
    }
    else
    {
        peak_contact_0 = _S1929;
        base_7 = _S1952;
        peak_3 = _S1953;
    }
    thread Sym_0 _S1971 = wf_1;
    float _S1972 = sym_norm2_0(&_S1971);
    thread Sym_0 _S1973 = peak_contact_0;
    float _S1974 = sym_norm2_0(&_S1973);
    uint cause_1;
    if(_S1972 >= _S1974)
    {
        cause_1 = 4U;
    }
    else
    {
        cause_1 = 1U;
    }
    float _S1975 = dt_2 - tau_5;
    float _S1976 = (float4(*(kernelContext_240->crush_rw_0+k_75)) ).x;
    thread Sym_0 _S1977 = base_7;
    thread Sym_0 _S1978 = peak_3;
    float4 _S1979 = crush_two_0(&_S1977, _S1975, &_S1978, tau_5, k_75, _S1976, kernelContext_240);
    crush_record_0(k_75, _S1979, cause_1, kernelContext_240);
    return;
}

Sym_0 sym_rotated_0(const Quat_0 thread* q_36, float3 d_34, float3 o_13)
{
    float _S1980 = o_13.x;
    float _S1981 = o_13.y;
    float _S1982 = o_13.z;
    matrix<float,int(3),int(3)>  s_40 = matrix<float,int(3),int(3)> (d_34.x, _S1980, _S1981, _S1980, d_34.y, _S1982, _S1981, _S1982, d_34.z);
    float3 _S1983 = rotate_0(q_36, float3(1.0f, 0.0f, 0.0f));
    float3 _S1984 = rotate_0(q_36, float3(0.0f, 1.0f, 0.0f));
    float3 _S1985 = rotate_0(q_36, float3(0.0f, 0.0f, 1.0f));
    matrix<float,int(3),int(3)>  r_38 = matrix<float,int(3),int(3)> (_S1983.x, _S1984.x, _S1985.x, _S1983.y, _S1984.y, _S1985.y, _S1983.z, _S1984.z, _S1985.z);
    matrix<float,int(3),int(3)>  w_13 = (((transpose(r_38)) * ((((s_40) * (r_38))))));
    thread Sym_0 out_s_0;
    (&out_s_0)->d_32 = float3(w_13[int(0)][int(0)], w_13[int(1)][int(1)], w_13[int(2)][int(2)]);
    (&out_s_0)->o_12 = float3(w_13[int(0)][int(1)], w_13[int(0)][int(2)], w_13[int(1)][int(2)]);
    return out_s_0;
}

[[kernel]] void fr_crush_loads(uint3 id_84 [[thread_position_in_grid]], FractureParams_0 constant* params_91 [[buffer(0)]], atomic<uint> device* atom_91 [[buffer(5)]], uint device* work_91 [[buffer(4)]], uint device* sort_91 [[buffer(11)]], packed_float4 device* loads_91 [[buffer(12)]], packed_float4 device* frames_91 [[buffer(6)]], packed_float4 device* bodies_91 [[buffer(7)]], packed_float4 device* chunks_91 [[buffer(1)]], Record_natural_0 device* manifolds_91 [[buffer(10)]], packed_uint4 device* bonds_92 [[buffer(2)]], uint device* args_91 [[buffer(13)]], uint device* info_91 [[buffer(15)]], ScanParams_0 constant* scan_91 [[buffer(14)]], packed_float4 device* parts_91 [[buffer(3)]], packed_float4 device* colliders_91 [[buffer(8)]], packed_uint4 device* collider_info_91 [[buffer(9)]], packed_float4 device* view_chunks_91 [[buffer(17)]], ViewParams_0 constant* view_91 [[buffer(16)]], packed_float4 device* objects_91 [[buffer(18)]], uint device* shot_bodies_91 [[buffer(20)]], float device* lines_91 [[buffer(19)]], packed_float4 device* geometry_91 [[buffer(21)]], packed_float4 device* shots_91 [[buffer(22)]], packed_float4 device* lp_91 [[buffer(24)]], packed_float4 device* ext_94 [[buffer(23)]], packed_float4 device* engine_contacts_91 [[buffer(25)]], CrushParams_0 constant* crush_91 [[buffer(28)]], packed_float4 device* crush_rw_91 [[buffer(27)]], packed_float4 device* crush_tab_91 [[buffer(26)]], packed_float4 device* sw_91 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_241;
    (&kernelContext_241)->params_0 = params_91;
    (&kernelContext_241)->atom_0 = atom_91;
    (&kernelContext_241)->work_0 = work_91;
    (&kernelContext_241)->sort_0 = sort_91;
    (&kernelContext_241)->loads_0 = loads_91;
    (&kernelContext_241)->frames_0 = frames_91;
    (&kernelContext_241)->bodies_0 = bodies_91;
    (&kernelContext_241)->chunks_0 = chunks_91;
    (&kernelContext_241)->manifolds_0 = manifolds_91;
    (&kernelContext_241)->bonds_0 = bonds_92;
    (&kernelContext_241)->args_0 = args_91;
    (&kernelContext_241)->info_0 = info_91;
    (&kernelContext_241)->scan_0 = scan_91;
    (&kernelContext_241)->parts_0 = parts_91;
    (&kernelContext_241)->colliders_0 = colliders_91;
    (&kernelContext_241)->collider_info_0 = collider_info_91;
    (&kernelContext_241)->view_chunks_0 = view_chunks_91;
    (&kernelContext_241)->view_0 = view_91;
    (&kernelContext_241)->objects_0 = objects_91;
    (&kernelContext_241)->shot_bodies_0 = shot_bodies_91;
    (&kernelContext_241)->lines_0 = lines_91;
    (&kernelContext_241)->geometry_0 = geometry_91;
    (&kernelContext_241)->shots_0 = shots_91;
    (&kernelContext_241)->lp_0 = lp_91;
    (&kernelContext_241)->ext_0 = ext_94;
    (&kernelContext_241)->engine_contacts_0 = engine_contacts_91;
    (&kernelContext_241)->crush_0 = crush_91;
    (&kernelContext_241)->crush_rw_0 = crush_rw_91;
    (&kernelContext_241)->crush_tab_0 = crush_tab_91;
    (&kernelContext_241)->sw_0 = sw_91;
    threadgroup array<uint, int(1024)> g_scan_91;
    (&kernelContext_241)->g_scan_0 = &g_scan_91;
    threadgroup array<float, int(64)> g_il_best_91;
    (&kernelContext_241)->g_il_best_0 = &g_il_best_91;
    threadgroup array<float, int(256)> g_gi_x_91;
    (&kernelContext_241)->g_gi_x_0 = &g_gi_x_91;
    threadgroup array<float, int(256)> g_gi_m_91;
    (&kernelContext_241)->g_gi_m_0 = &g_gi_m_91;
    threadgroup array<uint, int(1280)> g_gi_lo_91;
    (&kernelContext_241)->g_gi_lo_0 = &g_gi_lo_91;
    threadgroup array<uint, int(1280)> g_gi_hi_91;
    (&kernelContext_241)->g_gi_hi_0 = &g_gi_hi_91;
    uint k_76 = id_84.x;
    bool _S1986;
    if(k_76 >= (params_91->chunk_count_0))
    {
        _S1986 = true;
    }
    else
    {
        _S1986 = ((&kernelContext_241)->crush_0->enabled_0) == 0U;
    }
    if(_S1986)
    {
        _S1986 = true;
    }
    else
    {
        bool _S1987 = crushable_0(k_76, &kernelContext_241);
        _S1986 = !_S1987;
    }
    if(_S1986)
    {
        _S1986 = true;
    }
    else
    {
        uint _S1988 = crush_flags_0(k_76, &kernelContext_241);
        _S1986 = (_S1988 & 1U) != 0U;
    }
    if(_S1986)
    {
        return;
    }
    if(((&kernelContext_241)->crush_0->flow_0) != 0U)
    {
        crush_loads_flow_0(k_76, &kernelContext_241);
        return;
    }
    uint count_6 = (&kernelContext_241)->sort_0[params_91->chunk_count_0 + 1U + k_76];
    uint _S1989 = frame_parity_0(&kernelContext_241);
    uint _S1990 = w_pulses_0(&kernelContext_241);
    uint _S1991 = 4U * k_76;
    uint _S1992 = _S1990 + _S1991 + 2U * _S1989;
    uint off_2 = *((&kernelContext_241)->work_0+_S1992);
    uint carried_1 = *((&kernelContext_241)->work_0+(_S1992 + 1U));
    if(count_6 == 0U)
    {
        _S1986 = carried_1 == 0U;
    }
    else
    {
        _S1986 = false;
    }
    if(_S1986)
    {
        _S1986 = ((&kernelContext_241)->crush_0->bond_virial_0) == 0U;
    }
    else
    {
        _S1986 = false;
    }
    if(_S1986)
    {
        return;
    }
    uint _S1993 = body_of_0(k_76, &kernelContext_241);
    uint b_59 = 7U * _S1993;
    thread Quat_0 q_37;
    thread float3 origin_12;
    structure_pose_0(_S1993, b_59, &q_37, &origin_12, &kernelContext_241);
    float4 _S1994 = float4(*((&kernelContext_241)->chunks_0+_S1991)) ;
    float4 _S1995 = float4(*((&kernelContext_241)->chunks_0+(_S1991 + 3U))) ;
    float3 _S1996 = _S1994.xyz;
    thread Quat_0 _S1997 = q_37;
    float3 _S1998 = rotate_0(&_S1997, _S1996);
    float3 centre_4 = origin_12 + _S1998;
    float inv_mass_10 = (float4(*((&kernelContext_241)->bodies_0+b_59)) ).w;
    float _S1999;
    if(inv_mass_10 > 0.0f)
    {
        _S1999 = 1.0f / inv_mass_10;
    }
    else
    {
        _S1999 = float_bits_0(2139095040U);
    }
    float dt_3 = (&kernelContext_241)->params_0->dt_0;
    Sym_0 _S2000 = sym_zero_0();
    thread Sym_0 wa_1 = _S2000;
    float3 _S2001 = float3(0.0f) ;
    thread float3 fa_1 = _S2001;
    float4 _S2002 = float4(0.0f) ;
    thread float4 sa_1 = _S2002;
    thread Sym_0 wb_1 = _S2000;
    thread float3 fb_2 = _S2001;
    thread float4 sb_4 = _S2002;
    uint _S2003 = (&kernelContext_241)->sort_0[k_76];
    float tau_7 = 0.0f;
    uint i_31 = 0U;
    for(;;)
    {
        if(i_31 < count_6)
        {
        }
        else
        {
            break;
        }
        Record_natural_0 r_39 = (&kernelContext_241)->manifolds_0[_S2003 + i_31];
        float4 _S2004 = float4(r_39.impulse_0) ;
        float3 _S2005 = _S2004.xyz;
        float j_21 = length(_S2005);
        if(j_21 == 0.0f)
        {
            i_31 = i_31 + 1U;
            continue;
        }
        float4 _S2006 = float4(r_39.other_0) ;
        float m_other_3 = _S2006.x;
        float m_9;
        if(isinf(_S1999))
        {
            if(isinf(m_other_3))
            {
                m_9 = _S1994.w;
            }
            else
            {
                m_9 = m_other_3;
            }
        }
        else
        {
            if(isinf(m_other_3))
            {
                m_9 = _S1999;
            }
            else
            {
                m_9 = _S1999 * m_other_3 / (_S1999 + m_other_3);
            }
        }
        float _S2007 = _S2004.w;
        float _S2008 = min(j_21, 2.0f * m_9 * max(_S2007 - (&kernelContext_241)->params_0->band_0, 0.0f));
        float3 rr_1 = (float4(r_39.point_0) ).xyz - centre_4;
        float3 dir_2 = _S2005 / float3(j_21) ;
        if(_S2008 < j_21)
        {
            add_load_0(&wa_1, &fa_1, &sa_1, rr_1, dir_2 * float3(((j_21 - _S2008) / dt_3)) );
        }
        float tau_8;
        if(_S2008 > 0.0f)
        {
            float _S2009 = _S1995.y;
            float duration_3 = hertz_duration_0(m_9, min(_S2006.z, _S1995.z), 1.0f / ((1.0f - _S2009 * _S2009) / _S1995.x + 1.0f / _S2006.y), _S2007);
            add_load_0(&wb_1, &fb_2, &sb_4, rr_1, dir_2 * float3((3.14159274101257324f * _S2008 / (2.0f * duration_3))) );
            tau_8 = max(tau_7, min(duration_3, dt_3));
        }
        else
        {
            tau_8 = tau_7;
        }
        tau_7 = tau_8;
        i_31 = i_31 + 1U;
    }
    uint _S2010 = l_pool_0(_S1989, &kernelContext_241);
    uint _S2011 = _S2010 + 3U * off_2;
    uint p_27 = 0U;
    for(;;)
    {
        if(p_27 < carried_1)
        {
        }
        else
        {
            break;
        }
        uint _S2012 = _S2011 + 3U * p_27;
        float4 _S2013 = float4(*((&kernelContext_241)->loads_0+_S2012)) ;
        float4 _S2014 = float4(*((&kernelContext_241)->loads_0+(_S2012 + 1U))) ;
        float4 _S2015 = float4(*((&kernelContext_241)->loads_0+(_S2012 + 2U))) ;
        float mean_3 = pulse_mean_0(_S2013.x, _S2013.y, _S2013.z, _S2013.w, _S2014.w, dt_3);
        if(mean_3 != 0.0f)
        {
            add_load_0(&wa_1, &fa_1, &sa_1, _S2014.xyz - centre_4, _S2015.xyz * float3(mean_3) );
        }
        p_27 = p_27 + 1U;
    }
    if(((&kernelContext_241)->crush_0->bond_virial_0) != 0U)
    {
        uint _S2016 = 2U * k_76;
        float3 _S2017 = (float4(*((&kernelContext_241)->crush_rw_0+((&kernelContext_241)->crush_0->r_virial_0 + _S2016))) ).xyz;
        float3 _S2018 = (float4(*((&kernelContext_241)->crush_rw_0+((&kernelContext_241)->crush_0->r_virial_0 + _S2016 + 1U))) ).xyz;
        thread Quat_0 _S2019 = q_37;
        Sym_0 _S2020 = sym_rotated_0(&_S2019, _S2017, _S2018);
        thread Sym_0 _S2021 = wa_1;
        thread Sym_0 _S2022 = _S2020;
        Sym_0 _S2023 = sym_add_0(&_S2021, &_S2022);
        thread Sym_0 _S2024 = wa_1;
        thread Sym_0 _S2025 = wb_1;
        Sym_0 _S2026 = sym_add_0(&_S2024, &_S2025);
        thread Sym_0 _S2027 = _S2026;
        thread Sym_0 _S2028 = _S2020;
        Sym_0 _S2029 = sym_add_0(&_S2027, &_S2028);
        float _S2030 = dt_3 - tau_7;
        float _S2031 = (float4(*((&kernelContext_241)->crush_rw_0+k_76)) ).x;
        thread Sym_0 _S2032 = _S2023;
        thread Sym_0 _S2033 = _S2029;
        float4 _S2034 = crush_two_0(&_S2032, _S2030, &_S2033, tau_7, k_76, _S2031, &kernelContext_241);
        crush_record_0(k_76, _S2034, 1U, &kernelContext_241);
        return;
    }
    if(!((sa_1.w) > 0.0f))
    {
        _S1986 = !((sb_4.w) > 0.0f);
    }
    else
    {
        _S1986 = false;
    }
    if(_S1986)
    {
        return;
    }
    thread Quat_0 _S2035 = q_37;
    float4 _S2036 = bond_centroid_0(k_76, &_S2035, origin_12, centre_4, &kernelContext_241);
    thread Sym_0 _S2037 = wa_1;
    Sym_0 _S2038 = balanced_0(&_S2037, fa_1, sa_1, _S2036);
    thread Sym_0 _S2039 = wa_1;
    thread Sym_0 _S2040 = wb_1;
    Sym_0 _S2041 = sym_add_0(&_S2039, &_S2040);
    float3 _S2042 = fa_1 + fb_2;
    float4 _S2043 = sa_1 + sb_4;
    thread Sym_0 _S2044 = _S2041;
    Sym_0 _S2045 = balanced_0(&_S2044, _S2042, _S2043, _S2036);
    float _S2046 = dt_3 - tau_7;
    float _S2047 = (float4(*((&kernelContext_241)->crush_rw_0+k_76)) ).x;
    thread Sym_0 _S2048 = _S2038;
    thread Sym_0 _S2049 = _S2045;
    float4 _S2050 = crush_two_0(&_S2048, _S2046, &_S2049, tau_7, k_76, _S2047, &kernelContext_241);
    crush_record_0(k_76, _S2050, 1U, &kernelContext_241);
    return;
}

uint a_cover_0(KernelContext_0 thread* kernelContext_242)
{
    uint _S2051 = a_moved_0(kernelContext_242);
    return _S2051 + 2U * kernelContext_242->params_0->ev_moved_cap_0 + kernelContext_242->params_0->chunk_count_0;
}

[[kernel]] void fr_strike_patch(uint3 id_85 [[thread_position_in_grid]], FractureParams_0 constant* params_92 [[buffer(0)]], atomic<uint> device* atom_92 [[buffer(5)]], uint device* work_92 [[buffer(4)]], uint device* sort_92 [[buffer(11)]], packed_float4 device* loads_92 [[buffer(12)]], packed_float4 device* frames_92 [[buffer(6)]], packed_float4 device* bodies_92 [[buffer(7)]], packed_float4 device* chunks_92 [[buffer(1)]], Record_natural_0 device* manifolds_92 [[buffer(10)]], packed_uint4 device* bonds_93 [[buffer(2)]], uint device* args_92 [[buffer(13)]], uint device* info_92 [[buffer(15)]], ScanParams_0 constant* scan_92 [[buffer(14)]], packed_float4 device* parts_92 [[buffer(3)]], packed_float4 device* colliders_92 [[buffer(8)]], packed_uint4 device* collider_info_92 [[buffer(9)]], packed_float4 device* view_chunks_92 [[buffer(17)]], ViewParams_0 constant* view_92 [[buffer(16)]], packed_float4 device* objects_92 [[buffer(18)]], uint device* shot_bodies_92 [[buffer(20)]], float device* lines_92 [[buffer(19)]], packed_float4 device* geometry_92 [[buffer(21)]], packed_float4 device* shots_92 [[buffer(22)]], packed_float4 device* lp_92 [[buffer(24)]], packed_float4 device* ext_95 [[buffer(23)]], packed_float4 device* engine_contacts_92 [[buffer(25)]], CrushParams_0 constant* crush_92 [[buffer(28)]], packed_float4 device* crush_rw_92 [[buffer(27)]], packed_float4 device* crush_tab_92 [[buffer(26)]], packed_float4 device* sw_92 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_243;
    (&kernelContext_243)->params_0 = params_92;
    (&kernelContext_243)->atom_0 = atom_92;
    (&kernelContext_243)->work_0 = work_92;
    (&kernelContext_243)->sort_0 = sort_92;
    (&kernelContext_243)->loads_0 = loads_92;
    (&kernelContext_243)->frames_0 = frames_92;
    (&kernelContext_243)->bodies_0 = bodies_92;
    (&kernelContext_243)->chunks_0 = chunks_92;
    (&kernelContext_243)->manifolds_0 = manifolds_92;
    (&kernelContext_243)->bonds_0 = bonds_93;
    (&kernelContext_243)->args_0 = args_92;
    (&kernelContext_243)->info_0 = info_92;
    (&kernelContext_243)->scan_0 = scan_92;
    (&kernelContext_243)->parts_0 = parts_92;
    (&kernelContext_243)->colliders_0 = colliders_92;
    (&kernelContext_243)->collider_info_0 = collider_info_92;
    (&kernelContext_243)->view_chunks_0 = view_chunks_92;
    (&kernelContext_243)->view_0 = view_92;
    (&kernelContext_243)->objects_0 = objects_92;
    (&kernelContext_243)->shot_bodies_0 = shot_bodies_92;
    (&kernelContext_243)->lines_0 = lines_92;
    (&kernelContext_243)->geometry_0 = geometry_92;
    (&kernelContext_243)->shots_0 = shots_92;
    (&kernelContext_243)->lp_0 = lp_92;
    (&kernelContext_243)->ext_0 = ext_95;
    (&kernelContext_243)->engine_contacts_0 = engine_contacts_92;
    (&kernelContext_243)->crush_0 = crush_92;
    (&kernelContext_243)->crush_rw_0 = crush_rw_92;
    (&kernelContext_243)->crush_tab_0 = crush_tab_92;
    (&kernelContext_243)->sw_0 = sw_92;
    threadgroup array<uint, int(1024)> g_scan_92;
    (&kernelContext_243)->g_scan_0 = &g_scan_92;
    threadgroup array<float, int(64)> g_il_best_92;
    (&kernelContext_243)->g_il_best_0 = &g_il_best_92;
    threadgroup array<float, int(256)> g_gi_x_92;
    (&kernelContext_243)->g_gi_x_0 = &g_gi_x_92;
    threadgroup array<float, int(256)> g_gi_m_92;
    (&kernelContext_243)->g_gi_m_0 = &g_gi_m_92;
    threadgroup array<uint, int(1280)> g_gi_lo_92;
    (&kernelContext_243)->g_gi_lo_0 = &g_gi_lo_92;
    threadgroup array<uint, int(1280)> g_gi_hi_92;
    (&kernelContext_243)->g_gi_hi_0 = &g_gi_hi_92;
    uint b_60 = id_85.x;
    bool _S2052;
    if(b_60 >= (params_92->body_count_0))
    {
        _S2052 = true;
    }
    else
    {
        _S2052 = ((&kernelContext_243)->params_0->shot_count_0) == 0U;
    }
    if(_S2052)
    {
        _S2052 = true;
    }
    else
    {
        _S2052 = ((&kernelContext_243)->crush_0->enabled_0) == 0U;
    }
    if(_S2052)
    {
        return;
    }
    uint bill_0 = (&kernelContext_243)->crush_0->r_bill_0 + 4U * b_60;
    packed_float4 _S2053 = packed_float4(float4(0.0f) ) ;
    *((&kernelContext_243)->crush_rw_0+bill_0) = _S2053;
    uint _S2054 = bill_0 + 3U;
    *((&kernelContext_243)->crush_rw_0+_S2054) = _S2053;
    thread uint shot_11;
    bool _S2055 = struck_0(b_60, &shot_11, &kernelContext_243);
    if(!_S2055)
    {
        return;
    }
    uint _S2056 = a_strike_0(&kernelContext_243);
    uint _S2057 = _S2056 + 9U * b_60;
    uint k_77 = atomic_load_explicit((&kernelContext_243)->atom_0+(_S2057 + 8U), memory_order_relaxed);
    uint _S2058 = atomic_load_explicit((&kernelContext_243)->atom_0+(_S2057 + 6U), memory_order_relaxed);
    float t_in_10 = (as_type<float>((_S2058)));
    if(!(t_in_10 <= ((&kernelContext_243)->params_0->dt_0)))
    {
        _S2052 = true;
    }
    else
    {
        _S2052 = k_77 == 4294967295U;
    }
    if(_S2052)
    {
        return;
    }
    uint _S2059 = strike_at_0(b_60, &kernelContext_243);
    float4 _S2060 = float4(*((&kernelContext_243)->frames_0+_S2059)) ;
    float3 _S2061 = (float4(*((&kernelContext_243)->frames_0+(_S2059 + 1U))) ).xyz;
    float speed_15 = length(_S2061);
    float3 d_35 = _S2061 / float3(max(speed_15, 9.999999960041972e-13f)) ;
    float4 _S2062 = float4(*((&kernelContext_243)->shots_0+5U * shot_11)) ;
    float _S2063 = shot_lead_0(shot_11, d_35, &kernelContext_243);
    float _S2064 = max(_S2062.z, 0.00100000004749745f);
    float m_imp_1 = _S2062.w;
    float inv_mass_11 = (float4(*((&kernelContext_243)->bodies_0+7U * b_60)) ).w;
    bool _S2065 = inv_mass_11 == 0.0f;
    float m_body_2;
    if(_S2065)
    {
        m_body_2 = 0.0f;
    }
    else
    {
        m_body_2 = 1.0f / inv_mass_11;
    }
    float m_eff_9;
    if(_S2065)
    {
        m_eff_9 = m_imp_1;
    }
    else
    {
        m_eff_9 = m_imp_1 * m_body_2 / (m_imp_1 + m_body_2);
    }
    float modulus_2 = 1.0f / (1.0f / (float4(*((&kernelContext_243)->shots_0+(5U * shot_11 + 1U))) ).x + 1.0f / (float4(*((&kernelContext_243)->geometry_0+(3U * k_77 + 1U))) ).w);
    float _S2066 = max(speed_15, 0.00100000004749745f);
    float tau_9 = 2.86999988555908203f * pow(m_eff_9 * m_eff_9 / (_S2064 * modulus_2 * modulus_2 * _S2066), 0.20000000298023224f);
    float force_3 = m_eff_9 * speed_15 / tau_9;
    float3 contact_26 = _S2060.xyz + _S2061 * float3(t_in_10)  + d_35 * float3(_S2063) ;
    float delta_3 = pow(15.0f * m_eff_9 * _S2066 * _S2066 / (16.0f * modulus_2 * sqrt(_S2064)), 0.40000000596046448f);
    float a_h_0 = sqrt(_S2063 * delta_3);
    bool _S2067 = crushable_0(k_77, &kernelContext_243);
    float p_cap_0;
    if(_S2067)
    {
        p_cap_0 = (float4(*((&kernelContext_243)->crush_tab_0+2U * k_77)) ).x;
    }
    else
    {
        p_cap_0 = 0.0f;
    }
    float a_p_0;
    if(p_cap_0 > 0.0f)
    {
        a_p_0 = sqrt(force_3 / (3.14159274101257324f * p_cap_0));
    }
    else
    {
        a_p_0 = 0.0f;
    }
    float _S2068 = min(_S2063, max(a_h_0, a_p_0));
    float _S2069 = max(delta_3, _S2063 - sqrt(max(_S2063 * _S2063 - _S2068 * _S2068, 0.0f)));
    *((&kernelContext_243)->crush_rw_0+(bill_0 + 1U)) = packed_float4(float4(contact_26, _S2063)) ;
    *((&kernelContext_243)->crush_rw_0+(bill_0 + 2U)) = packed_float4(float4(d_35, _S2068)) ;
    *((&kernelContext_243)->crush_rw_0+_S2054) = packed_float4(float4(force_3, tau_9, _S2069, float(k_77 + 1U))) ;
    uint _S2070 = a_cover_0(&kernelContext_243);
    uint _S2071 = _S2070 + 128U * b_60;
    uint s_41 = 0U;
    for(;;)
    {
        if(s_41 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2072 = _S2071 + 2U * s_41;
        atomic_store_explicit((&kernelContext_243)->atom_0+_S2072, 4294967295U, memory_order_relaxed);
        atomic_store_explicit((&kernelContext_243)->atom_0+(_S2072 + 1U), 4294967295U, memory_order_relaxed);
        s_41 = s_41 + 1U;
    }
    return;
}

bool cover_patch_0(uint k_78, uint thread* b_61, float4 thread* p1_0, float4 thread* p2_2, KernelContext_0 thread* kernelContext_244)
{
    uint _S2073 = body_of_0(k_78, kernelContext_244);
    *b_61 = _S2073;
    float4 _S2074 = float4(0.0f) ;
    *p1_0 = _S2074;
    *p2_2 = _S2074;
    thread uint shot_12;
    bool _S2075 = struck_0(*b_61, &shot_12, kernelContext_244);
    bool _S2076;
    if(!_S2075)
    {
        _S2076 = true;
    }
    else
    {
        uint _S2077 = crush_flags_0(k_78, kernelContext_244);
        _S2076 = (_S2077 & 1U) != 0U;
    }
    if(_S2076)
    {
        return false;
    }
    uint bill_1 = kernelContext_244->crush_0->r_bill_0 + 4U * *b_61;
    if(((float4(*(kernelContext_244->crush_rw_0+(bill_1 + 3U))) ).w) == 0.0f)
    {
        return false;
    }
    *p1_0 = float4(*(kernelContext_244->crush_rw_0+(bill_1 + 1U))) ;
    *p2_2 = float4(*(kernelContext_244->crush_rw_0+(bill_1 + 2U))) ;
    return true;
}

float3 cover_offset_0(uint s_42, float3 d_36, float a_16, float thread* rho_0)
{
    uint ring_2 = s_42 / 8U;
    uint sector_0 = s_42 % 8U;
    *rho_0 = a_16 * sqrt((float(ring_2) + 0.5f) / 8.0f);
    float theta_1 = 6.28318548202514648f * (float(sector_0) + 0.5f * float(ring_2 & 1U)) / 8.0f;
    float3 e_13;
    if((abs(d_36.x)) < 0.57735002040863037f)
    {
        e_13 = float3(1.0f, 0.0f, 0.0f);
    }
    else
    {
        if((abs(d_36.y)) < 0.57735002040863037f)
        {
            e_13 = float3(0.0f, 1.0f, 0.0f);
        }
        else
        {
            e_13 = float3(0.0f, 0.0f, 1.0f);
        }
    }
    float3 u_17 = normalize(cross(d_36, e_13));
    return float3(*rho_0)  * (float3(cos(theta_1))  * u_17 + float3(sin(theta_1))  * cross(d_36, u_17));
}

float cover_depth_0(uint k_79, uint s_43, float3 contact_27, float3 d_37, float a_17, float radius_4, KernelContext_0 thread* kernelContext_245)
{
    thread float rho_1;
    float _S2078 = 2.0f * radius_4;
    float3 _S2079 = contact_27 + cover_offset_0(s_43, d_37, a_17, &rho_1) - d_37 * float3(_S2078) ;
    thread Quat_0 q_38;
    float3 _S2080 = chunk_box_world_0(k_79, &q_38, kernelContext_245);
    uint _S2081 = 3U * k_79;
    Quat_0 _S2082 = quat_of_0(float4(*(kernelContext_245->geometry_0+(_S2081 + 2U))) );
    thread Quat_0 _S2083 = q_38;
    thread Quat_0 _S2084 = _S2082;
    Quat_0 _S2085 = quat_mul_0(&_S2083, &_S2084);
    thread Quat_0 _S2086 = _S2085;
    Quat_0 _S2087 = normalized_0(&_S2086);
    float3 _S2088 = (float4(*(kernelContext_245->geometry_0+(_S2081 + 1U))) ).xyz;
    float t0_3 = -1.00000001504746622e+30f;
    float t1_4 = 1.00000001504746622e+30f;
    uint ax_3 = 0U;
    for(;;)
    {
        if(ax_3 < 3U)
        {
        }
        else
        {
            break;
        }
        thread float3 e_14 = float3(0.0f) ;
        e_14[ax_3] = 1.0f;
        thread Quat_0 _S2089 = _S2087;
        float3 _S2090 = rotate_0(&_S2089, e_14);
        float o_14 = dot(_S2079 - _S2080, _S2090);
        float dv_3 = dot(d_37, _S2090);
        if((abs(dv_3)) < 9.99999971718068537e-10f)
        {
            if((abs(o_14)) > (_S2088[ax_3]))
            {
                return 1.00000001504746622e+30f;
            }
            ax_3 = ax_3 + 1U;
            continue;
        }
        float ta_4 = (- _S2088[ax_3] - o_14) / dv_3;
        float tb_4 = (_S2088[ax_3] - o_14) / dv_3;
        float _S2091 = min(t1_4, max(ta_4, tb_4));
        t0_3 = max(t0_3, min(ta_4, tb_4));
        t1_4 = _S2091;
        ax_3 = ax_3 + 1U;
    }
    bool _S2092;
    if(!(t0_3 <= t1_4))
    {
        _S2092 = true;
    }
    else
    {
        _S2092 = t1_4 < 0.0f;
    }
    if(_S2092)
    {
        return 1.00000001504746622e+30f;
    }
    return t0_3 - _S2078;
}

[[kernel]] void fr_strike_cover(uint3 id_86 [[thread_position_in_grid]], FractureParams_0 constant* params_93 [[buffer(0)]], atomic<uint> device* atom_93 [[buffer(5)]], uint device* work_93 [[buffer(4)]], uint device* sort_93 [[buffer(11)]], packed_float4 device* loads_93 [[buffer(12)]], packed_float4 device* frames_93 [[buffer(6)]], packed_float4 device* bodies_93 [[buffer(7)]], packed_float4 device* chunks_93 [[buffer(1)]], Record_natural_0 device* manifolds_93 [[buffer(10)]], packed_uint4 device* bonds_94 [[buffer(2)]], uint device* args_93 [[buffer(13)]], uint device* info_93 [[buffer(15)]], ScanParams_0 constant* scan_93 [[buffer(14)]], packed_float4 device* parts_93 [[buffer(3)]], packed_float4 device* colliders_93 [[buffer(8)]], packed_uint4 device* collider_info_93 [[buffer(9)]], packed_float4 device* view_chunks_93 [[buffer(17)]], ViewParams_0 constant* view_93 [[buffer(16)]], packed_float4 device* objects_93 [[buffer(18)]], uint device* shot_bodies_93 [[buffer(20)]], float device* lines_93 [[buffer(19)]], packed_float4 device* geometry_93 [[buffer(21)]], packed_float4 device* shots_93 [[buffer(22)]], packed_float4 device* lp_93 [[buffer(24)]], packed_float4 device* ext_96 [[buffer(23)]], packed_float4 device* engine_contacts_93 [[buffer(25)]], CrushParams_0 constant* crush_93 [[buffer(28)]], packed_float4 device* crush_rw_93 [[buffer(27)]], packed_float4 device* crush_tab_93 [[buffer(26)]], packed_float4 device* sw_93 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_246;
    (&kernelContext_246)->params_0 = params_93;
    (&kernelContext_246)->atom_0 = atom_93;
    (&kernelContext_246)->work_0 = work_93;
    (&kernelContext_246)->sort_0 = sort_93;
    (&kernelContext_246)->loads_0 = loads_93;
    (&kernelContext_246)->frames_0 = frames_93;
    (&kernelContext_246)->bodies_0 = bodies_93;
    (&kernelContext_246)->chunks_0 = chunks_93;
    (&kernelContext_246)->manifolds_0 = manifolds_93;
    (&kernelContext_246)->bonds_0 = bonds_94;
    (&kernelContext_246)->args_0 = args_93;
    (&kernelContext_246)->info_0 = info_93;
    (&kernelContext_246)->scan_0 = scan_93;
    (&kernelContext_246)->parts_0 = parts_93;
    (&kernelContext_246)->colliders_0 = colliders_93;
    (&kernelContext_246)->collider_info_0 = collider_info_93;
    (&kernelContext_246)->view_chunks_0 = view_chunks_93;
    (&kernelContext_246)->view_0 = view_93;
    (&kernelContext_246)->objects_0 = objects_93;
    (&kernelContext_246)->shot_bodies_0 = shot_bodies_93;
    (&kernelContext_246)->lines_0 = lines_93;
    (&kernelContext_246)->geometry_0 = geometry_93;
    (&kernelContext_246)->shots_0 = shots_93;
    (&kernelContext_246)->lp_0 = lp_93;
    (&kernelContext_246)->ext_0 = ext_96;
    (&kernelContext_246)->engine_contacts_0 = engine_contacts_93;
    (&kernelContext_246)->crush_0 = crush_93;
    (&kernelContext_246)->crush_rw_0 = crush_rw_93;
    (&kernelContext_246)->crush_tab_0 = crush_tab_93;
    (&kernelContext_246)->sw_0 = sw_93;
    threadgroup array<uint, int(1024)> g_scan_93;
    (&kernelContext_246)->g_scan_0 = &g_scan_93;
    threadgroup array<float, int(64)> g_il_best_93;
    (&kernelContext_246)->g_il_best_0 = &g_il_best_93;
    threadgroup array<float, int(256)> g_gi_x_93;
    (&kernelContext_246)->g_gi_x_0 = &g_gi_x_93;
    threadgroup array<float, int(256)> g_gi_m_93;
    (&kernelContext_246)->g_gi_m_0 = &g_gi_m_93;
    threadgroup array<uint, int(1280)> g_gi_lo_93;
    (&kernelContext_246)->g_gi_lo_0 = &g_gi_lo_93;
    threadgroup array<uint, int(1280)> g_gi_hi_93;
    (&kernelContext_246)->g_gi_hi_0 = &g_gi_hi_93;
    uint k_80 = id_86.x;
    bool _S2093;
    if(k_80 >= (params_93->chunk_count_0))
    {
        _S2093 = true;
    }
    else
    {
        _S2093 = ((&kernelContext_246)->params_0->shot_count_0) == 0U;
    }
    if(_S2093)
    {
        _S2093 = true;
    }
    else
    {
        _S2093 = ((&kernelContext_246)->crush_0->enabled_0) == 0U;
    }
    if(_S2093)
    {
        return;
    }
    thread uint b_62;
    thread float4 p1_1;
    thread float4 p2_3;
    bool _S2094 = cover_patch_0(k_80, &b_62, &p1_1, &p2_3, &kernelContext_246);
    if(!_S2094)
    {
        return;
    }
    uint _S2095 = a_cover_0(&kernelContext_246);
    uint _S2096 = _S2095 + 128U * b_62;
    uint s_44 = 0U;
    for(;;)
    {
        if(s_44 < 64U)
        {
        }
        else
        {
            break;
        }
        float _S2097 = cover_depth_0(k_80, s_44, p1_1.xyz, p2_3.xyz, p2_3.w, p1_1.w, &kernelContext_246);
        if(_S2097 < 5.0000000752373311e+29f)
        {
            uint _S2098 = atomic_fetch_min_explicit((&kernelContext_246)->atom_0+(_S2096 + 2U * s_44), ordered_0(_S2097), memory_order_relaxed);
        }
        s_44 = s_44 + 1U;
    }
    return;
}

[[kernel]] void fr_strike_claim(uint3 id_87 [[thread_position_in_grid]], FractureParams_0 constant* params_94 [[buffer(0)]], atomic<uint> device* atom_94 [[buffer(5)]], uint device* work_94 [[buffer(4)]], uint device* sort_94 [[buffer(11)]], packed_float4 device* loads_94 [[buffer(12)]], packed_float4 device* frames_94 [[buffer(6)]], packed_float4 device* bodies_94 [[buffer(7)]], packed_float4 device* chunks_94 [[buffer(1)]], Record_natural_0 device* manifolds_94 [[buffer(10)]], packed_uint4 device* bonds_95 [[buffer(2)]], uint device* args_94 [[buffer(13)]], uint device* info_94 [[buffer(15)]], ScanParams_0 constant* scan_94 [[buffer(14)]], packed_float4 device* parts_94 [[buffer(3)]], packed_float4 device* colliders_94 [[buffer(8)]], packed_uint4 device* collider_info_94 [[buffer(9)]], packed_float4 device* view_chunks_94 [[buffer(17)]], ViewParams_0 constant* view_94 [[buffer(16)]], packed_float4 device* objects_94 [[buffer(18)]], uint device* shot_bodies_94 [[buffer(20)]], float device* lines_94 [[buffer(19)]], packed_float4 device* geometry_94 [[buffer(21)]], packed_float4 device* shots_94 [[buffer(22)]], packed_float4 device* lp_94 [[buffer(24)]], packed_float4 device* ext_97 [[buffer(23)]], packed_float4 device* engine_contacts_94 [[buffer(25)]], CrushParams_0 constant* crush_94 [[buffer(28)]], packed_float4 device* crush_rw_94 [[buffer(27)]], packed_float4 device* crush_tab_94 [[buffer(26)]], packed_float4 device* sw_94 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_247;
    (&kernelContext_247)->params_0 = params_94;
    (&kernelContext_247)->atom_0 = atom_94;
    (&kernelContext_247)->work_0 = work_94;
    (&kernelContext_247)->sort_0 = sort_94;
    (&kernelContext_247)->loads_0 = loads_94;
    (&kernelContext_247)->frames_0 = frames_94;
    (&kernelContext_247)->bodies_0 = bodies_94;
    (&kernelContext_247)->chunks_0 = chunks_94;
    (&kernelContext_247)->manifolds_0 = manifolds_94;
    (&kernelContext_247)->bonds_0 = bonds_95;
    (&kernelContext_247)->args_0 = args_94;
    (&kernelContext_247)->info_0 = info_94;
    (&kernelContext_247)->scan_0 = scan_94;
    (&kernelContext_247)->parts_0 = parts_94;
    (&kernelContext_247)->colliders_0 = colliders_94;
    (&kernelContext_247)->collider_info_0 = collider_info_94;
    (&kernelContext_247)->view_chunks_0 = view_chunks_94;
    (&kernelContext_247)->view_0 = view_94;
    (&kernelContext_247)->objects_0 = objects_94;
    (&kernelContext_247)->shot_bodies_0 = shot_bodies_94;
    (&kernelContext_247)->lines_0 = lines_94;
    (&kernelContext_247)->geometry_0 = geometry_94;
    (&kernelContext_247)->shots_0 = shots_94;
    (&kernelContext_247)->lp_0 = lp_94;
    (&kernelContext_247)->ext_0 = ext_97;
    (&kernelContext_247)->engine_contacts_0 = engine_contacts_94;
    (&kernelContext_247)->crush_0 = crush_94;
    (&kernelContext_247)->crush_rw_0 = crush_rw_94;
    (&kernelContext_247)->crush_tab_0 = crush_tab_94;
    (&kernelContext_247)->sw_0 = sw_94;
    threadgroup array<uint, int(1024)> g_scan_94;
    (&kernelContext_247)->g_scan_0 = &g_scan_94;
    threadgroup array<float, int(64)> g_il_best_94;
    (&kernelContext_247)->g_il_best_0 = &g_il_best_94;
    threadgroup array<float, int(256)> g_gi_x_94;
    (&kernelContext_247)->g_gi_x_0 = &g_gi_x_94;
    threadgroup array<float, int(256)> g_gi_m_94;
    (&kernelContext_247)->g_gi_m_0 = &g_gi_m_94;
    threadgroup array<uint, int(1280)> g_gi_lo_94;
    (&kernelContext_247)->g_gi_lo_0 = &g_gi_lo_94;
    threadgroup array<uint, int(1280)> g_gi_hi_94;
    (&kernelContext_247)->g_gi_hi_0 = &g_gi_hi_94;
    uint k_81 = id_87.x;
    bool _S2099;
    if(k_81 >= (params_94->chunk_count_0))
    {
        _S2099 = true;
    }
    else
    {
        _S2099 = ((&kernelContext_247)->params_0->shot_count_0) == 0U;
    }
    if(_S2099)
    {
        _S2099 = true;
    }
    else
    {
        _S2099 = ((&kernelContext_247)->crush_0->enabled_0) == 0U;
    }
    if(_S2099)
    {
        return;
    }
    thread uint b_63;
    thread float4 p1_2;
    thread float4 p2_4;
    bool _S2100 = cover_patch_0(k_81, &b_63, &p1_2, &p2_4, &kernelContext_247);
    if(!_S2100)
    {
        return;
    }
    uint _S2101 = a_cover_0(&kernelContext_247);
    uint _S2102 = _S2101 + 128U * b_63;
    uint s_45 = 0U;
    for(;;)
    {
        if(s_45 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2103 = _S2102 + 2U * s_45;
        uint first_4 = atomic_load_explicit((&kernelContext_247)->atom_0+_S2103, memory_order_relaxed);
        if(first_4 == 4294967295U)
        {
            s_45 = s_45 + 1U;
            continue;
        }
        float _S2104 = cover_depth_0(k_81, s_45, p1_2.xyz, p2_4.xyz, p2_4.w, p1_2.w, &kernelContext_247);
        if(_S2104 < 5.0000000752373311e+29f)
        {
            _S2099 = _S2104 <= (unordered_0(first_4) + 0.00009999999747379f);
        }
        else
        {
            _S2099 = false;
        }
        if(_S2099)
        {
            uint _S2105 = atomic_fetch_min_explicit((&kernelContext_247)->atom_0+(_S2103 + 1U), k_81, memory_order_relaxed);
        }
        s_45 = s_45 + 1U;
    }
    return;
}

bool same_body_0(uint j_22, uint k_82, KernelContext_0 thread* kernelContext_248)
{
    return (as_type<uint>(((float4(*(kernelContext_248->shots_0+5U * j_22)) ).x))) == (as_type<uint>(((float4(*(kernelContext_248->shots_0+5U * k_82)) ).x)));
}

bool same_body_1(uint j_23, uint k_83, KernelContext_0 thread* kernelContext_249)
{
    return (as_type<uint>(((float4(*(kernelContext_249->shots_0+5U * j_23)) ).x))) == (as_type<uint>(((float4(*(kernelContext_249->shots_0+5U * k_83)) ).x)));
}

uint lead_of_0(uint k_84, KernelContext_0 thread* kernelContext_250)
{
    uint j_24 = 0U;
    for(;;)
    {
        if(j_24 < k_84)
        {
        }
        else
        {
            break;
        }
        bool _S2106 = same_body_1(j_24, k_84, kernelContext_250);
        if(_S2106)
        {
            return j_24;
        }
        j_24 = j_24 + 1U;
    }
    return k_84;
}

uint lead_of_1(uint k_85, KernelContext_0 thread* kernelContext_251)
{
    uint j_25 = 0U;
    for(;;)
    {
        if(j_25 < k_85)
        {
        }
        else
        {
            break;
        }
        bool _S2107 = same_body_1(j_25, k_85, kernelContext_251);
        if(_S2107)
        {
            return j_25;
        }
        j_25 = j_25 + 1U;
    }
    return k_85;
}

bool lead_shot_0(uint k_86, KernelContext_0 thread* kernelContext_252)
{
    uint _S2108 = lead_of_1(k_86, kernelContext_252);
    return _S2108 == k_86;
}

float strike_load_0(uint k_87, uint slot_8, float3 f_19, float3 at_27, float tau_10, float budget_0, KernelContext_0 thread* kernelContext_253)
{
    bool _S2109 = crushable_0(k_87, kernelContext_253);
    bool _S2110;
    if(!_S2109)
    {
        _S2110 = true;
    }
    else
    {
        uint _S2111 = crush_flags_0(k_87, kernelContext_253);
        _S2110 = (_S2111 & 1U) != 0U;
    }
    if(_S2110)
    {
        _S2110 = true;
    }
    else
    {
        _S2110 = !(budget_0 > 0.0f);
    }
    if(_S2110)
    {
        return 0.0f;
    }
    thread Quat_0 q_39;
    thread float3 origin_13;
    structure_pose_0(slot_8, 7U * slot_8, &q_39, &origin_13, kernelContext_253);
    float3 _S2112 = (float4(*(kernelContext_253->chunks_0+4U * k_87)) ).xyz;
    thread Quat_0 _S2113 = q_39;
    float3 _S2114 = rotate_0(&_S2113, _S2112);
    float3 centre_5 = origin_13 + _S2114;
    thread Quat_0 _S2115 = q_39;
    float4 _S2116 = bond_centroid_0(k_87, &_S2115, origin_13, centre_5, kernelContext_253);
    if(!((_S2116.w) > 0.0f))
    {
        return 0.0f;
    }
    Sym_0 _S2117 = sym_outer_0(_S2116.xyz, - f_19);
    thread Sym_0 _S2118 = sym_outer_0(at_27 - centre_5, f_19);
    thread Sym_0 _S2119 = _S2117;
    Sym_0 _S2120 = sym_add_0(&_S2118, &_S2119);
    float before_0 = (float4(*(kernelContext_253->crush_rw_0+k_87)) ).x;
    float _S2121 = min(tau_10, kernelContext_253->params_0->dt_0);
    thread Sym_0 _S2122 = _S2120;
    thread Sym_0 _S2123 = _S2120;
    float4 _S2124 = crush_two_0(&_S2122, _S2121, &_S2123, 0.0f, k_87, before_0, kernelContext_253);
    uint _S2125 = 2U * k_87;
    float per_0 = (float4(*(kernelContext_253->crush_tab_0+_S2125)) ).w * (float4(*(kernelContext_253->crush_tab_0+(_S2125 + 1U))) ).y;
    float energy_2 = (_S2124.x - before_0) * per_0;
    float energy_3;
    float4 step_9;
    if(energy_2 > budget_0)
    {
        float d_38 = before_0 + budget_0 / per_0;
        float _S2126 = min(d_38, 1.0f);
        float _S2127 = _S2124.y;
        float _S2128 = _S2124.z;
        if(d_38 >= 1.0f)
        {
            energy_3 = 1.0f;
        }
        else
        {
            energy_3 = 0.0f;
        }
        step_9 = float4(_S2126, _S2127, _S2128, energy_3);
        energy_3 = budget_0;
    }
    else
    {
        step_9 = _S2124;
        energy_3 = energy_2;
    }
    crush_record_0(k_87, step_9, 2U, kernelContext_253);
    return energy_3;
}

bool cell_in_0(uint2 mask_0, uint c_28)
{
    return (((mask_0[c_28 / 32U]) >> (c_28 % 32U)) & 1U) != 0U;
}

float strike_crush_body_0(uint b_64, uint s_46, float budget_1, KernelContext_0 thread* kernelContext_254)
{
    uint total_1;
    bool _S2129;
    uint bill_2 = kernelContext_254->crush_0->r_bill_0 + 4U * b_64;
    uint _S2130 = bill_2 + 1U;
    float4 _S2131 = float4(*(kernelContext_254->crush_rw_0+_S2130)) ;
    float4 _S2132 = float4(*(kernelContext_254->crush_rw_0+(bill_2 + 2U))) ;
    float4 _S2133 = float4(*(kernelContext_254->crush_rw_0+(bill_2 + 3U))) ;
    float3 contact_28 = _S2131.xyz;
    float3 d_39 = _S2132.xyz;
    float _S2134 = _S2132.w;
    float _S2135 = _S2131.w;
    uint _S2136 = a_cover_0(kernelContext_254);
    uint _S2137 = _S2136 + 128U * b_64;
    float first_5 = 1.00000001504746622e+30f;
    uint c_29 = 0U;
    for(;;)
    {
        if(c_29 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2138 = _S2137 + 2U * c_29;
        uint _S2139 = atomic_load_explicit(kernelContext_254->atom_0+(_S2138 + 1U), memory_order_relaxed);
        if(_S2139 == 4294967295U)
        {
            c_29 = c_29 + 1U;
            continue;
        }
        thread float rho_2;
        float3 _S2140 = cover_offset_0(c_29, d_39, _S2134, &rho_2);
        uint _S2141 = atomic_load_explicit(kernelContext_254->atom_0+_S2138, memory_order_relaxed);
        first_5 = min(first_5, unordered_0(_S2141) + _S2135 - sqrt(max(_S2135 * _S2135 - rho_2 * rho_2, 0.0f)));
        c_29 = c_29 + 1U;
    }
    thread uint2 counted_0 = uint2(0U) ;
    c_29 = 0U;
    uint total_2 = 0U;
    for(;;)
    {
        if(c_29 < 64U)
        {
        }
        else
        {
            break;
        }
        uint _S2142 = _S2137 + 2U * c_29;
        uint _S2143 = atomic_load_explicit(kernelContext_254->atom_0+(_S2142 + 1U), memory_order_relaxed);
        if(_S2143 == 4294967295U)
        {
            c_29 = c_29 + 1U;
            continue;
        }
        thread float rho_3;
        float3 _S2144 = cover_offset_0(c_29, d_39, _S2134, &rho_3);
        uint _S2145 = atomic_load_explicit(kernelContext_254->atom_0+_S2142, memory_order_relaxed);
        if((unordered_0(_S2145) + _S2135 - sqrt(max(_S2135 * _S2135 - rho_3 * rho_3, 0.0f)) - first_5) <= (_S2133.z))
        {
            counted_0[c_29 / 32U] = (counted_0[c_29 / 32U]) | (1U << (c_29 % 32U));
            total_1 = total_2 + 1U;
        }
        else
        {
            total_1 = total_2;
        }
        total_2 = total_1;
        c_29 = c_29 + 1U;
    }
    float3 _S2146 = float3(0.0f) ;
    float energy_4;
    float3 point_1;
    if(total_2 == 0U)
    {
        float _S2147 = strike_load_0(uint(_S2133.w) - 1U, b_64, d_39 * float3(_S2133.x) , contact_28, _S2133.y, budget_1, kernelContext_254);
        float3 _S2148 = float3(_S2147)  * contact_28;
        energy_4 = _S2147;
        point_1 = _S2148;
    }
    else
    {
        energy_4 = 0.0f;
        point_1 = _S2146;
    }
    c_29 = 0U;
    for(;;)
    {
        if(c_29 < 64U)
        {
        }
        else
        {
            break;
        }
        if(!cell_in_0(counted_0, c_29))
        {
            c_29 = c_29 + 1U;
            continue;
        }
        uint k_88 = atomic_load_explicit(kernelContext_254->atom_0+(_S2137 + 2U * c_29 + 1U), memory_order_relaxed);
        bool seen_0 = false;
        total_1 = 0U;
        for(;;)
        {
            if(total_1 < c_29)
            {
            }
            else
            {
                break;
            }
            if(seen_0)
            {
                seen_0 = true;
            }
            else
            {
                if(cell_in_0(counted_0, total_1))
                {
                    uint _S2149 = atomic_load_explicit(kernelContext_254->atom_0+(_S2137 + 2U * total_1 + 1U), memory_order_relaxed);
                    _S2129 = _S2149 == k_88;
                }
                else
                {
                    _S2129 = false;
                }
                seen_0 = _S2129;
            }
            total_1 = total_1 + 1U;
        }
        if(seen_0)
        {
            c_29 = c_29 + 1U;
            continue;
        }
        uint e_15 = c_29;
        float3 at_28 = _S2146;
        uint n_9 = 0U;
        for(;;)
        {
            if(e_15 < 64U)
            {
            }
            else
            {
                break;
            }
            if(!cell_in_0(counted_0, e_15))
            {
                _S2129 = true;
            }
            else
            {
                uint _S2150 = atomic_load_explicit(kernelContext_254->atom_0+(_S2137 + 2U * e_15 + 1U), memory_order_relaxed);
                _S2129 = _S2150 != k_88;
            }
            if(_S2129)
            {
                e_15 = e_15 + 1U;
                continue;
            }
            thread float rho_4;
            float3 _S2151 = contact_28 + cover_offset_0(e_15, d_39, _S2134, &rho_4);
            uint _S2152 = atomic_load_explicit(kernelContext_254->atom_0+(_S2137 + 2U * e_15), memory_order_relaxed);
            uint _S2153 = n_9 + 1U;
            at_28 = at_28 + (_S2151 + d_39 * float3(unordered_0(_S2152)) );
            n_9 = _S2153;
            e_15 = e_15 + 1U;
        }
        float _S2154 = float(n_9);
        float3 at_29 = at_28 / float3(_S2154) ;
        float _S2155 = strike_load_0(k_88, b_64, d_39 * float3((_S2133.x * _S2154 / float(total_2))) , at_29, _S2133.y, budget_1 - energy_4, kernelContext_254);
        float3 point_2 = point_1 + float3(_S2155)  * at_29;
        energy_4 = energy_4 + _S2155;
        point_1 = point_2;
        c_29 = c_29 + 1U;
    }
    *(kernelContext_254->crush_rw_0+bill_2) = packed_float4(float4(energy_4, float(s_46 + 1U), 0.0f, 0.0f)) ;
    if(energy_4 > 0.0f)
    {
        *(kernelContext_254->crush_rw_0+_S2130) = packed_float4(float4(point_1 / float3(energy_4) , 0.0f)) ;
    }
    return energy_4;
}

[[kernel]] void fr_strike_crush(uint3 id_88 [[thread_position_in_grid]], FractureParams_0 constant* params_95 [[buffer(0)]], atomic<uint> device* atom_95 [[buffer(5)]], uint device* work_95 [[buffer(4)]], uint device* sort_95 [[buffer(11)]], packed_float4 device* loads_95 [[buffer(12)]], packed_float4 device* frames_95 [[buffer(6)]], packed_float4 device* bodies_95 [[buffer(7)]], packed_float4 device* chunks_95 [[buffer(1)]], Record_natural_0 device* manifolds_95 [[buffer(10)]], packed_uint4 device* bonds_96 [[buffer(2)]], uint device* args_95 [[buffer(13)]], uint device* info_95 [[buffer(15)]], ScanParams_0 constant* scan_95 [[buffer(14)]], packed_float4 device* parts_95 [[buffer(3)]], packed_float4 device* colliders_95 [[buffer(8)]], packed_uint4 device* collider_info_95 [[buffer(9)]], packed_float4 device* view_chunks_95 [[buffer(17)]], ViewParams_0 constant* view_95 [[buffer(16)]], packed_float4 device* objects_95 [[buffer(18)]], uint device* shot_bodies_95 [[buffer(20)]], float device* lines_95 [[buffer(19)]], packed_float4 device* geometry_95 [[buffer(21)]], packed_float4 device* shots_95 [[buffer(22)]], packed_float4 device* lp_95 [[buffer(24)]], packed_float4 device* ext_98 [[buffer(23)]], packed_float4 device* engine_contacts_95 [[buffer(25)]], CrushParams_0 constant* crush_95 [[buffer(28)]], packed_float4 device* crush_rw_95 [[buffer(27)]], packed_float4 device* crush_tab_95 [[buffer(26)]], packed_float4 device* sw_95 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_255;
    (&kernelContext_255)->params_0 = params_95;
    (&kernelContext_255)->atom_0 = atom_95;
    (&kernelContext_255)->work_0 = work_95;
    (&kernelContext_255)->sort_0 = sort_95;
    (&kernelContext_255)->loads_0 = loads_95;
    (&kernelContext_255)->frames_0 = frames_95;
    (&kernelContext_255)->bodies_0 = bodies_95;
    (&kernelContext_255)->chunks_0 = chunks_95;
    (&kernelContext_255)->manifolds_0 = manifolds_95;
    (&kernelContext_255)->bonds_0 = bonds_96;
    (&kernelContext_255)->args_0 = args_95;
    (&kernelContext_255)->info_0 = info_95;
    (&kernelContext_255)->scan_0 = scan_95;
    (&kernelContext_255)->parts_0 = parts_95;
    (&kernelContext_255)->colliders_0 = colliders_95;
    (&kernelContext_255)->collider_info_0 = collider_info_95;
    (&kernelContext_255)->view_chunks_0 = view_chunks_95;
    (&kernelContext_255)->view_0 = view_95;
    (&kernelContext_255)->objects_0 = objects_95;
    (&kernelContext_255)->shot_bodies_0 = shot_bodies_95;
    (&kernelContext_255)->lines_0 = lines_95;
    (&kernelContext_255)->geometry_0 = geometry_95;
    (&kernelContext_255)->shots_0 = shots_95;
    (&kernelContext_255)->lp_0 = lp_95;
    (&kernelContext_255)->ext_0 = ext_98;
    (&kernelContext_255)->engine_contacts_0 = engine_contacts_95;
    (&kernelContext_255)->crush_0 = crush_95;
    (&kernelContext_255)->crush_rw_0 = crush_rw_95;
    (&kernelContext_255)->crush_tab_0 = crush_tab_95;
    (&kernelContext_255)->sw_0 = sw_95;
    threadgroup array<uint, int(1024)> g_scan_95;
    (&kernelContext_255)->g_scan_0 = &g_scan_95;
    threadgroup array<float, int(64)> g_il_best_95;
    (&kernelContext_255)->g_il_best_0 = &g_il_best_95;
    threadgroup array<float, int(256)> g_gi_x_95;
    (&kernelContext_255)->g_gi_x_0 = &g_gi_x_95;
    threadgroup array<float, int(256)> g_gi_m_95;
    (&kernelContext_255)->g_gi_m_0 = &g_gi_m_95;
    threadgroup array<uint, int(1280)> g_gi_lo_95;
    (&kernelContext_255)->g_gi_lo_0 = &g_gi_lo_95;
    threadgroup array<uint, int(1280)> g_gi_hi_95;
    (&kernelContext_255)->g_gi_hi_0 = &g_gi_hi_95;
    uint s_47 = id_88.x;
    bool _S2156;
    if(s_47 >= (params_95->shot_count_0))
    {
        _S2156 = true;
    }
    else
    {
        _S2156 = ((&kernelContext_255)->crush_0->enabled_0) == 0U;
    }
    if(_S2156)
    {
        _S2156 = true;
    }
    else
    {
        bool _S2157 = lead_shot_0(s_47, &kernelContext_255);
        _S2156 = !_S2157;
    }
    if(_S2156)
    {
        return;
    }
    uint sb_5 = 7U * (as_type<uint>(((float4(*((&kernelContext_255)->shots_0+5U * s_47)) ).x)));
    float inv_mass_12 = (float4(*((&kernelContext_255)->bodies_0+sb_5)) ).w;
    float3 v_20 = (float4(*((&kernelContext_255)->bodies_0+(sb_5 + 3U))) ).xyz;
    float budget_2;
    if(inv_mass_12 > 0.0f)
    {
        budget_2 = 0.5f * dot(v_20, v_20) / inv_mass_12;
    }
    else
    {
        budget_2 = 1.00000001504746622e+30f;
    }
    uint b_65 = 0U;
    for(;;)
    {
        if(b_65 < ((&kernelContext_255)->params_0->body_count_0))
        {
        }
        else
        {
            break;
        }
        thread uint shot_13;
        bool _S2158 = struck_0(b_65, &shot_13, &kernelContext_255);
        if(!_S2158)
        {
            _S2156 = true;
        }
        else
        {
            bool _S2159 = same_body_0(shot_13, s_47, &kernelContext_255);
            _S2156 = !_S2159;
        }
        bool _S2160;
        if(_S2156)
        {
            _S2160 = true;
        }
        else
        {
            _S2160 = ((float4(*((&kernelContext_255)->crush_rw_0+((&kernelContext_255)->crush_0->r_bill_0 + 4U * b_65 + 3U))) ).w) == 0.0f;
        }
        if(_S2160)
        {
            b_65 = b_65 + 1U;
            continue;
        }
        float _S2161 = strike_crush_body_0(b_65, shot_13, budget_2, &kernelContext_255);
        budget_2 = budget_2 - _S2161;
        b_65 = b_65 + 1U;
    }
    return;
}

[[kernel]] void fr_crush_bill(uint3 id_89 [[thread_position_in_grid]], FractureParams_0 constant* params_96 [[buffer(0)]], atomic<uint> device* atom_96 [[buffer(5)]], uint device* work_96 [[buffer(4)]], uint device* sort_96 [[buffer(11)]], packed_float4 device* loads_96 [[buffer(12)]], packed_float4 device* frames_96 [[buffer(6)]], packed_float4 device* bodies_96 [[buffer(7)]], packed_float4 device* chunks_96 [[buffer(1)]], Record_natural_0 device* manifolds_96 [[buffer(10)]], packed_uint4 device* bonds_97 [[buffer(2)]], uint device* args_96 [[buffer(13)]], uint device* info_96 [[buffer(15)]], ScanParams_0 constant* scan_96 [[buffer(14)]], packed_float4 device* parts_96 [[buffer(3)]], packed_float4 device* colliders_96 [[buffer(8)]], packed_uint4 device* collider_info_96 [[buffer(9)]], packed_float4 device* view_chunks_96 [[buffer(17)]], ViewParams_0 constant* view_96 [[buffer(16)]], packed_float4 device* objects_96 [[buffer(18)]], uint device* shot_bodies_96 [[buffer(20)]], float device* lines_96 [[buffer(19)]], packed_float4 device* geometry_96 [[buffer(21)]], packed_float4 device* shots_96 [[buffer(22)]], packed_float4 device* lp_96 [[buffer(24)]], packed_float4 device* ext_99 [[buffer(23)]], packed_float4 device* engine_contacts_96 [[buffer(25)]], CrushParams_0 constant* crush_96 [[buffer(28)]], packed_float4 device* crush_rw_96 [[buffer(27)]], packed_float4 device* crush_tab_96 [[buffer(26)]], packed_float4 device* sw_96 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_256;
    (&kernelContext_256)->params_0 = params_96;
    (&kernelContext_256)->atom_0 = atom_96;
    (&kernelContext_256)->work_0 = work_96;
    (&kernelContext_256)->sort_0 = sort_96;
    (&kernelContext_256)->loads_0 = loads_96;
    (&kernelContext_256)->frames_0 = frames_96;
    (&kernelContext_256)->bodies_0 = bodies_96;
    (&kernelContext_256)->chunks_0 = chunks_96;
    (&kernelContext_256)->manifolds_0 = manifolds_96;
    (&kernelContext_256)->bonds_0 = bonds_97;
    (&kernelContext_256)->args_0 = args_96;
    (&kernelContext_256)->info_0 = info_96;
    (&kernelContext_256)->scan_0 = scan_96;
    (&kernelContext_256)->parts_0 = parts_96;
    (&kernelContext_256)->colliders_0 = colliders_96;
    (&kernelContext_256)->collider_info_0 = collider_info_96;
    (&kernelContext_256)->view_chunks_0 = view_chunks_96;
    (&kernelContext_256)->view_0 = view_96;
    (&kernelContext_256)->objects_0 = objects_96;
    (&kernelContext_256)->shot_bodies_0 = shot_bodies_96;
    (&kernelContext_256)->lines_0 = lines_96;
    (&kernelContext_256)->geometry_0 = geometry_96;
    (&kernelContext_256)->shots_0 = shots_96;
    (&kernelContext_256)->lp_0 = lp_96;
    (&kernelContext_256)->ext_0 = ext_99;
    (&kernelContext_256)->engine_contacts_0 = engine_contacts_96;
    (&kernelContext_256)->crush_0 = crush_96;
    (&kernelContext_256)->crush_rw_0 = crush_rw_96;
    (&kernelContext_256)->crush_tab_0 = crush_tab_96;
    (&kernelContext_256)->sw_0 = sw_96;
    threadgroup array<uint, int(1024)> g_scan_96;
    (&kernelContext_256)->g_scan_0 = &g_scan_96;
    threadgroup array<float, int(64)> g_il_best_96;
    (&kernelContext_256)->g_il_best_0 = &g_il_best_96;
    threadgroup array<float, int(256)> g_gi_x_96;
    (&kernelContext_256)->g_gi_x_0 = &g_gi_x_96;
    threadgroup array<float, int(256)> g_gi_m_96;
    (&kernelContext_256)->g_gi_m_0 = &g_gi_m_96;
    threadgroup array<uint, int(1280)> g_gi_lo_96;
    (&kernelContext_256)->g_gi_lo_0 = &g_gi_lo_96;
    threadgroup array<uint, int(1280)> g_gi_hi_96;
    (&kernelContext_256)->g_gi_hi_0 = &g_gi_hi_96;
    uint s_48 = id_89.x;
    bool _S2162;
    if(s_48 >= (params_96->shot_count_0))
    {
        _S2162 = true;
    }
    else
    {
        _S2162 = ((&kernelContext_256)->crush_0->enabled_0) == 0U;
    }
    if(_S2162)
    {
        return;
    }
    *((&kernelContext_256)->crush_rw_0+((&kernelContext_256)->crush_0->r_shot_0 + s_48)) = packed_float4(float4(0.0f) ) ;
    bool _S2163 = lead_shot_0(s_48, &kernelContext_256);
    if(!_S2163)
    {
        return;
    }
    uint b_66 = 0U;
    float energy_5 = 0.0f;
    for(;;)
    {
        if(b_66 < ((&kernelContext_256)->params_0->body_count_0))
        {
        }
        else
        {
            break;
        }
        float4 _S2164 = float4(*((&kernelContext_256)->crush_rw_0+((&kernelContext_256)->crush_0->r_bill_0 + 4U * b_66))) ;
        float _S2165 = _S2164.y;
        if(_S2165 > 0.0f)
        {
            bool _S2166 = same_body_0(uint(_S2165) - 1U, s_48, &kernelContext_256);
            _S2162 = _S2166;
        }
        else
        {
            _S2162 = false;
        }
        if(_S2162)
        {
            energy_5 = energy_5 + _S2164.x;
        }
        b_66 = b_66 + 1U;
    }
    if(!(energy_5 > 0.0f))
    {
        return;
    }
    uint sb_6 = 7U * (as_type<uint>(((float4(*((&kernelContext_256)->shots_0+5U * s_48)) ).x)));
    float inv_mass_13 = (float4(*((&kernelContext_256)->bodies_0+sb_6)) ).w;
    if(!(inv_mass_13 > 0.0f))
    {
        return;
    }
    float m_10 = 1.0f / inv_mass_13;
    float3 v_21 = (float4(*((&kernelContext_256)->bodies_0+(sb_6 + 3U))) ).xyz;
    float speed_16 = length(v_21);
    float j_26 = m_10 * (speed_16 - sqrt(max(speed_16 * speed_16 - 2.0f * energy_5 / m_10, 0.0f)));
    bool _S2167 = speed_16 > 0.0f;
    float3 _S2168;
    if(_S2167)
    {
        _S2168 = - v_21 * float3((j_26 / (m_10 * speed_16))) ;
    }
    else
    {
        _S2168 = float3(0.0f) ;
    }
    uint region_8 = 0U;
    for(;;)
    {
        if(region_8 < 2U)
        {
        }
        else
        {
            break;
        }
        uint w_14 = sb_6 + region_8 * 7U * (&kernelContext_256)->params_0->max_bodies_0 + 3U;
        *((&kernelContext_256)->bodies_0+w_14) = packed_float4(float4((float4(*((&kernelContext_256)->bodies_0+w_14)) ).xyz + _S2168, (float4(*((&kernelContext_256)->bodies_0+w_14)) ).w)) ;
        region_8 = region_8 + 1U;
    }
    packed_float4 device* _S2169 = (&kernelContext_256)->crush_rw_0+((&kernelContext_256)->crush_0->r_shot_0 + s_48);
    if(_S2167)
    {
        _S2168 = v_21 * float3((j_26 / speed_16)) ;
    }
    else
    {
        _S2168 = float3(0.0f) ;
    }
    *_S2169 = packed_float4(float4(_S2168, energy_5)) ;
    return;
}

float3 inverse_rotate_0(const Quat_0 thread* q_40, float3 v_22)
{
    thread Quat_0 c_30;
    (&c_30)->w_0 = q_40->w_0;
    (&c_30)->x_0 = - q_40->x_0;
    (&c_30)->y_0 = - q_40->y_0;
    (&c_30)->z_0 = - q_40->z_0;
    thread Quat_0 _S2170 = c_30;
    float3 _S2171 = rotate_0(&_S2170, v_22);
    return _S2171;
}

[[kernel]] void fr_crush_push(uint3 id_90 [[thread_position_in_grid]], FractureParams_0 constant* params_97 [[buffer(0)]], atomic<uint> device* atom_97 [[buffer(5)]], uint device* work_97 [[buffer(4)]], uint device* sort_97 [[buffer(11)]], packed_float4 device* loads_97 [[buffer(12)]], packed_float4 device* frames_97 [[buffer(6)]], packed_float4 device* bodies_97 [[buffer(7)]], packed_float4 device* chunks_97 [[buffer(1)]], Record_natural_0 device* manifolds_97 [[buffer(10)]], packed_uint4 device* bonds_98 [[buffer(2)]], uint device* args_97 [[buffer(13)]], uint device* info_97 [[buffer(15)]], ScanParams_0 constant* scan_97 [[buffer(14)]], packed_float4 device* parts_97 [[buffer(3)]], packed_float4 device* colliders_97 [[buffer(8)]], packed_uint4 device* collider_info_97 [[buffer(9)]], packed_float4 device* view_chunks_97 [[buffer(17)]], ViewParams_0 constant* view_97 [[buffer(16)]], packed_float4 device* objects_97 [[buffer(18)]], uint device* shot_bodies_97 [[buffer(20)]], float device* lines_97 [[buffer(19)]], packed_float4 device* geometry_97 [[buffer(21)]], packed_float4 device* shots_97 [[buffer(22)]], packed_float4 device* lp_97 [[buffer(24)]], packed_float4 device* ext_100 [[buffer(23)]], packed_float4 device* engine_contacts_97 [[buffer(25)]], CrushParams_0 constant* crush_97 [[buffer(28)]], packed_float4 device* crush_rw_97 [[buffer(27)]], packed_float4 device* crush_tab_97 [[buffer(26)]], packed_float4 device* sw_97 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_257;
    (&kernelContext_257)->params_0 = params_97;
    (&kernelContext_257)->atom_0 = atom_97;
    (&kernelContext_257)->work_0 = work_97;
    (&kernelContext_257)->sort_0 = sort_97;
    (&kernelContext_257)->loads_0 = loads_97;
    (&kernelContext_257)->frames_0 = frames_97;
    (&kernelContext_257)->bodies_0 = bodies_97;
    (&kernelContext_257)->chunks_0 = chunks_97;
    (&kernelContext_257)->manifolds_0 = manifolds_97;
    (&kernelContext_257)->bonds_0 = bonds_98;
    (&kernelContext_257)->args_0 = args_97;
    (&kernelContext_257)->info_0 = info_97;
    (&kernelContext_257)->scan_0 = scan_97;
    (&kernelContext_257)->parts_0 = parts_97;
    (&kernelContext_257)->colliders_0 = colliders_97;
    (&kernelContext_257)->collider_info_0 = collider_info_97;
    (&kernelContext_257)->view_chunks_0 = view_chunks_97;
    (&kernelContext_257)->view_0 = view_97;
    (&kernelContext_257)->objects_0 = objects_97;
    (&kernelContext_257)->shot_bodies_0 = shot_bodies_97;
    (&kernelContext_257)->lines_0 = lines_97;
    (&kernelContext_257)->geometry_0 = geometry_97;
    (&kernelContext_257)->shots_0 = shots_97;
    (&kernelContext_257)->lp_0 = lp_97;
    (&kernelContext_257)->ext_0 = ext_100;
    (&kernelContext_257)->engine_contacts_0 = engine_contacts_97;
    (&kernelContext_257)->crush_0 = crush_97;
    (&kernelContext_257)->crush_rw_0 = crush_rw_97;
    (&kernelContext_257)->crush_tab_0 = crush_tab_97;
    (&kernelContext_257)->sw_0 = sw_97;
    threadgroup array<uint, int(1024)> g_scan_97;
    (&kernelContext_257)->g_scan_0 = &g_scan_97;
    threadgroup array<float, int(64)> g_il_best_97;
    (&kernelContext_257)->g_il_best_0 = &g_il_best_97;
    threadgroup array<float, int(256)> g_gi_x_97;
    (&kernelContext_257)->g_gi_x_0 = &g_gi_x_97;
    threadgroup array<float, int(256)> g_gi_m_97;
    (&kernelContext_257)->g_gi_m_0 = &g_gi_m_97;
    threadgroup array<uint, int(1280)> g_gi_lo_97;
    (&kernelContext_257)->g_gi_lo_0 = &g_gi_lo_97;
    threadgroup array<uint, int(1280)> g_gi_hi_97;
    (&kernelContext_257)->g_gi_hi_0 = &g_gi_hi_97;
    uint b_67 = id_90.x;
    bool _S2172;
    if(b_67 >= (params_97->body_count_0))
    {
        _S2172 = true;
    }
    else
    {
        _S2172 = ((&kernelContext_257)->params_0->shot_count_0) == 0U;
    }
    if(_S2172)
    {
        _S2172 = true;
    }
    else
    {
        _S2172 = ((&kernelContext_257)->crush_0->enabled_0) == 0U;
    }
    if(_S2172)
    {
        return;
    }
    uint _S2173 = 4U * b_67;
    float4 _S2174 = float4(*((&kernelContext_257)->crush_rw_0+((&kernelContext_257)->crush_0->r_bill_0 + _S2173))) ;
    float _S2175 = _S2174.x;
    if(!(_S2175 > 0.0f))
    {
        return;
    }
    uint _S2176 = lead_of_0(uint(_S2174.y) - 1U, &kernelContext_257);
    float4 _S2177 = float4(*((&kernelContext_257)->crush_rw_0+((&kernelContext_257)->crush_0->r_shot_0 + _S2176))) ;
    uint bw_0 = 7U * b_67;
    float inv_mass_14 = (float4(*((&kernelContext_257)->bodies_0+bw_0)) ).w;
    float _S2178 = _S2177.w;
    if(!(_S2178 > 0.0f))
    {
        _S2172 = true;
    }
    else
    {
        _S2172 = inv_mass_14 == 0.0f;
    }
    if(_S2172)
    {
        return;
    }
    float3 j_27 = _S2177.xyz * float3((_S2175 / _S2178)) ;
    Quat_0 o_15 = quat_of_0(float4(*((&kernelContext_257)->bodies_0+(bw_0 + 1U))) );
    float3 inv_i_0 = (float4(*((&kernelContext_257)->bodies_0+(bw_0 + 2U))) ).xyz;
    float3 _S2179 = cross(to_rubble_0((float4(*((&kernelContext_257)->crush_rw_0+((&kernelContext_257)->crush_0->r_bill_0 + _S2173 + 1U))) ).xyz) - (float4(*((&kernelContext_257)->bodies_0+bw_0)) ).xyz, j_27);
    thread Quat_0 _S2180 = o_15;
    float3 _S2181 = inverse_rotate_0(&_S2180, _S2179);
    float3 _S2182 = inv_i_0 * _S2181;
    thread Quat_0 _S2183 = o_15;
    float3 _S2184 = rotate_0(&_S2183, _S2182);
    uint region_9 = 0U;
    for(;;)
    {
        if(region_9 < 2U)
        {
        }
        else
        {
            break;
        }
        uint w_15 = bw_0 + region_9 * 7U * (&kernelContext_257)->params_0->max_bodies_0;
        uint _S2185 = w_15 + 3U;
        *((&kernelContext_257)->bodies_0+_S2185) = packed_float4(float4((float4(*((&kernelContext_257)->bodies_0+_S2185)) ).xyz + j_27 * float3(inv_mass_14) , (float4(*((&kernelContext_257)->bodies_0+_S2185)) ).w)) ;
        uint _S2186 = w_15 + 4U;
        *((&kernelContext_257)->bodies_0+_S2186) = packed_float4(float4((float4(*((&kernelContext_257)->bodies_0+_S2186)) ).xyz + _S2184, (float4(*((&kernelContext_257)->bodies_0+_S2186)) ).w)) ;
        region_9 = region_9 + 1U;
    }
    return;
}

[[kernel]] void fr_crush_bonds_gate(uint3 id_91 [[thread_position_in_grid]], FractureParams_0 constant* params_98 [[buffer(0)]], atomic<uint> device* atom_98 [[buffer(5)]], uint device* work_98 [[buffer(4)]], uint device* sort_98 [[buffer(11)]], packed_float4 device* loads_98 [[buffer(12)]], packed_float4 device* frames_98 [[buffer(6)]], packed_float4 device* bodies_98 [[buffer(7)]], packed_float4 device* chunks_98 [[buffer(1)]], Record_natural_0 device* manifolds_98 [[buffer(10)]], packed_uint4 device* bonds_99 [[buffer(2)]], uint device* args_98 [[buffer(13)]], uint device* info_98 [[buffer(15)]], ScanParams_0 constant* scan_98 [[buffer(14)]], packed_float4 device* parts_98 [[buffer(3)]], packed_float4 device* colliders_98 [[buffer(8)]], packed_uint4 device* collider_info_98 [[buffer(9)]], packed_float4 device* view_chunks_98 [[buffer(17)]], ViewParams_0 constant* view_98 [[buffer(16)]], packed_float4 device* objects_98 [[buffer(18)]], uint device* shot_bodies_98 [[buffer(20)]], float device* lines_98 [[buffer(19)]], packed_float4 device* geometry_98 [[buffer(21)]], packed_float4 device* shots_98 [[buffer(22)]], packed_float4 device* lp_98 [[buffer(24)]], packed_float4 device* ext_101 [[buffer(23)]], packed_float4 device* engine_contacts_98 [[buffer(25)]], CrushParams_0 constant* crush_98 [[buffer(28)]], packed_float4 device* crush_rw_98 [[buffer(27)]], packed_float4 device* crush_tab_98 [[buffer(26)]], packed_float4 device* sw_98 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_258;
    (&kernelContext_258)->params_0 = params_98;
    (&kernelContext_258)->atom_0 = atom_98;
    (&kernelContext_258)->work_0 = work_98;
    (&kernelContext_258)->sort_0 = sort_98;
    (&kernelContext_258)->loads_0 = loads_98;
    (&kernelContext_258)->frames_0 = frames_98;
    (&kernelContext_258)->bodies_0 = bodies_98;
    (&kernelContext_258)->chunks_0 = chunks_98;
    (&kernelContext_258)->manifolds_0 = manifolds_98;
    (&kernelContext_258)->bonds_0 = bonds_99;
    (&kernelContext_258)->args_0 = args_98;
    (&kernelContext_258)->info_0 = info_98;
    (&kernelContext_258)->scan_0 = scan_98;
    (&kernelContext_258)->parts_0 = parts_98;
    (&kernelContext_258)->colliders_0 = colliders_98;
    (&kernelContext_258)->collider_info_0 = collider_info_98;
    (&kernelContext_258)->view_chunks_0 = view_chunks_98;
    (&kernelContext_258)->view_0 = view_98;
    (&kernelContext_258)->objects_0 = objects_98;
    (&kernelContext_258)->shot_bodies_0 = shot_bodies_98;
    (&kernelContext_258)->lines_0 = lines_98;
    (&kernelContext_258)->geometry_0 = geometry_98;
    (&kernelContext_258)->shots_0 = shots_98;
    (&kernelContext_258)->lp_0 = lp_98;
    (&kernelContext_258)->ext_0 = ext_101;
    (&kernelContext_258)->engine_contacts_0 = engine_contacts_98;
    (&kernelContext_258)->crush_0 = crush_98;
    (&kernelContext_258)->crush_rw_0 = crush_rw_98;
    (&kernelContext_258)->crush_tab_0 = crush_tab_98;
    (&kernelContext_258)->sw_0 = sw_98;
    threadgroup array<uint, int(1024)> g_scan_98;
    (&kernelContext_258)->g_scan_0 = &g_scan_98;
    threadgroup array<float, int(64)> g_il_best_98;
    (&kernelContext_258)->g_il_best_0 = &g_il_best_98;
    threadgroup array<float, int(256)> g_gi_x_98;
    (&kernelContext_258)->g_gi_x_0 = &g_gi_x_98;
    threadgroup array<float, int(256)> g_gi_m_98;
    (&kernelContext_258)->g_gi_m_0 = &g_gi_m_98;
    threadgroup array<uint, int(1280)> g_gi_lo_98;
    (&kernelContext_258)->g_gi_lo_0 = &g_gi_lo_98;
    threadgroup array<uint, int(1280)> g_gi_hi_98;
    (&kernelContext_258)->g_gi_hi_0 = &g_gi_hi_98;
    bool run_2;
    if((crush_98->enabled_0) != 0U)
    {
        uint _S2187 = a_counters_1(&kernelContext_258);
        uint _S2188 = atomic_load_explicit((&kernelContext_258)->atom_0+(_S2187 + 24U), memory_order_relaxed);
        run_2 = _S2188 != 0U;
    }
    else
    {
        run_2 = false;
    }
    uint _S2189 = a_counters_1(&kernelContext_258);
    atomic_store_explicit((&kernelContext_258)->atom_0+(_S2189 + 24U), 0U, memory_order_relaxed);
    uint _S2190;
    if(run_2)
    {
        uint _S2191 = groups_of_0((&kernelContext_258)->params_0->bond_count_0, 64U);
        _S2190 = _S2191;
    }
    else
    {
        _S2190 = 0U;
    }
    set_args_0(32U, _S2190, &kernelContext_258);
    if(run_2)
    {
        uint _S2192 = groups_of_0((&kernelContext_258)->params_0->chunk_count_0, 64U);
        _S2190 = _S2192;
    }
    else
    {
        _S2190 = 0U;
    }
    set_args_0(33U, _S2190, &kernelContext_258);
    return;
}

[[kernel]] void fr_crush_bonds(uint3 id_92 [[thread_position_in_grid]], FractureParams_0 constant* params_99 [[buffer(0)]], atomic<uint> device* atom_99 [[buffer(5)]], uint device* work_99 [[buffer(4)]], uint device* sort_99 [[buffer(11)]], packed_float4 device* loads_99 [[buffer(12)]], packed_float4 device* frames_99 [[buffer(6)]], packed_float4 device* bodies_99 [[buffer(7)]], packed_float4 device* chunks_99 [[buffer(1)]], Record_natural_0 device* manifolds_99 [[buffer(10)]], packed_uint4 device* bonds_100 [[buffer(2)]], uint device* args_99 [[buffer(13)]], uint device* info_99 [[buffer(15)]], ScanParams_0 constant* scan_99 [[buffer(14)]], packed_float4 device* parts_99 [[buffer(3)]], packed_float4 device* colliders_99 [[buffer(8)]], packed_uint4 device* collider_info_99 [[buffer(9)]], packed_float4 device* view_chunks_99 [[buffer(17)]], ViewParams_0 constant* view_99 [[buffer(16)]], packed_float4 device* objects_99 [[buffer(18)]], uint device* shot_bodies_99 [[buffer(20)]], float device* lines_99 [[buffer(19)]], packed_float4 device* geometry_99 [[buffer(21)]], packed_float4 device* shots_99 [[buffer(22)]], packed_float4 device* lp_99 [[buffer(24)]], packed_float4 device* ext_102 [[buffer(23)]], packed_float4 device* engine_contacts_99 [[buffer(25)]], CrushParams_0 constant* crush_99 [[buffer(28)]], packed_float4 device* crush_rw_99 [[buffer(27)]], packed_float4 device* crush_tab_99 [[buffer(26)]], packed_float4 device* sw_99 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_259;
    (&kernelContext_259)->params_0 = params_99;
    (&kernelContext_259)->atom_0 = atom_99;
    (&kernelContext_259)->work_0 = work_99;
    (&kernelContext_259)->sort_0 = sort_99;
    (&kernelContext_259)->loads_0 = loads_99;
    (&kernelContext_259)->frames_0 = frames_99;
    (&kernelContext_259)->bodies_0 = bodies_99;
    (&kernelContext_259)->chunks_0 = chunks_99;
    (&kernelContext_259)->manifolds_0 = manifolds_99;
    (&kernelContext_259)->bonds_0 = bonds_100;
    (&kernelContext_259)->args_0 = args_99;
    (&kernelContext_259)->info_0 = info_99;
    (&kernelContext_259)->scan_0 = scan_99;
    (&kernelContext_259)->parts_0 = parts_99;
    (&kernelContext_259)->colliders_0 = colliders_99;
    (&kernelContext_259)->collider_info_0 = collider_info_99;
    (&kernelContext_259)->view_chunks_0 = view_chunks_99;
    (&kernelContext_259)->view_0 = view_99;
    (&kernelContext_259)->objects_0 = objects_99;
    (&kernelContext_259)->shot_bodies_0 = shot_bodies_99;
    (&kernelContext_259)->lines_0 = lines_99;
    (&kernelContext_259)->geometry_0 = geometry_99;
    (&kernelContext_259)->shots_0 = shots_99;
    (&kernelContext_259)->lp_0 = lp_99;
    (&kernelContext_259)->ext_0 = ext_102;
    (&kernelContext_259)->engine_contacts_0 = engine_contacts_99;
    (&kernelContext_259)->crush_0 = crush_99;
    (&kernelContext_259)->crush_rw_0 = crush_rw_99;
    (&kernelContext_259)->crush_tab_0 = crush_tab_99;
    (&kernelContext_259)->sw_0 = sw_99;
    threadgroup array<uint, int(1024)> g_scan_99;
    (&kernelContext_259)->g_scan_0 = &g_scan_99;
    threadgroup array<float, int(64)> g_il_best_99;
    (&kernelContext_259)->g_il_best_0 = &g_il_best_99;
    threadgroup array<float, int(256)> g_gi_x_99;
    (&kernelContext_259)->g_gi_x_0 = &g_gi_x_99;
    threadgroup array<float, int(256)> g_gi_m_99;
    (&kernelContext_259)->g_gi_m_0 = &g_gi_m_99;
    threadgroup array<uint, int(1280)> g_gi_lo_99;
    (&kernelContext_259)->g_gi_lo_0 = &g_gi_lo_99;
    threadgroup array<uint, int(1280)> g_gi_hi_99;
    (&kernelContext_259)->g_gi_hi_0 = &g_gi_hi_99;
    uint i_32 = id_92.x;
    bool _S2193;
    if(i_32 >= (params_99->bond_count_0))
    {
        _S2193 = true;
    }
    else
    {
        _S2193 = ((&kernelContext_259)->crush_0->enabled_0) == 0U;
    }
    if(_S2193)
    {
        _S2193 = true;
    }
    else
    {
        uint _S2194 = w_alive_0(&kernelContext_259);
        _S2193 = (*((&kernelContext_259)->work_0+(_S2194 + i_32))) == 0U;
    }
    if(_S2193)
    {
        return;
    }
    uint4 _S2195 = uint4(*((&kernelContext_259)->bonds_0+i_32)) ;
    uint _S2196 = _S2195.x;
    if((((as_type<uint>(((float4(*((&kernelContext_259)->crush_rw_0+_S2196)) ).w))) | (as_type<uint>(((float4(*((&kernelContext_259)->crush_rw_0+_S2195.y)) ).w)))) & 2U) == 0U)
    {
        return;
    }
    uint _S2197 = w_alive_0(&kernelContext_259);
    *((&kernelContext_259)->work_0+(_S2197 + i_32)) = 0U;
    uint _S2198 = a_dirty_0(&kernelContext_259);
    uint _S2199 = body_of_0(_S2196, &kernelContext_259);
    uint _S2200 = atomic_fetch_or_explicit((&kernelContext_259)->atom_0+(_S2198 + _S2199), 1U, memory_order_relaxed);
    uint _S2201 = a_counters_1(&kernelContext_259);
    uint _S2202 = atomic_fetch_add_explicit((&kernelContext_259)->atom_0+_S2201, 1U, memory_order_relaxed);
    uint _S2203 = atomic_fetch_add_explicit((&kernelContext_259)->atom_0+(_S2201 + 1U), 1U, memory_order_relaxed);
    event_broken_0(i_32, &kernelContext_259);
    return;
}

uint crush_pieces_0(uint k_89, KernelContext_0 thread* kernelContext_260)
{
    if((kernelContext_260->crush_0->mode_1) == 1U)
    {
        return kernelContext_260->crush_0->fragments_0;
    }
    if((kernelContext_260->crush_0->mode_1) == 2U)
    {
        return uint((float4(*(kernelContext_260->crush_tab_0+(2U * k_89 + 1U))) ).w + 0.5f);
    }
    return 0U;
}

[[kernel]] void fr_crush_mark(uint3 id_93 [[thread_position_in_grid]], FractureParams_0 constant* params_100 [[buffer(0)]], atomic<uint> device* atom_100 [[buffer(5)]], uint device* work_100 [[buffer(4)]], uint device* sort_100 [[buffer(11)]], packed_float4 device* loads_100 [[buffer(12)]], packed_float4 device* frames_100 [[buffer(6)]], packed_float4 device* bodies_100 [[buffer(7)]], packed_float4 device* chunks_100 [[buffer(1)]], Record_natural_0 device* manifolds_100 [[buffer(10)]], packed_uint4 device* bonds_101 [[buffer(2)]], uint device* args_100 [[buffer(13)]], uint device* info_100 [[buffer(15)]], ScanParams_0 constant* scan_100 [[buffer(14)]], packed_float4 device* parts_100 [[buffer(3)]], packed_float4 device* colliders_100 [[buffer(8)]], packed_uint4 device* collider_info_100 [[buffer(9)]], packed_float4 device* view_chunks_100 [[buffer(17)]], ViewParams_0 constant* view_100 [[buffer(16)]], packed_float4 device* objects_100 [[buffer(18)]], uint device* shot_bodies_100 [[buffer(20)]], float device* lines_100 [[buffer(19)]], packed_float4 device* geometry_100 [[buffer(21)]], packed_float4 device* shots_100 [[buffer(22)]], packed_float4 device* lp_100 [[buffer(24)]], packed_float4 device* ext_103 [[buffer(23)]], packed_float4 device* engine_contacts_100 [[buffer(25)]], CrushParams_0 constant* crush_100 [[buffer(28)]], packed_float4 device* crush_rw_100 [[buffer(27)]], packed_float4 device* crush_tab_100 [[buffer(26)]], packed_float4 device* sw_100 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_261;
    (&kernelContext_261)->params_0 = params_100;
    (&kernelContext_261)->atom_0 = atom_100;
    (&kernelContext_261)->work_0 = work_100;
    (&kernelContext_261)->sort_0 = sort_100;
    (&kernelContext_261)->loads_0 = loads_100;
    (&kernelContext_261)->frames_0 = frames_100;
    (&kernelContext_261)->bodies_0 = bodies_100;
    (&kernelContext_261)->chunks_0 = chunks_100;
    (&kernelContext_261)->manifolds_0 = manifolds_100;
    (&kernelContext_261)->bonds_0 = bonds_101;
    (&kernelContext_261)->args_0 = args_100;
    (&kernelContext_261)->info_0 = info_100;
    (&kernelContext_261)->scan_0 = scan_100;
    (&kernelContext_261)->parts_0 = parts_100;
    (&kernelContext_261)->colliders_0 = colliders_100;
    (&kernelContext_261)->collider_info_0 = collider_info_100;
    (&kernelContext_261)->view_chunks_0 = view_chunks_100;
    (&kernelContext_261)->view_0 = view_100;
    (&kernelContext_261)->objects_0 = objects_100;
    (&kernelContext_261)->shot_bodies_0 = shot_bodies_100;
    (&kernelContext_261)->lines_0 = lines_100;
    (&kernelContext_261)->geometry_0 = geometry_100;
    (&kernelContext_261)->shots_0 = shots_100;
    (&kernelContext_261)->lp_0 = lp_100;
    (&kernelContext_261)->ext_0 = ext_103;
    (&kernelContext_261)->engine_contacts_0 = engine_contacts_100;
    (&kernelContext_261)->crush_0 = crush_100;
    (&kernelContext_261)->crush_rw_0 = crush_rw_100;
    (&kernelContext_261)->crush_tab_0 = crush_tab_100;
    (&kernelContext_261)->sw_0 = sw_100;
    threadgroup array<uint, int(1024)> g_scan_100;
    (&kernelContext_261)->g_scan_0 = &g_scan_100;
    threadgroup array<float, int(64)> g_il_best_100;
    (&kernelContext_261)->g_il_best_0 = &g_il_best_100;
    threadgroup array<float, int(256)> g_gi_x_100;
    (&kernelContext_261)->g_gi_x_0 = &g_gi_x_100;
    threadgroup array<float, int(256)> g_gi_m_100;
    (&kernelContext_261)->g_gi_m_0 = &g_gi_m_100;
    threadgroup array<uint, int(1280)> g_gi_lo_100;
    (&kernelContext_261)->g_gi_lo_0 = &g_gi_lo_100;
    threadgroup array<uint, int(1280)> g_gi_hi_100;
    (&kernelContext_261)->g_gi_hi_0 = &g_gi_hi_100;
    uint c_31 = id_93.x;
    bool _S2204;
    if(c_31 >= (params_100->chunk_count_0))
    {
        _S2204 = true;
    }
    else
    {
        _S2204 = ((&kernelContext_261)->crush_0->enabled_0) == 0U;
    }
    if(_S2204)
    {
        return;
    }
    uint _S2205 = crush_flags_0(c_31, &kernelContext_261);
    uint now_0;
    if((_S2205 & 2U) != 0U)
    {
        now_0 = 1U;
    }
    else
    {
        now_0 = 0U;
    }
    uint _S2206 = w_new_0(&kernelContext_261);
    uint device* _S2207 = (&kernelContext_261)->work_0+(_S2206 + c_31);
    bool _S2208 = now_0 != 0U;
    if(_S2208)
    {
        uint _S2209 = crush_pieces_0(c_31, &kernelContext_261);
        now_0 = 1048576U | _S2209;
    }
    else
    {
        now_0 = 0U;
    }
    *_S2207 = now_0;
    if(_S2208)
    {
        uint _S2210 = a_counters_1(&kernelContext_261);
        uint _S2211 = atomic_fetch_add_explicit((&kernelContext_261)->atom_0+(_S2210 + 10U), 1U, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_crush_gate(uint3 id_94 [[thread_position_in_grid]], FractureParams_0 constant* params_101 [[buffer(0)]], atomic<uint> device* atom_101 [[buffer(5)]], uint device* work_101 [[buffer(4)]], uint device* sort_101 [[buffer(11)]], packed_float4 device* loads_101 [[buffer(12)]], packed_float4 device* frames_101 [[buffer(6)]], packed_float4 device* bodies_101 [[buffer(7)]], packed_float4 device* chunks_101 [[buffer(1)]], Record_natural_0 device* manifolds_101 [[buffer(10)]], packed_uint4 device* bonds_102 [[buffer(2)]], uint device* args_101 [[buffer(13)]], uint device* info_101 [[buffer(15)]], ScanParams_0 constant* scan_101 [[buffer(14)]], packed_float4 device* parts_101 [[buffer(3)]], packed_float4 device* colliders_101 [[buffer(8)]], packed_uint4 device* collider_info_101 [[buffer(9)]], packed_float4 device* view_chunks_101 [[buffer(17)]], ViewParams_0 constant* view_101 [[buffer(16)]], packed_float4 device* objects_101 [[buffer(18)]], uint device* shot_bodies_101 [[buffer(20)]], float device* lines_101 [[buffer(19)]], packed_float4 device* geometry_101 [[buffer(21)]], packed_float4 device* shots_101 [[buffer(22)]], packed_float4 device* lp_101 [[buffer(24)]], packed_float4 device* ext_104 [[buffer(23)]], packed_float4 device* engine_contacts_101 [[buffer(25)]], CrushParams_0 constant* crush_101 [[buffer(28)]], packed_float4 device* crush_rw_101 [[buffer(27)]], packed_float4 device* crush_tab_101 [[buffer(26)]], packed_float4 device* sw_101 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_262;
    (&kernelContext_262)->params_0 = params_101;
    (&kernelContext_262)->atom_0 = atom_101;
    (&kernelContext_262)->work_0 = work_101;
    (&kernelContext_262)->sort_0 = sort_101;
    (&kernelContext_262)->loads_0 = loads_101;
    (&kernelContext_262)->frames_0 = frames_101;
    (&kernelContext_262)->bodies_0 = bodies_101;
    (&kernelContext_262)->chunks_0 = chunks_101;
    (&kernelContext_262)->manifolds_0 = manifolds_101;
    (&kernelContext_262)->bonds_0 = bonds_102;
    (&kernelContext_262)->args_0 = args_101;
    (&kernelContext_262)->info_0 = info_101;
    (&kernelContext_262)->scan_0 = scan_101;
    (&kernelContext_262)->parts_0 = parts_101;
    (&kernelContext_262)->colliders_0 = colliders_101;
    (&kernelContext_262)->collider_info_0 = collider_info_101;
    (&kernelContext_262)->view_chunks_0 = view_chunks_101;
    (&kernelContext_262)->view_0 = view_101;
    (&kernelContext_262)->objects_0 = objects_101;
    (&kernelContext_262)->shot_bodies_0 = shot_bodies_101;
    (&kernelContext_262)->lines_0 = lines_101;
    (&kernelContext_262)->geometry_0 = geometry_101;
    (&kernelContext_262)->shots_0 = shots_101;
    (&kernelContext_262)->lp_0 = lp_101;
    (&kernelContext_262)->ext_0 = ext_104;
    (&kernelContext_262)->engine_contacts_0 = engine_contacts_101;
    (&kernelContext_262)->crush_0 = crush_101;
    (&kernelContext_262)->crush_rw_0 = crush_rw_101;
    (&kernelContext_262)->crush_tab_0 = crush_tab_101;
    (&kernelContext_262)->sw_0 = sw_101;
    threadgroup array<uint, int(1024)> g_scan_101;
    (&kernelContext_262)->g_scan_0 = &g_scan_101;
    threadgroup array<float, int(64)> g_il_best_101;
    (&kernelContext_262)->g_il_best_0 = &g_il_best_101;
    threadgroup array<float, int(256)> g_gi_x_101;
    (&kernelContext_262)->g_gi_x_0 = &g_gi_x_101;
    threadgroup array<float, int(256)> g_gi_m_101;
    (&kernelContext_262)->g_gi_m_0 = &g_gi_m_101;
    threadgroup array<uint, int(1280)> g_gi_lo_101;
    (&kernelContext_262)->g_gi_lo_0 = &g_gi_lo_101;
    threadgroup array<uint, int(1280)> g_gi_hi_101;
    (&kernelContext_262)->g_gi_hi_0 = &g_gi_hi_101;
    bool run_3;
    if((crush_101->enabled_0) != 0U)
    {
        uint _S2212 = a_counters_1(&kernelContext_262);
        uint _S2213 = atomic_load_explicit((&kernelContext_262)->atom_0+(_S2212 + 10U), memory_order_relaxed);
        run_3 = _S2213 != 0U;
    }
    else
    {
        run_3 = false;
    }
    uint _S2214 = a_counters_1(&kernelContext_262);
    atomic_store_explicit((&kernelContext_262)->atom_0+(_S2214 + 10U), 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_262)->atom_0+(_S2214 + 7U), 0U, memory_order_relaxed);
    uint _S2215;
    if(run_3)
    {
        uint _S2216 = groups_of_0((&kernelContext_262)->params_0->chunk_count_0, 64U);
        _S2215 = _S2216;
    }
    else
    {
        _S2215 = 0U;
    }
    set_args_0(14U, _S2215, &kernelContext_262);
    if(run_3)
    {
        uint _S2217 = groups_of_0((&kernelContext_262)->params_0->chunk_count_0, 1024U);
        _S2215 = _S2217;
    }
    else
    {
        _S2215 = 0U;
    }
    set_args_0(15U, _S2215, &kernelContext_262);
    int _S2218;
    if(run_3)
    {
        _S2218 = int(1);
    }
    else
    {
        _S2218 = int(0);
    }
    set_args_0(16U, uint(_S2218), &kernelContext_262);
    return;
}

void write_body_0(uint slot_9, float3 pos_1, float inv_mass_15, const Quat_0 thread* orientation_0, float3 inv_inertia_1, uint flags_3, float3 v_23, float3 w_16, KernelContext_0 thread* kernelContext_263)
{
    uint region_10 = 0U;
    for(;;)
    {
        if(region_10 < 2U)
        {
        }
        else
        {
            break;
        }
        uint b_68 = 7U * (slot_9 + region_10 * kernelContext_263->params_0->max_bodies_0);
        *(kernelContext_263->bodies_0+b_68) = packed_float4(float4(pos_1, inv_mass_15)) ;
        packed_float4 device* _S2219 = kernelContext_263->bodies_0+(b_68 + 1U);
        float4 _S2220 = quat_vec_0(orientation_0);
        *_S2219 = packed_float4(_S2220) ;
        *(kernelContext_263->bodies_0+(b_68 + 2U)) = packed_float4(float4(inv_inertia_1, (as_type<float>((flags_3))))) ;
        *(kernelContext_263->bodies_0+(b_68 + 3U)) = packed_float4(float4(v_23, 0.0f)) ;
        packed_float4 device* _S2221 = kernelContext_263->bodies_0+(b_68 + 4U);
        uint _S2222 = frame_step_0(kernelContext_263);
        *_S2221 = packed_float4(float4(w_16, (as_type<float>((_S2222))))) ;
        *(kernelContext_263->bodies_0+(b_68 + 5U)) = packed_float4(float4(0.0f) ) ;
        *(kernelContext_263->bodies_0+(b_68 + 6U)) = packed_float4(float4(0.0f, 0.0f, 0.0f, 1.0f)) ;
        region_10 = region_10 + 1U;
    }
    return;
}

float3 crush_particle_spot_0(uint k_90, uint i_33)
{
    uint h_9 = (k_90 * 2654435761U) ^ (i_33 * 2246822519U);
    uint h_10 = (h_9 ^ (h_9 >> 15U)) * 739982445U;
    uint h_11 = (h_10 ^ (h_10 >> 12U)) * 695872825U;
    uint h_12 = h_11 ^ (h_11 >> 15U);
    return float3(float(h_12 & 1023U), float((h_12 >> 10U) & 1023U), float((h_12 * 2654435761U + 2135587861U) & 1023U)) / float3(511.5f)  - float3(1.0f) ;
}

[[kernel]] void fr_crush_apply(uint3 id_95 [[thread_position_in_grid]], FractureParams_0 constant* params_102 [[buffer(0)]], atomic<uint> device* atom_102 [[buffer(5)]], uint device* work_102 [[buffer(4)]], uint device* sort_102 [[buffer(11)]], packed_float4 device* loads_102 [[buffer(12)]], packed_float4 device* frames_102 [[buffer(6)]], packed_float4 device* bodies_102 [[buffer(7)]], packed_float4 device* chunks_102 [[buffer(1)]], Record_natural_0 device* manifolds_102 [[buffer(10)]], packed_uint4 device* bonds_103 [[buffer(2)]], uint device* args_102 [[buffer(13)]], uint device* info_102 [[buffer(15)]], ScanParams_0 constant* scan_102 [[buffer(14)]], packed_float4 device* parts_102 [[buffer(3)]], packed_float4 device* colliders_102 [[buffer(8)]], packed_uint4 device* collider_info_102 [[buffer(9)]], packed_float4 device* view_chunks_102 [[buffer(17)]], ViewParams_0 constant* view_102 [[buffer(16)]], packed_float4 device* objects_102 [[buffer(18)]], uint device* shot_bodies_102 [[buffer(20)]], float device* lines_102 [[buffer(19)]], packed_float4 device* geometry_102 [[buffer(21)]], packed_float4 device* shots_102 [[buffer(22)]], packed_float4 device* lp_102 [[buffer(24)]], packed_float4 device* ext_105 [[buffer(23)]], packed_float4 device* engine_contacts_102 [[buffer(25)]], CrushParams_0 constant* crush_102 [[buffer(28)]], packed_float4 device* crush_rw_102 [[buffer(27)]], packed_float4 device* crush_tab_102 [[buffer(26)]], packed_float4 device* sw_102 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_264;
    (&kernelContext_264)->params_0 = params_102;
    (&kernelContext_264)->atom_0 = atom_102;
    (&kernelContext_264)->work_0 = work_102;
    (&kernelContext_264)->sort_0 = sort_102;
    (&kernelContext_264)->loads_0 = loads_102;
    (&kernelContext_264)->frames_0 = frames_102;
    (&kernelContext_264)->bodies_0 = bodies_102;
    (&kernelContext_264)->chunks_0 = chunks_102;
    (&kernelContext_264)->manifolds_0 = manifolds_102;
    (&kernelContext_264)->bonds_0 = bonds_103;
    (&kernelContext_264)->args_0 = args_102;
    (&kernelContext_264)->info_0 = info_102;
    (&kernelContext_264)->scan_0 = scan_102;
    (&kernelContext_264)->parts_0 = parts_102;
    (&kernelContext_264)->colliders_0 = colliders_102;
    (&kernelContext_264)->collider_info_0 = collider_info_102;
    (&kernelContext_264)->view_chunks_0 = view_chunks_102;
    (&kernelContext_264)->view_0 = view_102;
    (&kernelContext_264)->objects_0 = objects_102;
    (&kernelContext_264)->shot_bodies_0 = shot_bodies_102;
    (&kernelContext_264)->lines_0 = lines_102;
    (&kernelContext_264)->geometry_0 = geometry_102;
    (&kernelContext_264)->shots_0 = shots_102;
    (&kernelContext_264)->lp_0 = lp_102;
    (&kernelContext_264)->ext_0 = ext_105;
    (&kernelContext_264)->engine_contacts_0 = engine_contacts_102;
    (&kernelContext_264)->crush_0 = crush_102;
    (&kernelContext_264)->crush_rw_0 = crush_rw_102;
    (&kernelContext_264)->crush_tab_0 = crush_tab_102;
    (&kernelContext_264)->sw_0 = sw_102;
    threadgroup array<uint, int(1024)> g_scan_102;
    (&kernelContext_264)->g_scan_0 = &g_scan_102;
    threadgroup array<float, int(64)> g_il_best_102;
    (&kernelContext_264)->g_il_best_0 = &g_il_best_102;
    threadgroup array<float, int(256)> g_gi_x_102;
    (&kernelContext_264)->g_gi_x_0 = &g_gi_x_102;
    threadgroup array<float, int(256)> g_gi_m_102;
    (&kernelContext_264)->g_gi_m_0 = &g_gi_m_102;
    threadgroup array<uint, int(1280)> g_gi_lo_102;
    (&kernelContext_264)->g_gi_lo_0 = &g_gi_lo_102;
    threadgroup array<uint, int(1280)> g_gi_hi_102;
    (&kernelContext_264)->g_gi_hi_0 = &g_gi_hi_102;
    uint k_91 = id_95.x;
    bool _S2223;
    if(k_91 >= (params_102->chunk_count_0))
    {
        _S2223 = true;
    }
    else
    {
        _S2223 = ((&kernelContext_264)->crush_0->enabled_0) == 0U;
    }
    if(_S2223)
    {
        return;
    }
    float4 _S2224 = float4(*((&kernelContext_264)->crush_rw_0+k_91)) ;
    uint flags_4 = (as_type<uint>((_S2224.w)));
    if((flags_4 & 2U) == 0U)
    {
        return;
    }
    *((&kernelContext_264)->crush_rw_0+k_91) = packed_float4(float4(_S2224.xyz, (as_type<float>((flags_4 & 4294967293U))))) ;
    uint _S2225 = body_of_0(k_91, &kernelContext_264);
    uint bw_1 = 7U * _S2225;
    float4 _S2226 = float4(*((&kernelContext_264)->bodies_0+bw_1)) ;
    Quat_0 orientation_1 = quat_of_0(float4(*((&kernelContext_264)->bodies_0+(bw_1 + 1U))) );
    float3 v_24 = (float4(*((&kernelContext_264)->bodies_0+(bw_1 + 3U))) ).xyz;
    float3 w_17 = (float4(*((&kernelContext_264)->bodies_0+(bw_1 + 4U))) ).xyz;
    uint _S2227 = 4U * k_91;
    float mass_1 = (float4(*((&kernelContext_264)->chunks_0+_S2227)) ).w;
    float volume_1 = (float4(*((&kernelContext_264)->crush_tab_0+(2U * k_91 + 1U))) ).y;
    uint _S2228 = w_rank_0(&kernelContext_264);
    uint device* _S2229 = (&kernelContext_264)->work_0+(_S2228 + k_91);
    uint scanned_0 = *_S2229;
    uint rank_0 = *_S2229 / 1048576U;
    uint _S2230 = crush_pieces_0(k_91, &kernelContext_264);
    if(rank_0 >= ((&kernelContext_264)->crush_0->max_events_0))
    {
        uint _S2231 = a_counters_1(&kernelContext_264);
        uint _S2232 = atomic_fetch_or_explicit((&kernelContext_264)->atom_0+(_S2231 + 3U), 32U, memory_order_relaxed);
    }
    float3 _S2233 = float3(0.0f) ;
    if(((&kernelContext_264)->crush_0->mode_1) == 1U)
    {
        _S2223 = ((&kernelContext_264)->crush_0->fragments_0) > 0U;
    }
    else
    {
        _S2223 = false;
    }
    uint first_6;
    uint n_10;
    uint i_34;
    float3 half_3;
    if(_S2223)
    {
        uint _S2234 = a_counters_1(&kernelContext_264);
        uint _S2235 = atomic_load_explicit((&kernelContext_264)->atom_0+(_S2234 + 8U), memory_order_relaxed);
        uint base_8 = _S2235 + (scanned_0 & 1048575U);
        if((base_8 + (&kernelContext_264)->crush_0->fragments_0) > ((&kernelContext_264)->crush_0->pool_size_0))
        {
            uint _S2236 = atomic_fetch_or_explicit((&kernelContext_264)->atom_0+(_S2234 + 3U), 16U, memory_order_relaxed);
            first_6 = 4294967295U;
        }
        else
        {
            first_6 = base_8;
        }
        thread Quat_0 q_41;
        thread float3 origin_14;
        structure_pose_0(_S2225, bw_1, &q_41, &origin_14, &kernelContext_264);
        float3 _S2237 = (float4(*((&kernelContext_264)->chunks_0+_S2227)) ).xyz;
        thread Quat_0 _S2238 = q_41;
        float3 _S2239 = rotate_0(&_S2238, _S2237);
        float3 _S2240 = origin_14 + _S2239;
        uint _S2241 = 3U * k_91;
        Quat_0 _S2242 = quat_of_0(float4(*((&kernelContext_264)->geometry_0+(_S2241 + 2U))) );
        thread Quat_0 _S2243 = q_41;
        thread Quat_0 _S2244 = _S2242;
        Quat_0 _S2245 = quat_mul_0(&_S2243, &_S2244);
        thread Quat_0 _S2246 = _S2245;
        Quat_0 _S2247 = normalized_0(&_S2246);
        float3 h_13 = (float4(*((&kernelContext_264)->geometry_0+(_S2241 + 1U))) ).xyz;
        thread uint3 g_2 = uint3(int3(int(1)) );
        thread float3 cell_0 = h_13;
        n_10 = (&kernelContext_264)->crush_0->fragments_0;
        for(;;)
        {
            if(n_10 > 1U)
            {
            }
            else
            {
                break;
            }
            if((cell_0.x) >= (cell_0.y))
            {
                _S2223 = (cell_0.x) >= (cell_0.z);
            }
            else
            {
                _S2223 = false;
            }
            if(_S2223)
            {
                i_34 = 0U;
            }
            else
            {
                if((cell_0.y) >= (cell_0.z))
                {
                    i_34 = 1U;
                }
                else
                {
                    i_34 = 2U;
                }
            }
            g_2[i_34] = g_2[i_34] * 2U;
            cell_0[i_34] = cell_0[i_34] * 0.5f;
            n_10 = n_10 >> 1U;
        }
        float box_volume_0 = 8.0f * h_13.x * h_13.y * h_13.z;
        float shrink_0;
        if(box_volume_0 > 0.0f)
        {
            shrink_0 = min(0.94999998807907104f, pow(volume_1 / box_volume_0, 0.3333333432674408f));
        }
        else
        {
            shrink_0 = 0.94999998807907104f;
        }
        float3 half_4 = cell_0 * float3(shrink_0) ;
        float mf_0 = mass_1 / float((&kernelContext_264)->crush_0->fragments_0);
        float _S2248 = half_4.y;
        float _S2249 = _S2248 * _S2248;
        float _S2250 = half_4.z;
        float _S2251 = _S2250 * _S2250;
        float _S2252 = half_4.x;
        float _S2253 = _S2252 * _S2252;
        float3 inertia_2 = float3((mf_0 / 3.0f))  * float3(_S2249 + _S2251, _S2253 + _S2251, _S2253 + _S2249);
        float3 _S2254 = float3(1.0f / inertia_2.x, 1.0f / inertia_2.y, 1.0f / inertia_2.z);
        thread Quat_0 _S2255 = _S2247;
        Quat_0 _S2256 = rot_to_rubble_0(&_S2255);
        float _S2257 = (float4(*((&kernelContext_264)->chunks_0+(_S2227 + 3U))) ).x;
        float _S2258 = min(_S2252, min(_S2248, _S2250));
        i_34 = 0U;
        for(;;)
        {
            if(i_34 < ((&kernelContext_264)->crush_0->fragments_0))
            {
                _S2223 = first_6 != 4294967295U;
            }
            else
            {
                _S2223 = false;
            }
            if(_S2223)
            {
            }
            else
            {
                break;
            }
            uint _S2259 = i_34 % g_2.x;
            uint _S2260 = i_34 / g_2.x;
            uint _S2261 = _S2260 % g_2.y;
            uint _S2262 = i_34 / (g_2.x * g_2.y);
            float3 offset_0 = - h_13 + cell_0 * (float3(2.0f)  * float3(uint3(_S2259, _S2261, _S2262)) + float3(1.0f) );
            thread Quat_0 _S2263 = _S2247;
            float3 _S2264 = rotate_0(&_S2263, offset_0);
            float3 x_12 = to_rubble_0(_S2240 + _S2264);
            float4 _S2265 = float4(*((&kernelContext_264)->crush_tab_0+((&kernelContext_264)->crush_0->t_pool_0 + first_6 + i_34))) ;
            uint fs_0 = (as_type<uint>((_S2265.x)));
            uint fc_3 = (as_type<uint>((_S2265.y)));
            float _S2266 = 1.0f / mf_0;
            float3 _S2267 = v_24 + cross(w_17, x_12 - _S2226.xyz);
            thread Quat_0 _S2268 = _S2256;
            write_body_0(fs_0, x_12, _S2266, &_S2268, _S2254, 9U, _S2267, w_17, &kernelContext_264);
            uint _S2269 = 4U * fc_3;
            uint _S2270 = _S2269 + 1U;
            *((&kernelContext_264)->colliders_0+_S2270) = packed_float4(float4(0.0f, 0.0f, 0.0f, (float4(*((&kernelContext_264)->colliders_0+_S2270)) ).w)) ;
            *((&kernelContext_264)->colliders_0+(_S2269 + 2U)) = packed_float4(float4(0.0f, 0.0f, 0.0f, 1.0f)) ;
            *((&kernelContext_264)->colliders_0+(_S2269 + 3U)) = packed_float4(float4(half_4, length(half_4))) ;
            uint _S2271 = 2U * fc_3;
            *((&kernelContext_264)->collider_info_0+_S2271) = packed_uint4(uint4(4294967295U, fs_0, 2U, (uint4(*((&kernelContext_264)->collider_info_0+_S2271)) ).w)) ;
            *((&kernelContext_264)->collider_info_0+(_S2271 + 1U)) = packed_uint4(uint4((as_type<uint>((mf_0))), (as_type<uint>((_S2257))), (as_type<uint>((_S2258))), 0U)) ;
            i_34 = i_34 + 1U;
        }
        half_3 = half_4;
    }
    else
    {
        first_6 = 4294967295U;
        half_3 = _S2233;
    }
    if(((&kernelContext_264)->crush_0->mode_1) == 2U)
    {
        _S2223 = _S2230 > 0U;
    }
    else
    {
        _S2223 = false;
    }
    if(_S2223)
    {
        uint _S2272 = a_counters_1(&kernelContext_264);
        uint _S2273 = atomic_load_explicit((&kernelContext_264)->atom_0+(_S2272 + 8U), memory_order_relaxed);
        uint base_9 = _S2273 + (scanned_0 & 1048575U);
        if((base_9 + _S2230) > ((&kernelContext_264)->crush_0->pool_size_0))
        {
            uint _S2274 = atomic_fetch_or_explicit((&kernelContext_264)->atom_0+(_S2272 + 3U), 16U, memory_order_relaxed);
        }
        else
        {
            first_6 = base_9;
        }
        thread Quat_0 q_42;
        thread float3 origin_15;
        structure_pose_0(_S2225, bw_1, &q_42, &origin_15, &kernelContext_264);
        float3 _S2275 = (float4(*((&kernelContext_264)->chunks_0+_S2227)) ).xyz;
        thread Quat_0 _S2276 = q_42;
        float3 _S2277 = rotate_0(&_S2276, _S2275);
        float3 _S2278 = origin_15 + _S2277;
        uint _S2279 = 3U * k_91;
        Quat_0 _S2280 = quat_of_0(float4(*((&kernelContext_264)->geometry_0+(_S2279 + 2U))) );
        thread Quat_0 _S2281 = q_42;
        thread Quat_0 _S2282 = _S2280;
        Quat_0 _S2283 = quat_mul_0(&_S2281, &_S2282);
        thread Quat_0 _S2284 = _S2283;
        Quat_0 _S2285 = normalized_0(&_S2284);
        float3 h_14 = (float4(*((&kernelContext_264)->geometry_0+(_S2279 + 1U))) ).xyz;
        float _S2286 = float(_S2230);
        float _S2287 = max(pow(0.75f * volume_1 / (3.14159274101257324f * _S2286), 0.3333333432674408f), 0.0020000000949949f);
        float3 _S2288 = float3(_S2287, _S2287, _S2287);
        float _S2289 = mass_1 / _S2286;
        float _S2290 = (float4(*((&kernelContext_264)->chunks_0+(_S2227 + 3U))) ).x;
        float3 _S2291 = max(h_14 - float3(_S2287) , float3(0.25f)  * h_14);
        i_34 = 0U;
        float3 mean_4 = _S2233;
        for(;;)
        {
            if(i_34 < _S2230)
            {
            }
            else
            {
                break;
            }
            float3 mean_5 = mean_4 + crush_particle_spot_0(k_91, i_34);
            i_34 = i_34 + 1U;
            mean_4 = mean_5;
        }
        float3 mean_6 = mean_4 / float3(_S2286) ;
        i_34 = 0U;
        for(;;)
        {
            if(i_34 < _S2230)
            {
                _S2223 = first_6 != 4294967295U;
            }
            else
            {
                _S2223 = false;
            }
            if(_S2223)
            {
            }
            else
            {
                break;
            }
            float3 _S2292 = _S2291 * (crush_particle_spot_0(k_91, i_34) - mean_6);
            thread Quat_0 _S2293 = _S2285;
            float3 _S2294 = rotate_0(&_S2293, _S2292);
            float3 x_13 = to_rubble_0(_S2278 + _S2294);
            float4 _S2295 = float4(*((&kernelContext_264)->crush_tab_0+((&kernelContext_264)->crush_0->t_pool_0 + first_6 + i_34))) ;
            uint fs_1 = (as_type<uint>((_S2295.x)));
            uint fc_4 = (as_type<uint>((_S2295.y)));
            float _S2296 = 1.0f / _S2289;
            float4 _S2297 = float4(0.0f, 0.0f, 0.0f, 1.0f);
            Quat_0 _S2298 = quat_of_0(_S2297);
            if(((&kernelContext_264)->crush_0->particle_ccd_0) != 0U)
            {
                n_10 = 33024U;
            }
            else
            {
                n_10 = 0U;
            }
            uint _S2299 = 9U | n_10;
            float3 _S2300 = v_24 + cross(w_17, x_13 - _S2226.xyz);
            thread Quat_0 _S2301 = _S2298;
            write_body_0(fs_1, x_13, _S2296, &_S2301, _S2233, _S2299, _S2300, _S2233, &kernelContext_264);
            uint _S2302 = 4U * fc_4;
            uint _S2303 = _S2302 + 1U;
            *((&kernelContext_264)->colliders_0+_S2303) = packed_float4(float4(0.0f, 0.0f, 0.0f, (float4(*((&kernelContext_264)->colliders_0+_S2303)) ).w)) ;
            *((&kernelContext_264)->colliders_0+(_S2302 + 2U)) = packed_float4(_S2297) ;
            *((&kernelContext_264)->colliders_0+(_S2302 + 3U)) = packed_float4(float4(_S2287, 0.0f, 0.0f, _S2287)) ;
            uint _S2304 = 2U * fc_4;
            *((&kernelContext_264)->collider_info_0+_S2304) = packed_uint4(uint4(4294967295U, fs_1, 2U, (uint4(*((&kernelContext_264)->collider_info_0+_S2304)) ).w)) ;
            *((&kernelContext_264)->collider_info_0+(_S2304 + 1U)) = packed_uint4(uint4((as_type<uint>((_S2289))), (as_type<uint>((_S2290))), (as_type<uint>((_S2287))), 0U)) ;
            i_34 = i_34 + 1U;
        }
        half_3 = _S2288;
    }
    if(rank_0 < ((&kernelContext_264)->crush_0->max_events_0))
    {
        uint ev_0 = (&kernelContext_264)->crush_0->r_events_0 + 6U * rank_0;
        *((&kernelContext_264)->crush_rw_0+ev_0) = packed_float4(float4((as_type<float>((k_91))), (as_type<float>((first_6))), (as_type<float>((flags_4 >> 4U))), _S2224.x)) ;
        *((&kernelContext_264)->crush_rw_0+(ev_0 + 1U)) = packed_float4(float4(_S2226.xyz, mass_1)) ;
        packed_float4 device* _S2305 = (&kernelContext_264)->crush_rw_0+(ev_0 + 2U);
        thread Quat_0 _S2306 = orientation_1;
        float4 _S2307 = quat_vec_0(&_S2306);
        *_S2305 = packed_float4(_S2307) ;
        *((&kernelContext_264)->crush_rw_0+(ev_0 + 3U)) = packed_float4(float4(v_24, _S2224.y)) ;
        *((&kernelContext_264)->crush_rw_0+(ev_0 + 4U)) = packed_float4(float4(w_17, _S2224.z)) ;
        *((&kernelContext_264)->crush_rw_0+(ev_0 + 5U)) = packed_float4(float4(half_3, volume_1)) ;
    }
    float3 park_0 = float3(float(_S2225 % 1024U) * (&kernelContext_264)->crush_0->park_step_0, (&kernelContext_264)->crush_0->park_y_0, float(_S2225 / 1024U) * (&kernelContext_264)->crush_0->park_step_0);
    thread Quat_0 _S2308 = orientation_1;
    write_body_0(_S2225, park_0, 0.0f, &_S2308, _S2233, 0U, _S2233, _S2233, &kernelContext_264);
    return;
}

[[kernel]] void fr_crush_end(uint3 id_96 [[thread_position_in_grid]], FractureParams_0 constant* params_103 [[buffer(0)]], atomic<uint> device* atom_103 [[buffer(5)]], uint device* work_103 [[buffer(4)]], uint device* sort_103 [[buffer(11)]], packed_float4 device* loads_103 [[buffer(12)]], packed_float4 device* frames_103 [[buffer(6)]], packed_float4 device* bodies_103 [[buffer(7)]], packed_float4 device* chunks_103 [[buffer(1)]], Record_natural_0 device* manifolds_103 [[buffer(10)]], packed_uint4 device* bonds_104 [[buffer(2)]], uint device* args_103 [[buffer(13)]], uint device* info_103 [[buffer(15)]], ScanParams_0 constant* scan_103 [[buffer(14)]], packed_float4 device* parts_103 [[buffer(3)]], packed_float4 device* colliders_103 [[buffer(8)]], packed_uint4 device* collider_info_103 [[buffer(9)]], packed_float4 device* view_chunks_103 [[buffer(17)]], ViewParams_0 constant* view_103 [[buffer(16)]], packed_float4 device* objects_103 [[buffer(18)]], uint device* shot_bodies_103 [[buffer(20)]], float device* lines_103 [[buffer(19)]], packed_float4 device* geometry_103 [[buffer(21)]], packed_float4 device* shots_103 [[buffer(22)]], packed_float4 device* lp_103 [[buffer(24)]], packed_float4 device* ext_106 [[buffer(23)]], packed_float4 device* engine_contacts_103 [[buffer(25)]], CrushParams_0 constant* crush_103 [[buffer(28)]], packed_float4 device* crush_rw_103 [[buffer(27)]], packed_float4 device* crush_tab_103 [[buffer(26)]], packed_float4 device* sw_103 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_265;
    (&kernelContext_265)->params_0 = params_103;
    (&kernelContext_265)->atom_0 = atom_103;
    (&kernelContext_265)->work_0 = work_103;
    (&kernelContext_265)->sort_0 = sort_103;
    (&kernelContext_265)->loads_0 = loads_103;
    (&kernelContext_265)->frames_0 = frames_103;
    (&kernelContext_265)->bodies_0 = bodies_103;
    (&kernelContext_265)->chunks_0 = chunks_103;
    (&kernelContext_265)->manifolds_0 = manifolds_103;
    (&kernelContext_265)->bonds_0 = bonds_104;
    (&kernelContext_265)->args_0 = args_103;
    (&kernelContext_265)->info_0 = info_103;
    (&kernelContext_265)->scan_0 = scan_103;
    (&kernelContext_265)->parts_0 = parts_103;
    (&kernelContext_265)->colliders_0 = colliders_103;
    (&kernelContext_265)->collider_info_0 = collider_info_103;
    (&kernelContext_265)->view_chunks_0 = view_chunks_103;
    (&kernelContext_265)->view_0 = view_103;
    (&kernelContext_265)->objects_0 = objects_103;
    (&kernelContext_265)->shot_bodies_0 = shot_bodies_103;
    (&kernelContext_265)->lines_0 = lines_103;
    (&kernelContext_265)->geometry_0 = geometry_103;
    (&kernelContext_265)->shots_0 = shots_103;
    (&kernelContext_265)->lp_0 = lp_103;
    (&kernelContext_265)->ext_0 = ext_106;
    (&kernelContext_265)->engine_contacts_0 = engine_contacts_103;
    (&kernelContext_265)->crush_0 = crush_103;
    (&kernelContext_265)->crush_rw_0 = crush_rw_103;
    (&kernelContext_265)->crush_tab_0 = crush_tab_103;
    (&kernelContext_265)->sw_0 = sw_103;
    threadgroup array<uint, int(1024)> g_scan_103;
    (&kernelContext_265)->g_scan_0 = &g_scan_103;
    threadgroup array<float, int(64)> g_il_best_103;
    (&kernelContext_265)->g_il_best_0 = &g_il_best_103;
    threadgroup array<float, int(256)> g_gi_x_103;
    (&kernelContext_265)->g_gi_x_0 = &g_gi_x_103;
    threadgroup array<float, int(256)> g_gi_m_103;
    (&kernelContext_265)->g_gi_m_0 = &g_gi_m_103;
    threadgroup array<uint, int(1280)> g_gi_lo_103;
    (&kernelContext_265)->g_gi_lo_0 = &g_gi_lo_103;
    threadgroup array<uint, int(1280)> g_gi_hi_103;
    (&kernelContext_265)->g_gi_hi_0 = &g_gi_hi_103;
    uint blocks_2 = (params_103->chunk_count_0 + 1023U) / 1024U;
    uint _S2309 = scan_new_blocks_0(&kernelContext_265);
    uint device* _S2310 = (&kernelContext_265)->work_0+(_S2309 + blocks_2);
    uint total_3 = *_S2310;
    uint events_0 = *_S2310 / 1048576U;
    uint _S2311 = a_counters_1(&kernelContext_265);
    atomic_store_explicit((&kernelContext_265)->atom_0+(_S2311 + 7U), events_0, memory_order_relaxed);
    uint _S2312 = atomic_fetch_add_explicit((&kernelContext_265)->atom_0+(_S2311 + 9U), events_0, memory_order_relaxed);
    uint _S2313 = atomic_fetch_add_explicit((&kernelContext_265)->atom_0+(_S2311 + 8U), total_3 & 1048575U, memory_order_relaxed);
    return;
}

uint h_base_0(KernelContext_0 thread* kernelContext_266)
{
    uint _S2314 = a_cover_0(kernelContext_266);
    return _S2314 + 128U * kernelContext_266->params_0->body_count_0;
}

uint h_base_1(KernelContext_0 thread* kernelContext_267)
{
    uint _S2315 = a_cover_0(kernelContext_267);
    return _S2315 + 128U * kernelContext_267->params_0->body_count_0;
}

uint h_removed_0(KernelContext_0 thread* kernelContext_268)
{
    uint _S2316 = h_base_1(kernelContext_268);
    return _S2316 + 12U;
}

uint h_dirty_0(KernelContext_0 thread* kernelContext_269)
{
    uint _S2317 = h_removed_0(kernelContext_269);
    return _S2317 + kernelContext_269->params_0->chunk_count_0;
}

[[kernel]] void fr_host_dirty(uint3 id_97 [[thread_position_in_grid]], FractureParams_0 constant* params_104 [[buffer(0)]], atomic<uint> device* atom_104 [[buffer(5)]], uint device* work_104 [[buffer(4)]], uint device* sort_104 [[buffer(11)]], packed_float4 device* loads_104 [[buffer(12)]], packed_float4 device* frames_104 [[buffer(6)]], packed_float4 device* bodies_104 [[buffer(7)]], packed_float4 device* chunks_104 [[buffer(1)]], Record_natural_0 device* manifolds_104 [[buffer(10)]], packed_uint4 device* bonds_105 [[buffer(2)]], uint device* args_104 [[buffer(13)]], uint device* info_104 [[buffer(15)]], ScanParams_0 constant* scan_104 [[buffer(14)]], packed_float4 device* parts_104 [[buffer(3)]], packed_float4 device* colliders_104 [[buffer(8)]], packed_uint4 device* collider_info_104 [[buffer(9)]], packed_float4 device* view_chunks_104 [[buffer(17)]], ViewParams_0 constant* view_104 [[buffer(16)]], packed_float4 device* objects_104 [[buffer(18)]], uint device* shot_bodies_104 [[buffer(20)]], float device* lines_104 [[buffer(19)]], packed_float4 device* geometry_104 [[buffer(21)]], packed_float4 device* shots_104 [[buffer(22)]], packed_float4 device* lp_104 [[buffer(24)]], packed_float4 device* ext_107 [[buffer(23)]], packed_float4 device* engine_contacts_104 [[buffer(25)]], CrushParams_0 constant* crush_104 [[buffer(28)]], packed_float4 device* crush_rw_104 [[buffer(27)]], packed_float4 device* crush_tab_104 [[buffer(26)]], packed_float4 device* sw_104 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_270;
    (&kernelContext_270)->params_0 = params_104;
    (&kernelContext_270)->atom_0 = atom_104;
    (&kernelContext_270)->work_0 = work_104;
    (&kernelContext_270)->sort_0 = sort_104;
    (&kernelContext_270)->loads_0 = loads_104;
    (&kernelContext_270)->frames_0 = frames_104;
    (&kernelContext_270)->bodies_0 = bodies_104;
    (&kernelContext_270)->chunks_0 = chunks_104;
    (&kernelContext_270)->manifolds_0 = manifolds_104;
    (&kernelContext_270)->bonds_0 = bonds_105;
    (&kernelContext_270)->args_0 = args_104;
    (&kernelContext_270)->info_0 = info_104;
    (&kernelContext_270)->scan_0 = scan_104;
    (&kernelContext_270)->parts_0 = parts_104;
    (&kernelContext_270)->colliders_0 = colliders_104;
    (&kernelContext_270)->collider_info_0 = collider_info_104;
    (&kernelContext_270)->view_chunks_0 = view_chunks_104;
    (&kernelContext_270)->view_0 = view_104;
    (&kernelContext_270)->objects_0 = objects_104;
    (&kernelContext_270)->shot_bodies_0 = shot_bodies_104;
    (&kernelContext_270)->lines_0 = lines_104;
    (&kernelContext_270)->geometry_0 = geometry_104;
    (&kernelContext_270)->shots_0 = shots_104;
    (&kernelContext_270)->lp_0 = lp_104;
    (&kernelContext_270)->ext_0 = ext_107;
    (&kernelContext_270)->engine_contacts_0 = engine_contacts_104;
    (&kernelContext_270)->crush_0 = crush_104;
    (&kernelContext_270)->crush_rw_0 = crush_rw_104;
    (&kernelContext_270)->crush_tab_0 = crush_tab_104;
    (&kernelContext_270)->sw_0 = sw_104;
    threadgroup array<uint, int(1024)> g_scan_104;
    (&kernelContext_270)->g_scan_0 = &g_scan_104;
    threadgroup array<float, int(64)> g_il_best_104;
    (&kernelContext_270)->g_il_best_0 = &g_il_best_104;
    threadgroup array<float, int(256)> g_gi_x_104;
    (&kernelContext_270)->g_gi_x_0 = &g_gi_x_104;
    threadgroup array<float, int(256)> g_gi_m_104;
    (&kernelContext_270)->g_gi_m_0 = &g_gi_m_104;
    threadgroup array<uint, int(1280)> g_gi_lo_104;
    (&kernelContext_270)->g_gi_lo_0 = &g_gi_lo_104;
    threadgroup array<uint, int(1280)> g_gi_hi_104;
    (&kernelContext_270)->g_gi_hi_0 = &g_gi_hi_104;
    uint i_35 = id_97.x;
    uint _S2318 = h_base_0(&kernelContext_270);
    uint _S2319 = atomic_load_explicit((&kernelContext_270)->atom_0+(_S2318 + 1U), memory_order_relaxed);
    if(i_35 >= _S2319)
    {
        return;
    }
    uint _S2320 = h_dirty_0(&kernelContext_270);
    uint c_32 = atomic_load_explicit((&kernelContext_270)->atom_0+(_S2320 + i_35), memory_order_relaxed);
    bool _S2321 = live_0(c_32, &kernelContext_270);
    if(!_S2321)
    {
        return;
    }
    uint _S2322 = a_dirty_0(&kernelContext_270);
    uint _S2323 = body_of_0(c_32, &kernelContext_270);
    uint _S2324 = atomic_fetch_or_explicit((&kernelContext_270)->atom_0+(_S2322 + _S2323), 1U, memory_order_relaxed);
    uint _S2325 = a_counters_1(&kernelContext_270);
    uint _S2326 = atomic_fetch_add_explicit((&kernelContext_270)->atom_0+_S2325, 1U, memory_order_relaxed);
    return;
}

uint h_loads_0(KernelContext_0 thread* kernelContext_271)
{
    uint _S2327 = h_dirty_0(kernelContext_271);
    return _S2327 + kernelContext_271->params_0->chunk_count_0;
}

float h_float_0(uint at_30, KernelContext_0 thread* kernelContext_272)
{
    uint _S2328 = atomic_load_explicit(kernelContext_272->atom_0+at_30, memory_order_relaxed);
    return (as_type<float>((_S2328)));
}

float h_float_1(uint at_31, KernelContext_0 thread* kernelContext_273)
{
    uint _S2329 = atomic_load_explicit(kernelContext_273->atom_0+at_31, memory_order_relaxed);
    return (as_type<float>((_S2329)));
}

float3 h_load_0(uint at_32, KernelContext_0 thread* kernelContext_274)
{
    float _S2330 = h_float_1(at_32, kernelContext_274);
    float _S2331 = h_float_1(at_32 + 1U, kernelContext_274);
    float _S2332 = h_float_1(at_32 + 2U, kernelContext_274);
    return float3(_S2330, _S2331, _S2332);
}

[[kernel]] void fr_host_loads(uint3 id_98 [[thread_position_in_grid]], FractureParams_0 constant* params_105 [[buffer(0)]], atomic<uint> device* atom_105 [[buffer(5)]], uint device* work_105 [[buffer(4)]], uint device* sort_105 [[buffer(11)]], packed_float4 device* loads_105 [[buffer(12)]], packed_float4 device* frames_105 [[buffer(6)]], packed_float4 device* bodies_105 [[buffer(7)]], packed_float4 device* chunks_105 [[buffer(1)]], Record_natural_0 device* manifolds_105 [[buffer(10)]], packed_uint4 device* bonds_106 [[buffer(2)]], uint device* args_105 [[buffer(13)]], uint device* info_105 [[buffer(15)]], ScanParams_0 constant* scan_105 [[buffer(14)]], packed_float4 device* parts_105 [[buffer(3)]], packed_float4 device* colliders_105 [[buffer(8)]], packed_uint4 device* collider_info_105 [[buffer(9)]], packed_float4 device* view_chunks_105 [[buffer(17)]], ViewParams_0 constant* view_105 [[buffer(16)]], packed_float4 device* objects_105 [[buffer(18)]], uint device* shot_bodies_105 [[buffer(20)]], float device* lines_105 [[buffer(19)]], packed_float4 device* geometry_105 [[buffer(21)]], packed_float4 device* shots_105 [[buffer(22)]], packed_float4 device* lp_105 [[buffer(24)]], packed_float4 device* ext_108 [[buffer(23)]], packed_float4 device* engine_contacts_105 [[buffer(25)]], CrushParams_0 constant* crush_105 [[buffer(28)]], packed_float4 device* crush_rw_105 [[buffer(27)]], packed_float4 device* crush_tab_105 [[buffer(26)]], packed_float4 device* sw_105 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_275;
    (&kernelContext_275)->params_0 = params_105;
    (&kernelContext_275)->atom_0 = atom_105;
    (&kernelContext_275)->work_0 = work_105;
    (&kernelContext_275)->sort_0 = sort_105;
    (&kernelContext_275)->loads_0 = loads_105;
    (&kernelContext_275)->frames_0 = frames_105;
    (&kernelContext_275)->bodies_0 = bodies_105;
    (&kernelContext_275)->chunks_0 = chunks_105;
    (&kernelContext_275)->manifolds_0 = manifolds_105;
    (&kernelContext_275)->bonds_0 = bonds_106;
    (&kernelContext_275)->args_0 = args_105;
    (&kernelContext_275)->info_0 = info_105;
    (&kernelContext_275)->scan_0 = scan_105;
    (&kernelContext_275)->parts_0 = parts_105;
    (&kernelContext_275)->colliders_0 = colliders_105;
    (&kernelContext_275)->collider_info_0 = collider_info_105;
    (&kernelContext_275)->view_chunks_0 = view_chunks_105;
    (&kernelContext_275)->view_0 = view_105;
    (&kernelContext_275)->objects_0 = objects_105;
    (&kernelContext_275)->shot_bodies_0 = shot_bodies_105;
    (&kernelContext_275)->lines_0 = lines_105;
    (&kernelContext_275)->geometry_0 = geometry_105;
    (&kernelContext_275)->shots_0 = shots_105;
    (&kernelContext_275)->lp_0 = lp_105;
    (&kernelContext_275)->ext_0 = ext_108;
    (&kernelContext_275)->engine_contacts_0 = engine_contacts_105;
    (&kernelContext_275)->crush_0 = crush_105;
    (&kernelContext_275)->crush_rw_0 = crush_rw_105;
    (&kernelContext_275)->crush_tab_0 = crush_tab_105;
    (&kernelContext_275)->sw_0 = sw_105;
    threadgroup array<uint, int(1024)> g_scan_105;
    (&kernelContext_275)->g_scan_0 = &g_scan_105;
    threadgroup array<float, int(64)> g_il_best_105;
    (&kernelContext_275)->g_il_best_0 = &g_il_best_105;
    threadgroup array<float, int(256)> g_gi_x_105;
    (&kernelContext_275)->g_gi_x_0 = &g_gi_x_105;
    threadgroup array<float, int(256)> g_gi_m_105;
    (&kernelContext_275)->g_gi_m_0 = &g_gi_m_105;
    threadgroup array<uint, int(1280)> g_gi_lo_105;
    (&kernelContext_275)->g_gi_lo_0 = &g_gi_lo_105;
    threadgroup array<uint, int(1280)> g_gi_hi_105;
    (&kernelContext_275)->g_gi_hi_0 = &g_gi_hi_105;
    uint k_92 = id_98.x;
    bool _S2333 = live_0(k_92, &kernelContext_275);
    if(!_S2333)
    {
        return;
    }
    uint _S2334 = h_loads_0(&kernelContext_275);
    uint at_33 = _S2334 + 8U * k_92;
    float3 _S2335 = h_load_0(at_33, &kernelContext_275);
    float3 _S2336 = h_load_0(at_33 + 4U, &kernelContext_275);
    float3 _S2337 = float3(0.0f) ;
    bool _S2338;
    if(all(_S2335 == _S2337))
    {
        _S2338 = all(_S2336 == _S2337);
    }
    else
    {
        _S2338 = false;
    }
    if(_S2338)
    {
        return;
    }
    float3 total_4 = (float4(*((&kernelContext_275)->loads_0+k_92)) ).yzw + _S2335;
    bool lp_on_0 = ((&kernelContext_275)->params_0->load_model_0) == 1U;
    float4 lf_1;
    if(lp_on_0)
    {
        uint _S2339 = l_vec_0(&kernelContext_275);
        lf_1 = float4(*((&kernelContext_275)->loads_0+(_S2339 + 2U * k_92))) ;
    }
    else
    {
        lf_1 = float4(0.0f) ;
    }
    float4 lm_1;
    if(lp_on_0)
    {
        uint _S2340 = l_vec_0(&kernelContext_275);
        lm_1 = float4(*((&kernelContext_275)->loads_0+(_S2340 + 2U * k_92 + 1U))) ;
    }
    else
    {
        lm_1 = float4(0.0f) ;
    }
    *((&kernelContext_275)->loads_0+k_92) = packed_float4(float4(length(total_4), total_4)) ;
    if(lp_on_0)
    {
        uint _S2341 = l_vec_0(&kernelContext_275);
        uint _S2342 = _S2341 + 2U * k_92;
        *((&kernelContext_275)->loads_0+_S2342) = packed_float4(float4(lf_1.xyz + _S2335, lf_1.w)) ;
        *((&kernelContext_275)->loads_0+(_S2342 + 1U)) = packed_float4(float4(lm_1.xyz + _S2336, lm_1.w)) ;
    }
    return;
}

uint h_sums_0(KernelContext_0 thread* kernelContext_276)
{
    uint _S2343 = h_loads_0(kernelContext_276);
    return _S2343 + 8U * kernelContext_276->params_0->chunk_count_0;
}

uint h_cut_0(KernelContext_0 thread* kernelContext_277)
{
    uint _S2344 = h_sums_0(kernelContext_277);
    return _S2344 + 12U * kernelContext_277->params_0->body_count_0;
}

[[kernel]] void fr_host_cut(uint3 id_99 [[thread_position_in_grid]], FractureParams_0 constant* params_106 [[buffer(0)]], atomic<uint> device* atom_106 [[buffer(5)]], uint device* work_106 [[buffer(4)]], uint device* sort_106 [[buffer(11)]], packed_float4 device* loads_106 [[buffer(12)]], packed_float4 device* frames_106 [[buffer(6)]], packed_float4 device* bodies_106 [[buffer(7)]], packed_float4 device* chunks_106 [[buffer(1)]], Record_natural_0 device* manifolds_106 [[buffer(10)]], packed_uint4 device* bonds_107 [[buffer(2)]], uint device* args_106 [[buffer(13)]], uint device* info_106 [[buffer(15)]], ScanParams_0 constant* scan_106 [[buffer(14)]], packed_float4 device* parts_106 [[buffer(3)]], packed_float4 device* colliders_106 [[buffer(8)]], packed_uint4 device* collider_info_106 [[buffer(9)]], packed_float4 device* view_chunks_106 [[buffer(17)]], ViewParams_0 constant* view_106 [[buffer(16)]], packed_float4 device* objects_106 [[buffer(18)]], uint device* shot_bodies_106 [[buffer(20)]], float device* lines_106 [[buffer(19)]], packed_float4 device* geometry_106 [[buffer(21)]], packed_float4 device* shots_106 [[buffer(22)]], packed_float4 device* lp_106 [[buffer(24)]], packed_float4 device* ext_109 [[buffer(23)]], packed_float4 device* engine_contacts_106 [[buffer(25)]], CrushParams_0 constant* crush_106 [[buffer(28)]], packed_float4 device* crush_rw_106 [[buffer(27)]], packed_float4 device* crush_tab_106 [[buffer(26)]], packed_float4 device* sw_106 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_278;
    (&kernelContext_278)->params_0 = params_106;
    (&kernelContext_278)->atom_0 = atom_106;
    (&kernelContext_278)->work_0 = work_106;
    (&kernelContext_278)->sort_0 = sort_106;
    (&kernelContext_278)->loads_0 = loads_106;
    (&kernelContext_278)->frames_0 = frames_106;
    (&kernelContext_278)->bodies_0 = bodies_106;
    (&kernelContext_278)->chunks_0 = chunks_106;
    (&kernelContext_278)->manifolds_0 = manifolds_106;
    (&kernelContext_278)->bonds_0 = bonds_107;
    (&kernelContext_278)->args_0 = args_106;
    (&kernelContext_278)->info_0 = info_106;
    (&kernelContext_278)->scan_0 = scan_106;
    (&kernelContext_278)->parts_0 = parts_106;
    (&kernelContext_278)->colliders_0 = colliders_106;
    (&kernelContext_278)->collider_info_0 = collider_info_106;
    (&kernelContext_278)->view_chunks_0 = view_chunks_106;
    (&kernelContext_278)->view_0 = view_106;
    (&kernelContext_278)->objects_0 = objects_106;
    (&kernelContext_278)->shot_bodies_0 = shot_bodies_106;
    (&kernelContext_278)->lines_0 = lines_106;
    (&kernelContext_278)->geometry_0 = geometry_106;
    (&kernelContext_278)->shots_0 = shots_106;
    (&kernelContext_278)->lp_0 = lp_106;
    (&kernelContext_278)->ext_0 = ext_109;
    (&kernelContext_278)->engine_contacts_0 = engine_contacts_106;
    (&kernelContext_278)->crush_0 = crush_106;
    (&kernelContext_278)->crush_rw_0 = crush_rw_106;
    (&kernelContext_278)->crush_tab_0 = crush_tab_106;
    (&kernelContext_278)->sw_0 = sw_106;
    threadgroup array<uint, int(1024)> g_scan_106;
    (&kernelContext_278)->g_scan_0 = &g_scan_106;
    threadgroup array<float, int(64)> g_il_best_106;
    (&kernelContext_278)->g_il_best_0 = &g_il_best_106;
    threadgroup array<float, int(256)> g_gi_x_106;
    (&kernelContext_278)->g_gi_x_0 = &g_gi_x_106;
    threadgroup array<float, int(256)> g_gi_m_106;
    (&kernelContext_278)->g_gi_m_0 = &g_gi_m_106;
    threadgroup array<uint, int(1280)> g_gi_lo_106;
    (&kernelContext_278)->g_gi_lo_0 = &g_gi_lo_106;
    threadgroup array<uint, int(1280)> g_gi_hi_106;
    (&kernelContext_278)->g_gi_hi_0 = &g_gi_hi_106;
    uint i_36 = id_99.x;
    uint _S2345 = h_base_0(&kernelContext_278);
    uint _S2346 = atomic_load_explicit((&kernelContext_278)->atom_0+(_S2345 + 8U), memory_order_relaxed);
    if(i_36 >= _S2346)
    {
        return;
    }
    uint _S2347 = h_cut_0(&kernelContext_278);
    uint b_69 = atomic_load_explicit((&kernelContext_278)->atom_0+(_S2347 + i_36), memory_order_relaxed);
    bool _S2348;
    if(b_69 >= ((&kernelContext_278)->params_0->bond_count_0))
    {
        _S2348 = true;
    }
    else
    {
        uint _S2349 = w_alive_0(&kernelContext_278);
        _S2348 = (*((&kernelContext_278)->work_0+(_S2349 + b_69))) == 0U;
    }
    if(_S2348)
    {
        return;
    }
    uint _S2350 = w_alive_0(&kernelContext_278);
    *((&kernelContext_278)->work_0+(_S2350 + b_69)) = 0U;
    uint _S2351 = a_dirty_0(&kernelContext_278);
    uint _S2352 = body_of_0((uint4(*((&kernelContext_278)->bonds_0+b_69)) ).x, &kernelContext_278);
    uint _S2353 = atomic_fetch_or_explicit((&kernelContext_278)->atom_0+(_S2351 + _S2352), 1U, memory_order_relaxed);
    uint _S2354 = a_counters_1(&kernelContext_278);
    uint _S2355 = atomic_fetch_add_explicit((&kernelContext_278)->atom_0+_S2354, 1U, memory_order_relaxed);
    uint _S2356 = atomic_fetch_add_explicit((&kernelContext_278)->atom_0+(_S2354 + 1U), 1U, memory_order_relaxed);
    event_broken_0(b_69, &kernelContext_278);
    uint _S2357 = atomic_fetch_add_explicit((&kernelContext_278)->atom_0+(_S2345 + 9U), 1U, memory_order_relaxed);
    return;
}

[[kernel]] void fr_host_park(uint3 id_100 [[thread_position_in_grid]], FractureParams_0 constant* params_107 [[buffer(0)]], atomic<uint> device* atom_107 [[buffer(5)]], uint device* work_107 [[buffer(4)]], uint device* sort_107 [[buffer(11)]], packed_float4 device* loads_107 [[buffer(12)]], packed_float4 device* frames_107 [[buffer(6)]], packed_float4 device* bodies_107 [[buffer(7)]], packed_float4 device* chunks_107 [[buffer(1)]], Record_natural_0 device* manifolds_107 [[buffer(10)]], packed_uint4 device* bonds_108 [[buffer(2)]], uint device* args_107 [[buffer(13)]], uint device* info_107 [[buffer(15)]], ScanParams_0 constant* scan_107 [[buffer(14)]], packed_float4 device* parts_107 [[buffer(3)]], packed_float4 device* colliders_107 [[buffer(8)]], packed_uint4 device* collider_info_107 [[buffer(9)]], packed_float4 device* view_chunks_107 [[buffer(17)]], ViewParams_0 constant* view_107 [[buffer(16)]], packed_float4 device* objects_107 [[buffer(18)]], uint device* shot_bodies_107 [[buffer(20)]], float device* lines_107 [[buffer(19)]], packed_float4 device* geometry_107 [[buffer(21)]], packed_float4 device* shots_107 [[buffer(22)]], packed_float4 device* lp_107 [[buffer(24)]], packed_float4 device* ext_110 [[buffer(23)]], packed_float4 device* engine_contacts_107 [[buffer(25)]], CrushParams_0 constant* crush_107 [[buffer(28)]], packed_float4 device* crush_rw_107 [[buffer(27)]], packed_float4 device* crush_tab_107 [[buffer(26)]], packed_float4 device* sw_107 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_279;
    (&kernelContext_279)->params_0 = params_107;
    (&kernelContext_279)->atom_0 = atom_107;
    (&kernelContext_279)->work_0 = work_107;
    (&kernelContext_279)->sort_0 = sort_107;
    (&kernelContext_279)->loads_0 = loads_107;
    (&kernelContext_279)->frames_0 = frames_107;
    (&kernelContext_279)->bodies_0 = bodies_107;
    (&kernelContext_279)->chunks_0 = chunks_107;
    (&kernelContext_279)->manifolds_0 = manifolds_107;
    (&kernelContext_279)->bonds_0 = bonds_108;
    (&kernelContext_279)->args_0 = args_107;
    (&kernelContext_279)->info_0 = info_107;
    (&kernelContext_279)->scan_0 = scan_107;
    (&kernelContext_279)->parts_0 = parts_107;
    (&kernelContext_279)->colliders_0 = colliders_107;
    (&kernelContext_279)->collider_info_0 = collider_info_107;
    (&kernelContext_279)->view_chunks_0 = view_chunks_107;
    (&kernelContext_279)->view_0 = view_107;
    (&kernelContext_279)->objects_0 = objects_107;
    (&kernelContext_279)->shot_bodies_0 = shot_bodies_107;
    (&kernelContext_279)->lines_0 = lines_107;
    (&kernelContext_279)->geometry_0 = geometry_107;
    (&kernelContext_279)->shots_0 = shots_107;
    (&kernelContext_279)->lp_0 = lp_107;
    (&kernelContext_279)->ext_0 = ext_110;
    (&kernelContext_279)->engine_contacts_0 = engine_contacts_107;
    (&kernelContext_279)->crush_0 = crush_107;
    (&kernelContext_279)->crush_rw_0 = crush_rw_107;
    (&kernelContext_279)->crush_tab_0 = crush_tab_107;
    (&kernelContext_279)->sw_0 = sw_107;
    threadgroup array<uint, int(1024)> g_scan_107;
    (&kernelContext_279)->g_scan_0 = &g_scan_107;
    threadgroup array<float, int(64)> g_il_best_107;
    (&kernelContext_279)->g_il_best_0 = &g_il_best_107;
    threadgroup array<float, int(256)> g_gi_x_107;
    (&kernelContext_279)->g_gi_x_0 = &g_gi_x_107;
    threadgroup array<float, int(256)> g_gi_m_107;
    (&kernelContext_279)->g_gi_m_0 = &g_gi_m_107;
    threadgroup array<uint, int(1280)> g_gi_lo_107;
    (&kernelContext_279)->g_gi_lo_0 = &g_gi_lo_107;
    threadgroup array<uint, int(1280)> g_gi_hi_107;
    (&kernelContext_279)->g_gi_hi_0 = &g_gi_hi_107;
    uint i_37 = id_100.x;
    uint _S2358 = h_base_0(&kernelContext_279);
    uint _S2359 = atomic_load_explicit((&kernelContext_279)->atom_0+_S2358, memory_order_relaxed);
    if(i_37 >= _S2359)
    {
        return;
    }
    uint _S2360 = h_removed_0(&kernelContext_279);
    uint c_33 = atomic_load_explicit((&kernelContext_279)->atom_0+(_S2360 + i_37), memory_order_relaxed);
    bool _S2361 = live_0(c_33, &kernelContext_279);
    if(!_S2361)
    {
        return;
    }
    uint _S2362 = body_of_0(c_33, &kernelContext_279);
    Quat_0 orientation_2 = quat_of_0(float4(*((&kernelContext_279)->bodies_0+(7U * _S2362 + 1U))) );
    float _S2363 = h_float_0(_S2358 + 4U, &kernelContext_279);
    float _S2364 = float(_S2362 % 1024U) * _S2363;
    float _S2365 = h_float_0(_S2358 + 3U, &kernelContext_279);
    float3 park_1 = float3(_S2364, _S2365, float(_S2362 / 1024U) * _S2363);
    float3 _S2366 = float3(0.0f) ;
    thread Quat_0 _S2367 = orientation_2;
    write_body_0(_S2362, park_1, 0.0f, &_S2367, _S2366, 0U, _S2366, _S2366, &kernelContext_279);
    uint _S2368 = atomic_fetch_add_explicit((&kernelContext_279)->atom_0+(_S2358 + 6U), 1U, memory_order_relaxed);
    return;
}

void h_add64_0(uint at_34, float value_7, float scale_15, KernelContext_0 thread* kernelContext_280)
{
    float x_14 = round(value_7 * scale_15);
    if(!((abs(x_14)) < 1.073741824e+09f))
    {
        uint _S2369 = h_base_0(kernelContext_280);
        uint _S2370 = atomic_fetch_or_explicit(kernelContext_280->atom_0+(_S2369 + 7U), 1U, memory_order_relaxed);
        return;
    }
    int v_25 = int(x_14);
    uint lo_13 = (as_type<uint>((v_25)));
    uint old_3 = atomic_fetch_add_explicit(kernelContext_280->atom_0+at_34, lo_13, memory_order_relaxed);
    uint carry_3;
    if((old_3 + lo_13) < old_3)
    {
        carry_3 = 1U;
    }
    else
    {
        carry_3 = 0U;
    }
    uint _S2371;
    if(v_25 < int(0))
    {
        _S2371 = 4294967295U;
    }
    else
    {
        _S2371 = 0U;
    }
    uint hi_13 = _S2371 + carry_3;
    if(hi_13 != 0U)
    {
        uint _S2372 = atomic_fetch_add_explicit(kernelContext_280->atom_0+(at_34 + 1U), hi_13, memory_order_relaxed);
    }
    return;
}

[[kernel]] void fr_host_sum(uint3 id_101 [[thread_position_in_grid]], FractureParams_0 constant* params_108 [[buffer(0)]], atomic<uint> device* atom_108 [[buffer(5)]], uint device* work_108 [[buffer(4)]], uint device* sort_108 [[buffer(11)]], packed_float4 device* loads_108 [[buffer(12)]], packed_float4 device* frames_108 [[buffer(6)]], packed_float4 device* bodies_108 [[buffer(7)]], packed_float4 device* chunks_108 [[buffer(1)]], Record_natural_0 device* manifolds_108 [[buffer(10)]], packed_uint4 device* bonds_109 [[buffer(2)]], uint device* args_108 [[buffer(13)]], uint device* info_108 [[buffer(15)]], ScanParams_0 constant* scan_108 [[buffer(14)]], packed_float4 device* parts_108 [[buffer(3)]], packed_float4 device* colliders_108 [[buffer(8)]], packed_uint4 device* collider_info_108 [[buffer(9)]], packed_float4 device* view_chunks_108 [[buffer(17)]], ViewParams_0 constant* view_108 [[buffer(16)]], packed_float4 device* objects_108 [[buffer(18)]], uint device* shot_bodies_108 [[buffer(20)]], float device* lines_108 [[buffer(19)]], packed_float4 device* geometry_108 [[buffer(21)]], packed_float4 device* shots_108 [[buffer(22)]], packed_float4 device* lp_108 [[buffer(24)]], packed_float4 device* ext_111 [[buffer(23)]], packed_float4 device* engine_contacts_108 [[buffer(25)]], CrushParams_0 constant* crush_108 [[buffer(28)]], packed_float4 device* crush_rw_108 [[buffer(27)]], packed_float4 device* crush_tab_108 [[buffer(26)]], packed_float4 device* sw_108 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_281;
    (&kernelContext_281)->params_0 = params_108;
    (&kernelContext_281)->atom_0 = atom_108;
    (&kernelContext_281)->work_0 = work_108;
    (&kernelContext_281)->sort_0 = sort_108;
    (&kernelContext_281)->loads_0 = loads_108;
    (&kernelContext_281)->frames_0 = frames_108;
    (&kernelContext_281)->bodies_0 = bodies_108;
    (&kernelContext_281)->chunks_0 = chunks_108;
    (&kernelContext_281)->manifolds_0 = manifolds_108;
    (&kernelContext_281)->bonds_0 = bonds_109;
    (&kernelContext_281)->args_0 = args_108;
    (&kernelContext_281)->info_0 = info_108;
    (&kernelContext_281)->scan_0 = scan_108;
    (&kernelContext_281)->parts_0 = parts_108;
    (&kernelContext_281)->colliders_0 = colliders_108;
    (&kernelContext_281)->collider_info_0 = collider_info_108;
    (&kernelContext_281)->view_chunks_0 = view_chunks_108;
    (&kernelContext_281)->view_0 = view_108;
    (&kernelContext_281)->objects_0 = objects_108;
    (&kernelContext_281)->shot_bodies_0 = shot_bodies_108;
    (&kernelContext_281)->lines_0 = lines_108;
    (&kernelContext_281)->geometry_0 = geometry_108;
    (&kernelContext_281)->shots_0 = shots_108;
    (&kernelContext_281)->lp_0 = lp_108;
    (&kernelContext_281)->ext_0 = ext_111;
    (&kernelContext_281)->engine_contacts_0 = engine_contacts_108;
    (&kernelContext_281)->crush_0 = crush_108;
    (&kernelContext_281)->crush_rw_0 = crush_rw_108;
    (&kernelContext_281)->crush_tab_0 = crush_tab_108;
    (&kernelContext_281)->sw_0 = sw_108;
    threadgroup array<uint, int(1024)> g_scan_108;
    (&kernelContext_281)->g_scan_0 = &g_scan_108;
    threadgroup array<float, int(64)> g_il_best_108;
    (&kernelContext_281)->g_il_best_0 = &g_il_best_108;
    threadgroup array<float, int(256)> g_gi_x_108;
    (&kernelContext_281)->g_gi_x_0 = &g_gi_x_108;
    threadgroup array<float, int(256)> g_gi_m_108;
    (&kernelContext_281)->g_gi_m_0 = &g_gi_m_108;
    threadgroup array<uint, int(1280)> g_gi_lo_108;
    (&kernelContext_281)->g_gi_lo_0 = &g_gi_lo_108;
    threadgroup array<uint, int(1280)> g_gi_hi_108;
    (&kernelContext_281)->g_gi_hi_0 = &g_gi_hi_108;
    uint k_93 = id_101.x;
    bool _S2373 = live_0(k_93, &kernelContext_281);
    if(!_S2373)
    {
        return;
    }
    uint _S2374 = h_loads_0(&kernelContext_281);
    uint at_35 = _S2374 + 8U * k_93;
    float3 _S2375 = h_load_0(at_35, &kernelContext_281);
    float3 _S2376 = h_load_0(at_35 + 4U, &kernelContext_281);
    float3 _S2377 = float3(0.0f) ;
    bool _S2378;
    if(all(_S2375 == _S2377))
    {
        _S2378 = all(_S2376 == _S2377);
    }
    else
    {
        _S2378 = false;
    }
    if(_S2378)
    {
        return;
    }
    uint _S2379 = body_of_0(k_93, &kernelContext_281);
    uint b_70 = 7U * _S2379;
    if(!(((float4(*((&kernelContext_281)->bodies_0+b_70)) ).w) > 0.0f))
    {
        return;
    }
    thread Quat_0 q_43;
    thread float3 origin_16;
    structure_pose_0(_S2379, b_70, &q_43, &origin_16, &kernelContext_281);
    float3 _S2380 = (float4(*((&kernelContext_281)->chunks_0+4U * k_93)) ).xyz;
    thread Quat_0 _S2381 = q_43;
    float3 _S2382 = rotate_0(&_S2381, _S2380);
    float3 _S2383 = cross(origin_16 + _S2382 - from_rubble_0((float4(*((&kernelContext_281)->bodies_0+b_70)) ).xyz), _S2375) + _S2376;
    uint _S2384 = h_base_0(&kernelContext_281);
    float _S2385 = h_float_0(_S2384 + 5U, &kernelContext_281);
    uint _S2386 = h_sums_0(&kernelContext_281);
    uint _S2387 = _S2386 + 12U * _S2379;
    uint a_18 = 0U;
    for(;;)
    {
        if(a_18 < 3U)
        {
        }
        else
        {
            break;
        }
        uint _S2388 = 2U * a_18;
        h_add64_0(_S2387 + _S2388, _S2375[a_18], _S2385, &kernelContext_281);
        h_add64_0(_S2387 + 6U + _S2388, _S2383[a_18], _S2385, &kernelContext_281);
        a_18 = a_18 + 1U;
    }
    return;
}

float h_read64_0(uint at_36, float scale_16, KernelContext_0 thread* kernelContext_282)
{
    uint _S2389 = atomic_load_explicit(kernelContext_282->atom_0+(at_36 + 1U), memory_order_relaxed);
    int hi_14 = (as_type<int>((_S2389)));
    uint lo_14 = atomic_load_explicit(kernelContext_282->atom_0+at_36, memory_order_relaxed);
    return (float(hi_14) * 4.294967296e+09f + float(lo_14)) / scale_16;
}

[[kernel]] void fr_host_apply(uint3 id_102 [[thread_position_in_grid]], FractureParams_0 constant* params_109 [[buffer(0)]], atomic<uint> device* atom_109 [[buffer(5)]], uint device* work_109 [[buffer(4)]], uint device* sort_109 [[buffer(11)]], packed_float4 device* loads_109 [[buffer(12)]], packed_float4 device* frames_109 [[buffer(6)]], packed_float4 device* bodies_109 [[buffer(7)]], packed_float4 device* chunks_109 [[buffer(1)]], Record_natural_0 device* manifolds_109 [[buffer(10)]], packed_uint4 device* bonds_110 [[buffer(2)]], uint device* args_109 [[buffer(13)]], uint device* info_109 [[buffer(15)]], ScanParams_0 constant* scan_109 [[buffer(14)]], packed_float4 device* parts_109 [[buffer(3)]], packed_float4 device* colliders_109 [[buffer(8)]], packed_uint4 device* collider_info_109 [[buffer(9)]], packed_float4 device* view_chunks_109 [[buffer(17)]], ViewParams_0 constant* view_109 [[buffer(16)]], packed_float4 device* objects_109 [[buffer(18)]], uint device* shot_bodies_109 [[buffer(20)]], float device* lines_109 [[buffer(19)]], packed_float4 device* geometry_109 [[buffer(21)]], packed_float4 device* shots_109 [[buffer(22)]], packed_float4 device* lp_109 [[buffer(24)]], packed_float4 device* ext_112 [[buffer(23)]], packed_float4 device* engine_contacts_109 [[buffer(25)]], CrushParams_0 constant* crush_109 [[buffer(28)]], packed_float4 device* crush_rw_109 [[buffer(27)]], packed_float4 device* crush_tab_109 [[buffer(26)]], packed_float4 device* sw_109 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_283;
    (&kernelContext_283)->params_0 = params_109;
    (&kernelContext_283)->atom_0 = atom_109;
    (&kernelContext_283)->work_0 = work_109;
    (&kernelContext_283)->sort_0 = sort_109;
    (&kernelContext_283)->loads_0 = loads_109;
    (&kernelContext_283)->frames_0 = frames_109;
    (&kernelContext_283)->bodies_0 = bodies_109;
    (&kernelContext_283)->chunks_0 = chunks_109;
    (&kernelContext_283)->manifolds_0 = manifolds_109;
    (&kernelContext_283)->bonds_0 = bonds_110;
    (&kernelContext_283)->args_0 = args_109;
    (&kernelContext_283)->info_0 = info_109;
    (&kernelContext_283)->scan_0 = scan_109;
    (&kernelContext_283)->parts_0 = parts_109;
    (&kernelContext_283)->colliders_0 = colliders_109;
    (&kernelContext_283)->collider_info_0 = collider_info_109;
    (&kernelContext_283)->view_chunks_0 = view_chunks_109;
    (&kernelContext_283)->view_0 = view_109;
    (&kernelContext_283)->objects_0 = objects_109;
    (&kernelContext_283)->shot_bodies_0 = shot_bodies_109;
    (&kernelContext_283)->lines_0 = lines_109;
    (&kernelContext_283)->geometry_0 = geometry_109;
    (&kernelContext_283)->shots_0 = shots_109;
    (&kernelContext_283)->lp_0 = lp_109;
    (&kernelContext_283)->ext_0 = ext_112;
    (&kernelContext_283)->engine_contacts_0 = engine_contacts_109;
    (&kernelContext_283)->crush_0 = crush_109;
    (&kernelContext_283)->crush_rw_0 = crush_rw_109;
    (&kernelContext_283)->crush_tab_0 = crush_tab_109;
    (&kernelContext_283)->sw_0 = sw_109;
    threadgroup array<uint, int(1024)> g_scan_109;
    (&kernelContext_283)->g_scan_0 = &g_scan_109;
    threadgroup array<float, int(64)> g_il_best_109;
    (&kernelContext_283)->g_il_best_0 = &g_il_best_109;
    threadgroup array<float, int(256)> g_gi_x_109;
    (&kernelContext_283)->g_gi_x_0 = &g_gi_x_109;
    threadgroup array<float, int(256)> g_gi_m_109;
    (&kernelContext_283)->g_gi_m_0 = &g_gi_m_109;
    threadgroup array<uint, int(1280)> g_gi_lo_109;
    (&kernelContext_283)->g_gi_lo_0 = &g_gi_lo_109;
    threadgroup array<uint, int(1280)> g_gi_hi_109;
    (&kernelContext_283)->g_gi_hi_0 = &g_gi_hi_109;
    uint slot_10 = id_102.x;
    if(slot_10 >= (params_109->body_count_0))
    {
        return;
    }
    uint _S2390 = h_sums_0(&kernelContext_283);
    uint s_49 = _S2390 + 12U * slot_10;
    uint _S2391 = h_base_0(&kernelContext_283);
    float _S2392 = h_float_0(_S2391 + 5U, &kernelContext_283);
    float _S2393 = h_read64_0(s_49, _S2392, &kernelContext_283);
    float _S2394 = h_read64_0(s_49 + 2U, _S2392, &kernelContext_283);
    float _S2395 = h_read64_0(s_49 + 4U, _S2392, &kernelContext_283);
    float3 f_20 = float3(_S2393, _S2394, _S2395);
    float _S2396 = h_read64_0(s_49 + 6U, _S2392, &kernelContext_283);
    float _S2397 = h_read64_0(s_49 + 8U, _S2392, &kernelContext_283);
    float _S2398 = h_read64_0(s_49 + 10U, _S2392, &kernelContext_283);
    float3 t_21 = float3(_S2396, _S2397, _S2398);
    uint w_18 = 0U;
    for(;;)
    {
        if(w_18 < 12U)
        {
        }
        else
        {
            break;
        }
        atomic_store_explicit((&kernelContext_283)->atom_0+(s_49 + w_18), 0U, memory_order_relaxed);
        w_18 = w_18 + 1U;
    }
    float3 _S2399 = float3(0.0f) ;
    bool _S2400;
    if(all(f_20 == _S2399))
    {
        _S2400 = all(t_21 == _S2399);
    }
    else
    {
        _S2400 = false;
    }
    if(_S2400)
    {
        return;
    }
    uint b_71 = 7U * slot_10;
    float _S2401 = (float4(*((&kernelContext_283)->bodies_0+b_71)) ).w;
    if(!(_S2401 > 0.0f))
    {
        return;
    }
    Quat_0 q_44 = quat_of_0(float4(*((&kernelContext_283)->bodies_0+(b_71 + 1U))) );
    float4 _S2402 = float4(*((&kernelContext_283)->bodies_0+(b_71 + 2U))) ;
    float4 _S2403 = float4(*((&kernelContext_283)->bodies_0+(b_71 + 4U))) ;
    float dt_4 = (&kernelContext_283)->params_0->dt_0;
    float3 tr_0 = to_rubble_0(t_21);
    float3 _S2404 = (float4(*((&kernelContext_283)->bodies_0+(b_71 + 3U))) ).xyz + to_rubble_0(f_20) * float3((_S2401 * (&kernelContext_283)->params_0->dt_0)) ;
    float3 _S2405 = _S2403.xyz;
    float3 _S2406 = _S2402.xyz;
    thread Quat_0 _S2407 = q_44;
    float3 _S2408 = inverse_rotate_0(&_S2407, tr_0);
    float3 _S2409 = _S2406 * _S2408;
    thread Quat_0 _S2410 = q_44;
    float3 _S2411 = rotate_0(&_S2410, _S2409);
    float3 _S2412 = _S2405 + _S2411 * float3(dt_4) ;
    uint _S2413 = ((as_type<uint>((_S2402.w))) & 4294967291U) | 8U;
    uint region_11 = 0U;
    for(;;)
    {
        if(region_11 < 2U)
        {
        }
        else
        {
            break;
        }
        uint r_40 = 7U * (slot_10 + region_11 * (&kernelContext_283)->params_0->max_bodies_0);
        *((&kernelContext_283)->bodies_0+(r_40 + 2U)) = packed_float4(float4(_S2406, (as_type<float>((_S2413))))) ;
        *((&kernelContext_283)->bodies_0+(r_40 + 3U)) = packed_float4(float4(_S2404, 0.0f)) ;
        *((&kernelContext_283)->bodies_0+(r_40 + 4U)) = packed_float4(float4(_S2412, _S2403.w)) ;
        region_11 = region_11 + 1U;
    }
    return;
}

uint a_sw_0(uint w_19, KernelContext_0 thread* kernelContext_284)
{
    return kernelContext_284->params_0->sw_atom_0 + w_19;
}

uint a_sw_1(uint w_20, KernelContext_0 thread* kernelContext_285)
{
    return kernelContext_285->params_0->sw_atom_0 + w_20;
}

uint a_sw_cols_0(KernelContext_0 thread* kernelContext_286)
{
    uint _S2414 = a_sw_1(1044U, kernelContext_286);
    return _S2414;
}

uint a_sw_cols_1(KernelContext_0 thread* kernelContext_287)
{
    uint _S2415 = a_sw_1(1044U, kernelContext_287);
    return _S2415;
}

uint a_sw_obs_0(KernelContext_0 thread* kernelContext_288)
{
    uint _S2416 = a_sw_cols_1(kernelContext_288);
    return _S2416 + 128U;
}

uint a_sw_obs_1(KernelContext_0 thread* kernelContext_289)
{
    uint _S2417 = a_sw_cols_1(kernelContext_289);
    return _S2417 + 128U;
}

uint a_sw_col_0(uint c_34, KernelContext_0 thread* kernelContext_290)
{
    uint _S2418 = a_sw_1(3988U, kernelContext_290);
    return _S2418 + c_34;
}

uint a_sw_mover_0(uint b_72, KernelContext_0 thread* kernelContext_291)
{
    uint _S2419 = a_sw_col_0(kernelContext_291->params_0->sw_colliders_0, kernelContext_291);
    return _S2419 + b_72;
}

uint a_sw_still_0(uint i_38, KernelContext_0 thread* kernelContext_292)
{
    uint _S2420 = a_sw_1(3988U, kernelContext_292);
    return _S2420 - 256U + i_38;
}

[[kernel]] void fr_sw_clear(uint3 id_103 [[thread_position_in_grid]], FractureParams_0 constant* params_110 [[buffer(0)]], atomic<uint> device* atom_110 [[buffer(5)]], uint device* work_110 [[buffer(4)]], uint device* sort_110 [[buffer(11)]], packed_float4 device* loads_110 [[buffer(12)]], packed_float4 device* frames_110 [[buffer(6)]], packed_float4 device* bodies_110 [[buffer(7)]], packed_float4 device* chunks_110 [[buffer(1)]], Record_natural_0 device* manifolds_110 [[buffer(10)]], packed_uint4 device* bonds_111 [[buffer(2)]], uint device* args_110 [[buffer(13)]], uint device* info_110 [[buffer(15)]], ScanParams_0 constant* scan_110 [[buffer(14)]], packed_float4 device* parts_110 [[buffer(3)]], packed_float4 device* colliders_110 [[buffer(8)]], packed_uint4 device* collider_info_110 [[buffer(9)]], packed_float4 device* view_chunks_110 [[buffer(17)]], ViewParams_0 constant* view_110 [[buffer(16)]], packed_float4 device* objects_110 [[buffer(18)]], uint device* shot_bodies_110 [[buffer(20)]], float device* lines_110 [[buffer(19)]], packed_float4 device* geometry_110 [[buffer(21)]], packed_float4 device* shots_110 [[buffer(22)]], packed_float4 device* lp_110 [[buffer(24)]], packed_float4 device* ext_113 [[buffer(23)]], packed_float4 device* engine_contacts_110 [[buffer(25)]], CrushParams_0 constant* crush_110 [[buffer(28)]], packed_float4 device* crush_rw_110 [[buffer(27)]], packed_float4 device* crush_tab_110 [[buffer(26)]], packed_float4 device* sw_110 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_293;
    (&kernelContext_293)->params_0 = params_110;
    (&kernelContext_293)->atom_0 = atom_110;
    (&kernelContext_293)->work_0 = work_110;
    (&kernelContext_293)->sort_0 = sort_110;
    (&kernelContext_293)->loads_0 = loads_110;
    (&kernelContext_293)->frames_0 = frames_110;
    (&kernelContext_293)->bodies_0 = bodies_110;
    (&kernelContext_293)->chunks_0 = chunks_110;
    (&kernelContext_293)->manifolds_0 = manifolds_110;
    (&kernelContext_293)->bonds_0 = bonds_111;
    (&kernelContext_293)->args_0 = args_110;
    (&kernelContext_293)->info_0 = info_110;
    (&kernelContext_293)->scan_0 = scan_110;
    (&kernelContext_293)->parts_0 = parts_110;
    (&kernelContext_293)->colliders_0 = colliders_110;
    (&kernelContext_293)->collider_info_0 = collider_info_110;
    (&kernelContext_293)->view_chunks_0 = view_chunks_110;
    (&kernelContext_293)->view_0 = view_110;
    (&kernelContext_293)->objects_0 = objects_110;
    (&kernelContext_293)->shot_bodies_0 = shot_bodies_110;
    (&kernelContext_293)->lines_0 = lines_110;
    (&kernelContext_293)->geometry_0 = geometry_110;
    (&kernelContext_293)->shots_0 = shots_110;
    (&kernelContext_293)->lp_0 = lp_110;
    (&kernelContext_293)->ext_0 = ext_113;
    (&kernelContext_293)->engine_contacts_0 = engine_contacts_110;
    (&kernelContext_293)->crush_0 = crush_110;
    (&kernelContext_293)->crush_rw_0 = crush_rw_110;
    (&kernelContext_293)->crush_tab_0 = crush_tab_110;
    (&kernelContext_293)->sw_0 = sw_110;
    threadgroup array<uint, int(1024)> g_scan_110;
    (&kernelContext_293)->g_scan_0 = &g_scan_110;
    threadgroup array<float, int(64)> g_il_best_110;
    (&kernelContext_293)->g_il_best_0 = &g_il_best_110;
    threadgroup array<float, int(256)> g_gi_x_110;
    (&kernelContext_293)->g_gi_x_0 = &g_gi_x_110;
    threadgroup array<float, int(256)> g_gi_m_110;
    (&kernelContext_293)->g_gi_m_0 = &g_gi_m_110;
    threadgroup array<uint, int(1280)> g_gi_lo_110;
    (&kernelContext_293)->g_gi_lo_0 = &g_gi_lo_110;
    threadgroup array<uint, int(1280)> g_gi_hi_110;
    (&kernelContext_293)->g_gi_hi_0 = &g_gi_hi_110;
    uint i_39 = id_103.x;
    if(i_39 < 128U)
    {
        uint _S2421 = a_sw_cols_0(&kernelContext_293);
        uint _S2422 = _S2421 + i_39;
        uint co_7 = atomic_load_explicit((&kernelContext_293)->atom_0+_S2422, memory_order_relaxed);
        uint _S2423 = a_sw_obs_0(&kernelContext_293);
        uint _S2424 = _S2423 + i_39;
        uint ob_7 = atomic_load_explicit((&kernelContext_293)->atom_0+_S2424, memory_order_relaxed);
        if(co_7 != 0U)
        {
            uint _S2425 = a_sw_col_0(co_7 - 1U, &kernelContext_293);
            atomic_store_explicit((&kernelContext_293)->atom_0+_S2425, 0U, memory_order_relaxed);
        }
        if(ob_7 != 0U)
        {
            uint _S2426 = a_sw_mover_0(ob_7 - 1U, &kernelContext_293);
            atomic_store_explicit((&kernelContext_293)->atom_0+_S2426, 0U, memory_order_relaxed);
        }
        atomic_store_explicit((&kernelContext_293)->atom_0+_S2422, 0U, memory_order_relaxed);
        atomic_store_explicit((&kernelContext_293)->atom_0+_S2424, 0U, memory_order_relaxed);
    }
    if(i_39 < 256U)
    {
        uint _S2427 = a_sw_still_0(i_39, &kernelContext_293);
        uint still_0 = atomic_load_explicit((&kernelContext_293)->atom_0+_S2427, memory_order_relaxed);
        if(still_0 != 0U)
        {
            uint _S2428 = 7U * (still_0 - 1U) + 2U;
            (*((&kernelContext_293)->bodies_0+_S2428))[int(3)] = (as_type<float>(((as_type<uint>(((float4(*((&kernelContext_293)->bodies_0+_S2428)) ).w))) & 4294901759U)));
        }
        atomic_store_explicit((&kernelContext_293)->atom_0+_S2427, 0U, memory_order_relaxed);
    }
    bool _S2429;
    if(i_39 < 1044U)
    {
        _S2429 = true;
    }
    else
    {
        if(i_39 >= 1300U)
        {
            _S2429 = i_39 < 3732U;
        }
        else
        {
            _S2429 = false;
        }
    }
    if(_S2429)
    {
        uint _S2430 = a_sw_0(i_39, &kernelContext_293);
        atomic_store_explicit((&kernelContext_293)->atom_0+_S2430, 0U, memory_order_relaxed);
    }
    if(i_39 < 2U)
    {
        *((&kernelContext_293)->sw_0+i_39) = packed_float4(float4(0.0f) ) ;
    }
    return;
}

void sw_claim_0(uint map_0, uint list_0, uint head_0, uint id_104, uint room_2, KernelContext_0 thread* kernelContext_294)
{
    uint _S2431 = atomic_exchange_explicit(kernelContext_294->atom_0+map_0, 1U, memory_order_relaxed);
    if(_S2431 != 0U)
    {
        return;
    }
    uint _S2432 = a_sw_0(head_0, kernelContext_294);
    uint i_40 = atomic_fetch_add_explicit(kernelContext_294->atom_0+_S2432, 1U, memory_order_relaxed);
    if(i_40 < room_2)
    {
        atomic_store_explicit(kernelContext_294->atom_0+(list_0 + i_40), id_104 + 1U, memory_order_relaxed);
    }
    else
    {
        atomic_store_explicit(kernelContext_294->atom_0+map_0, 0U, memory_order_relaxed);
        uint _S2433 = a_counters_1(kernelContext_294);
        uint _S2434 = atomic_fetch_or_explicit(kernelContext_294->atom_0+(_S2433 + 3U), 512U, memory_order_relaxed);
    }
    return;
}

uint a_sw_slot_0(uint s_50, KernelContext_0 thread* kernelContext_295)
{
    uint _S2435 = a_sw_mover_0(kernelContext_295->params_0->max_bodies_0, kernelContext_295);
    return _S2435 + s_50;
}

[[kernel]] void fr_sw_find(uint3 id_105 [[thread_position_in_grid]], FractureParams_0 constant* params_111 [[buffer(0)]], atomic<uint> device* atom_111 [[buffer(5)]], uint device* work_111 [[buffer(4)]], uint device* sort_111 [[buffer(11)]], packed_float4 device* loads_111 [[buffer(12)]], packed_float4 device* frames_111 [[buffer(6)]], packed_float4 device* bodies_111 [[buffer(7)]], packed_float4 device* chunks_111 [[buffer(1)]], Record_natural_0 device* manifolds_111 [[buffer(10)]], packed_uint4 device* bonds_112 [[buffer(2)]], uint device* args_111 [[buffer(13)]], uint device* info_111 [[buffer(15)]], ScanParams_0 constant* scan_111 [[buffer(14)]], packed_float4 device* parts_111 [[buffer(3)]], packed_float4 device* colliders_111 [[buffer(8)]], packed_uint4 device* collider_info_111 [[buffer(9)]], packed_float4 device* view_chunks_111 [[buffer(17)]], ViewParams_0 constant* view_111 [[buffer(16)]], packed_float4 device* objects_111 [[buffer(18)]], uint device* shot_bodies_111 [[buffer(20)]], float device* lines_111 [[buffer(19)]], packed_float4 device* geometry_111 [[buffer(21)]], packed_float4 device* shots_111 [[buffer(22)]], packed_float4 device* lp_111 [[buffer(24)]], packed_float4 device* ext_114 [[buffer(23)]], packed_float4 device* engine_contacts_111 [[buffer(25)]], CrushParams_0 constant* crush_111 [[buffer(28)]], packed_float4 device* crush_rw_111 [[buffer(27)]], packed_float4 device* crush_tab_111 [[buffer(26)]], packed_float4 device* sw_111 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_296;
    (&kernelContext_296)->params_0 = params_111;
    (&kernelContext_296)->atom_0 = atom_111;
    (&kernelContext_296)->work_0 = work_111;
    (&kernelContext_296)->sort_0 = sort_111;
    (&kernelContext_296)->loads_0 = loads_111;
    (&kernelContext_296)->frames_0 = frames_111;
    (&kernelContext_296)->bodies_0 = bodies_111;
    (&kernelContext_296)->chunks_0 = chunks_111;
    (&kernelContext_296)->manifolds_0 = manifolds_111;
    (&kernelContext_296)->bonds_0 = bonds_112;
    (&kernelContext_296)->args_0 = args_111;
    (&kernelContext_296)->info_0 = info_111;
    (&kernelContext_296)->scan_0 = scan_111;
    (&kernelContext_296)->parts_0 = parts_111;
    (&kernelContext_296)->colliders_0 = colliders_111;
    (&kernelContext_296)->collider_info_0 = collider_info_111;
    (&kernelContext_296)->view_chunks_0 = view_chunks_111;
    (&kernelContext_296)->view_0 = view_111;
    (&kernelContext_296)->objects_0 = objects_111;
    (&kernelContext_296)->shot_bodies_0 = shot_bodies_111;
    (&kernelContext_296)->lines_0 = lines_111;
    (&kernelContext_296)->geometry_0 = geometry_111;
    (&kernelContext_296)->shots_0 = shots_111;
    (&kernelContext_296)->lp_0 = lp_111;
    (&kernelContext_296)->ext_0 = ext_114;
    (&kernelContext_296)->engine_contacts_0 = engine_contacts_111;
    (&kernelContext_296)->crush_0 = crush_111;
    (&kernelContext_296)->crush_rw_0 = crush_rw_111;
    (&kernelContext_296)->crush_tab_0 = crush_tab_111;
    (&kernelContext_296)->sw_0 = sw_111;
    threadgroup array<uint, int(1024)> g_scan_111;
    (&kernelContext_296)->g_scan_0 = &g_scan_111;
    threadgroup array<float, int(64)> g_il_best_111;
    (&kernelContext_296)->g_il_best_0 = &g_il_best_111;
    threadgroup array<float, int(256)> g_gi_x_111;
    (&kernelContext_296)->g_gi_x_0 = &g_gi_x_111;
    threadgroup array<float, int(256)> g_gi_m_111;
    (&kernelContext_296)->g_gi_m_0 = &g_gi_m_111;
    threadgroup array<uint, int(1280)> g_gi_lo_111;
    (&kernelContext_296)->g_gi_lo_0 = &g_gi_lo_111;
    threadgroup array<uint, int(1280)> g_gi_hi_111;
    (&kernelContext_296)->g_gi_hi_0 = &g_gi_hi_111;
    uint r_41 = id_105.x;
    uint _S2436 = cs_rows_0(&kernelContext_296);
    if(r_41 >= _S2436)
    {
        return;
    }
    uint side_10 = 0U;
    for(;;)
    {
        if(side_10 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_94;
        thread uint s_51;
        thread uint ob_8;
        thread uint co_8;
        thread float3 p_28;
        thread float3 u_18;
        thread float v_26;
        thread float m_eff_10;
        thread float t_in_11;
        bool _S2437 = cs_side_0(r_41, side_10, &k_94, &s_51, &ob_8, &co_8, &p_28, &u_18, &v_26, &m_eff_10, &t_in_11, &kernelContext_296);
        if(!_S2437)
        {
            side_10 = side_10 + 1U;
            continue;
        }
        uint _S2438 = a_sw_col_0(co_8, &kernelContext_296);
        uint _S2439 = a_sw_cols_0(&kernelContext_296);
        sw_claim_0(_S2438, _S2439, 0U, co_8, 128U, &kernelContext_296);
        uint _S2440 = a_sw_mover_0(ob_8, &kernelContext_296);
        uint _S2441 = a_sw_obs_0(&kernelContext_296);
        sw_claim_0(_S2440, _S2441, 1U, ob_8, 128U, &kernelContext_296);
        uint _S2442 = a_sw_slot_0(s_51, &kernelContext_296);
        uint _S2443 = atomic_exchange_explicit((&kernelContext_296)->atom_0+_S2442, 1U, memory_order_relaxed);
        if(_S2443 == 0U)
        {
            uint _S2444 = a_cs_0(s_51, &kernelContext_296);
            atomic_store_explicit((&kernelContext_296)->atom_0+(_S2444 + 1U), k_94 + 1U, memory_order_relaxed);
            uint _S2445 = a_counters_1(&kernelContext_296);
            uint _S2446 = atomic_fetch_add_explicit((&kernelContext_296)->atom_0+(_S2445 + 16U), 1U, memory_order_relaxed);
            uint _S2447 = a_sw_0(2U, &kernelContext_296);
            uint i_41 = atomic_fetch_add_explicit((&kernelContext_296)->atom_0+_S2447, 1U, memory_order_relaxed);
            if(i_41 >= 256U)
            {
                uint _S2448 = atomic_fetch_or_explicit((&kernelContext_296)->atom_0+(_S2445 + 3U), 512U, memory_order_relaxed);
            }
            uint _S2449 = a_sw_slot_0(s_51, &kernelContext_296);
            atomic_store_explicit((&kernelContext_296)->atom_0+_S2449, min(i_41, 255U) + 1U, memory_order_relaxed);
        }
        uint _S2450 = a_sw_0(4U, &kernelContext_296);
        uint _S2451 = atomic_fetch_max_explicit((&kernelContext_296)->atom_0+_S2450, ~(as_type<uint>((t_in_11))), memory_order_relaxed);
        side_10 = side_10 + 1U;
    }
    return;
}

uint sw_rank_0(uint list_1, uint id_106, KernelContext_0 thread* kernelContext_297)
{
    uint i_42 = 0U;
    uint n_11 = 0U;
    for(;;)
    {
        if(i_42 < 128U)
        {
        }
        else
        {
            break;
        }
        uint x_15 = atomic_load_explicit(kernelContext_297->atom_0+(list_1 + i_42), memory_order_relaxed);
        bool _S2452;
        if(x_15 != 0U)
        {
            _S2452 = (x_15 - 1U) < id_106;
        }
        else
        {
            _S2452 = false;
        }
        if(_S2452)
        {
            n_11 = n_11 + 1U;
        }
        i_42 = i_42 + 1U;
    }
    return n_11;
}

uint sw_shape_0(uint i_43)
{
    return 2U + 4U * i_43;
}

uint sw_mover_0(uint m_11)
{
    return sw_shape_0(128U) + 14U * m_11;
}

Quat_0 sw_small_turn_0(float3 w_21)
{
    thread Quat_0 _S2453 = quat_of_0(float4(float3(0.5f)  * w_21, 1.0f));
    Quat_0 _S2454 = normalized_1(&_S2453);
    return _S2454;
}

struct SwMotion_0
{
    float3 u_19;
    Quat_0 q_45;
    float3 v_27;
    float3 w_22;
    float t_22;
};

void sw_store_0(uint at_37, const SwMotion_0 thread* m_12, KernelContext_0 thread* kernelContext_298)
{
    *(kernelContext_298->sw_0+at_37) = packed_float4(float4(m_12->u_19, m_12->t_22)) ;
    packed_float4 device* _S2455 = kernelContext_298->sw_0+(at_37 + 1U);
    float4 _S2456 = quat_vec_0(&m_12->q_45);
    *_S2455 = packed_float4(_S2456) ;
    *(kernelContext_298->sw_0+(at_37 + 2U)) = packed_float4(float4(m_12->v_27, 0.0f)) ;
    *(kernelContext_298->sw_0+(at_37 + 3U)) = packed_float4(float4(m_12->w_22, 0.0f)) ;
    return;
}

[[kernel]] void fr_sw_strikers(uint3 id_107 [[thread_position_in_grid]], FractureParams_0 constant* params_112 [[buffer(0)]], atomic<uint> device* atom_112 [[buffer(5)]], uint device* work_112 [[buffer(4)]], uint device* sort_112 [[buffer(11)]], packed_float4 device* loads_112 [[buffer(12)]], packed_float4 device* frames_112 [[buffer(6)]], packed_float4 device* bodies_112 [[buffer(7)]], packed_float4 device* chunks_112 [[buffer(1)]], Record_natural_0 device* manifolds_112 [[buffer(10)]], packed_uint4 device* bonds_113 [[buffer(2)]], uint device* args_112 [[buffer(13)]], uint device* info_112 [[buffer(15)]], ScanParams_0 constant* scan_112 [[buffer(14)]], packed_float4 device* parts_112 [[buffer(3)]], packed_float4 device* colliders_112 [[buffer(8)]], packed_uint4 device* collider_info_112 [[buffer(9)]], packed_float4 device* view_chunks_112 [[buffer(17)]], ViewParams_0 constant* view_112 [[buffer(16)]], packed_float4 device* objects_112 [[buffer(18)]], uint device* shot_bodies_112 [[buffer(20)]], float device* lines_112 [[buffer(19)]], packed_float4 device* geometry_112 [[buffer(21)]], packed_float4 device* shots_112 [[buffer(22)]], packed_float4 device* lp_112 [[buffer(24)]], packed_float4 device* ext_115 [[buffer(23)]], packed_float4 device* engine_contacts_112 [[buffer(25)]], CrushParams_0 constant* crush_112 [[buffer(28)]], packed_float4 device* crush_rw_112 [[buffer(27)]], packed_float4 device* crush_tab_112 [[buffer(26)]], packed_float4 device* sw_112 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_299;
    (&kernelContext_299)->params_0 = params_112;
    (&kernelContext_299)->atom_0 = atom_112;
    (&kernelContext_299)->work_0 = work_112;
    (&kernelContext_299)->sort_0 = sort_112;
    (&kernelContext_299)->loads_0 = loads_112;
    (&kernelContext_299)->frames_0 = frames_112;
    (&kernelContext_299)->bodies_0 = bodies_112;
    (&kernelContext_299)->chunks_0 = chunks_112;
    (&kernelContext_299)->manifolds_0 = manifolds_112;
    (&kernelContext_299)->bonds_0 = bonds_113;
    (&kernelContext_299)->args_0 = args_112;
    (&kernelContext_299)->info_0 = info_112;
    (&kernelContext_299)->scan_0 = scan_112;
    (&kernelContext_299)->parts_0 = parts_112;
    (&kernelContext_299)->colliders_0 = colliders_112;
    (&kernelContext_299)->collider_info_0 = collider_info_112;
    (&kernelContext_299)->view_chunks_0 = view_chunks_112;
    (&kernelContext_299)->view_0 = view_112;
    (&kernelContext_299)->objects_0 = objects_112;
    (&kernelContext_299)->shot_bodies_0 = shot_bodies_112;
    (&kernelContext_299)->lines_0 = lines_112;
    (&kernelContext_299)->geometry_0 = geometry_112;
    (&kernelContext_299)->shots_0 = shots_112;
    (&kernelContext_299)->lp_0 = lp_112;
    (&kernelContext_299)->ext_0 = ext_115;
    (&kernelContext_299)->engine_contacts_0 = engine_contacts_112;
    (&kernelContext_299)->crush_0 = crush_112;
    (&kernelContext_299)->crush_rw_0 = crush_rw_112;
    (&kernelContext_299)->crush_tab_0 = crush_tab_112;
    (&kernelContext_299)->sw_0 = sw_112;
    threadgroup array<uint, int(1024)> g_scan_112;
    (&kernelContext_299)->g_scan_0 = &g_scan_112;
    threadgroup array<float, int(64)> g_il_best_112;
    (&kernelContext_299)->g_il_best_0 = &g_il_best_112;
    threadgroup array<float, int(256)> g_gi_x_112;
    (&kernelContext_299)->g_gi_x_0 = &g_gi_x_112;
    threadgroup array<float, int(256)> g_gi_m_112;
    (&kernelContext_299)->g_gi_m_0 = &g_gi_m_112;
    threadgroup array<uint, int(1280)> g_gi_lo_112;
    (&kernelContext_299)->g_gi_lo_0 = &g_gi_lo_112;
    threadgroup array<uint, int(1280)> g_gi_hi_112;
    (&kernelContext_299)->g_gi_hi_0 = &g_gi_hi_112;
    uint i_44 = id_107.x;
    if(i_44 >= 128U)
    {
        return;
    }
    uint _S2457 = a_sw_0(4U, &kernelContext_299);
    uint _S2458 = atomic_load_explicit((&kernelContext_299)->atom_0+_S2457, memory_order_relaxed);
    float t0_4 = (as_type<float>((~_S2458)));
    float h_15 = (&kernelContext_299)->params_0->sw_h_0;
    float _S2459 = 6.0f * (&kernelContext_299)->params_0->sw_h_0;
    float end_2 = t0_4 + _S2459 * min(ceil(max((&kernelContext_299)->params_0->sw_span_0, (&kernelContext_299)->params_0->dt_0 - t0_4) / _S2459), float((&kernelContext_299)->params_0->sw_steps_0 / 6U));
    if(i_44 == 0U)
    {
        *((&kernelContext_299)->sw_0+int(0)) = packed_float4(float4(h_15, t0_4, end_2, min(end_2 - 0.5f * h_15, (&kernelContext_299)->params_0->dt_0))) ;
        packed_float4 device* _S2460 = (&kernelContext_299)->sw_0+int(1);
        uint _S2461 = a_sw_0(1U, &kernelContext_299);
        uint _S2462 = atomic_load_explicit((&kernelContext_299)->atom_0+_S2461, memory_order_relaxed);
        *_S2460 = packed_float4(float4(0.0f, (as_type<float>((min(_S2462, 128U)))), 0.0f, 0.0f)) ;
    }
    uint _S2463 = a_sw_cols_0(&kernelContext_299);
    uint co_9 = atomic_load_explicit((&kernelContext_299)->atom_0+(_S2463 + i_44), memory_order_relaxed);
    if(co_9 != 0U)
    {
        uint co_10 = co_9 - 1U;
        uint _S2464 = sw_rank_0(_S2463, co_10, &kernelContext_299);
        uint at_38 = sw_shape_0(_S2464);
        uint _S2465 = 4U * co_10;
        uint4 head_1 = (as_type<uint4>((float4(*((&kernelContext_299)->colliders_0+_S2465)) )));
        float4 _S2466 = float4(*((&kernelContext_299)->colliders_0+(_S2465 + 3U))) ;
        float4 b_73 = (as_type<float4>((uint4(*((&kernelContext_299)->collider_info_0+(2U * co_10 + 1U))) )));
        *((&kernelContext_299)->sw_0+at_38) = packed_float4(float4(from_rubble_0((float4(*((&kernelContext_299)->colliders_0+(_S2465 + 1U))) ).xyz), _S2466.x)) ;
        packed_float4 device* _S2467 = (&kernelContext_299)->sw_0+(at_38 + 1U);
        thread Quat_0 _S2468 = quat_of_0(float4(*((&kernelContext_299)->colliders_0+(_S2465 + 2U))) );
        Quat_0 _S2469 = rot_from_rubble_0(&_S2468);
        thread Quat_0 _S2470 = _S2469;
        float4 _S2471 = quat_vec_0(&_S2470);
        *_S2467 = packed_float4(_S2471) ;
        *((&kernelContext_299)->sw_0+(at_38 + 2U)) = packed_float4(float4(abs(from_rubble_0(_S2466.xyz)), (as_type<float>((head_1.y))))) ;
        packed_float4 device* _S2472 = (&kernelContext_299)->sw_0+(at_38 + 3U);
        uint _S2473 = a_sw_obs_0(&kernelContext_299);
        uint _S2474 = sw_rank_0(_S2473, head_1.x, &kernelContext_299);
        *_S2472 = packed_float4(float4((as_type<float>((_S2474))), b_73.y, 0.0f, 0.0f)) ;
        uint _S2475 = a_sw_col_0(co_10, &kernelContext_299);
        atomic<uint> device* _S2476 = (&kernelContext_299)->atom_0+_S2475;
        uint _S2477 = sw_rank_0(_S2463, co_10, &kernelContext_299);
        atomic_store_explicit(_S2476, _S2477 + 1U, memory_order_relaxed);
    }
    uint _S2478 = a_sw_obs_0(&kernelContext_299);
    uint ob_9 = atomic_load_explicit((&kernelContext_299)->atom_0+(_S2478 + i_44), memory_order_relaxed);
    if(ob_9 != 0U)
    {
        uint ob_10 = ob_9 - 1U;
        uint _S2479 = sw_rank_0(_S2478, ob_10, &kernelContext_299);
        uint at_39 = sw_mover_0(_S2479);
        uint from_3 = 7U * ob_10;
        float3 inv_5 = (float4(*((&kernelContext_299)->bodies_0+(from_3 + 2U))) ).xyz;
        float3 v_28 = from_rubble_0((float4(*((&kernelContext_299)->bodies_0+(from_3 + 3U))) ).xyz);
        float3 w_23 = from_rubble_0((float4(*((&kernelContext_299)->bodies_0+(from_3 + 4U))) ).xyz);
        *((&kernelContext_299)->sw_0+at_39) = packed_float4(float4(from_rubble_0((float4(*((&kernelContext_299)->bodies_0+from_3)) ).xyz), (float4(*((&kernelContext_299)->bodies_0+from_3)) ).w)) ;
        *((&kernelContext_299)->sw_0+(at_39 + 1U)) = packed_float4(float4(inv_5.x, inv_5.z, inv_5.y, (as_type<float>((ob_10))))) ;
        packed_float4 device* _S2480 = (&kernelContext_299)->sw_0+(at_39 + 2U);
        thread Quat_0 _S2481 = quat_of_0(float4(*((&kernelContext_299)->bodies_0+(from_3 + 1U))) );
        Quat_0 _S2482 = rot_from_rubble_0(&_S2481);
        thread Quat_0 _S2483 = _S2482;
        float4 _S2484 = quat_vec_0(&_S2483);
        *_S2480 = packed_float4(_S2484) ;
        *((&kernelContext_299)->sw_0+(at_39 + 3U)) = packed_float4(float4(v_28, 0.0f)) ;
        thread SwMotion_0 m_13;
        float _S2485 = t0_4 - h_15;
        float3 _S2486 = float3(_S2485) ;
        (&m_13)->u_19 = v_28 * _S2486;
        (&m_13)->q_45 = sw_small_turn_0(w_23 * _S2486);
        (&m_13)->v_27 = v_28;
        (&m_13)->w_22 = w_23;
        (&m_13)->t_22 = _S2485;
        uint _S2487 = at_39 + 4U;
        thread SwMotion_0 _S2488 = m_13;
        sw_store_0(_S2487, &_S2488, &kernelContext_299);
        uint _S2489 = at_39 + 8U;
        thread SwMotion_0 _S2490 = m_13;
        sw_store_0(_S2489, &_S2490, &kernelContext_299);
        float3 _S2491 = float3(t0_4) ;
        *((&kernelContext_299)->sw_0+(at_39 + 12U)) = packed_float4(float4(v_28 * _S2491, 0.0f)) ;
        packed_float4 device* _S2492 = (&kernelContext_299)->sw_0+(at_39 + 13U);
        thread Quat_0 _S2493 = sw_small_turn_0(w_23 * _S2491);
        float4 _S2494 = quat_vec_0(&_S2493);
        *_S2492 = packed_float4(_S2494) ;
    }
    return;
}

uint a_sw_mask_0(uint i_45, KernelContext_0 thread* kernelContext_300)
{
    uint _S2495 = a_sw_1(16U + 4U * i_45, kernelContext_300);
    return _S2495;
}

uint a_sw_mu_0(KernelContext_0 thread* kernelContext_301)
{
    uint _S2496 = a_sw_obs_1(kernelContext_301);
    return _S2496 + 128U;
}

uint a_sw_mu_1(KernelContext_0 thread* kernelContext_302)
{
    uint _S2497 = a_sw_obs_1(kernelContext_302);
    return _S2497 + 128U;
}

[[kernel]] void fr_sw_mask(uint3 id_108 [[thread_position_in_grid]], FractureParams_0 constant* params_113 [[buffer(0)]], atomic<uint> device* atom_113 [[buffer(5)]], uint device* work_113 [[buffer(4)]], uint device* sort_113 [[buffer(11)]], packed_float4 device* loads_113 [[buffer(12)]], packed_float4 device* frames_113 [[buffer(6)]], packed_float4 device* bodies_113 [[buffer(7)]], packed_float4 device* chunks_113 [[buffer(1)]], Record_natural_0 device* manifolds_113 [[buffer(10)]], packed_uint4 device* bonds_114 [[buffer(2)]], uint device* args_113 [[buffer(13)]], uint device* info_113 [[buffer(15)]], ScanParams_0 constant* scan_113 [[buffer(14)]], packed_float4 device* parts_113 [[buffer(3)]], packed_float4 device* colliders_113 [[buffer(8)]], packed_uint4 device* collider_info_113 [[buffer(9)]], packed_float4 device* view_chunks_113 [[buffer(17)]], ViewParams_0 constant* view_113 [[buffer(16)]], packed_float4 device* objects_113 [[buffer(18)]], uint device* shot_bodies_113 [[buffer(20)]], float device* lines_113 [[buffer(19)]], packed_float4 device* geometry_113 [[buffer(21)]], packed_float4 device* shots_113 [[buffer(22)]], packed_float4 device* lp_113 [[buffer(24)]], packed_float4 device* ext_116 [[buffer(23)]], packed_float4 device* engine_contacts_113 [[buffer(25)]], CrushParams_0 constant* crush_113 [[buffer(28)]], packed_float4 device* crush_rw_113 [[buffer(27)]], packed_float4 device* crush_tab_113 [[buffer(26)]], packed_float4 device* sw_113 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_303;
    (&kernelContext_303)->params_0 = params_113;
    (&kernelContext_303)->atom_0 = atom_113;
    (&kernelContext_303)->work_0 = work_113;
    (&kernelContext_303)->sort_0 = sort_113;
    (&kernelContext_303)->loads_0 = loads_113;
    (&kernelContext_303)->frames_0 = frames_113;
    (&kernelContext_303)->bodies_0 = bodies_113;
    (&kernelContext_303)->chunks_0 = chunks_113;
    (&kernelContext_303)->manifolds_0 = manifolds_113;
    (&kernelContext_303)->bonds_0 = bonds_114;
    (&kernelContext_303)->args_0 = args_113;
    (&kernelContext_303)->info_0 = info_113;
    (&kernelContext_303)->scan_0 = scan_113;
    (&kernelContext_303)->parts_0 = parts_113;
    (&kernelContext_303)->colliders_0 = colliders_113;
    (&kernelContext_303)->collider_info_0 = collider_info_113;
    (&kernelContext_303)->view_chunks_0 = view_chunks_113;
    (&kernelContext_303)->view_0 = view_113;
    (&kernelContext_303)->objects_0 = objects_113;
    (&kernelContext_303)->shot_bodies_0 = shot_bodies_113;
    (&kernelContext_303)->lines_0 = lines_113;
    (&kernelContext_303)->geometry_0 = geometry_113;
    (&kernelContext_303)->shots_0 = shots_113;
    (&kernelContext_303)->lp_0 = lp_113;
    (&kernelContext_303)->ext_0 = ext_116;
    (&kernelContext_303)->engine_contacts_0 = engine_contacts_113;
    (&kernelContext_303)->crush_0 = crush_113;
    (&kernelContext_303)->crush_rw_0 = crush_rw_113;
    (&kernelContext_303)->crush_tab_0 = crush_tab_113;
    (&kernelContext_303)->sw_0 = sw_113;
    threadgroup array<uint, int(1024)> g_scan_113;
    (&kernelContext_303)->g_scan_0 = &g_scan_113;
    threadgroup array<float, int(64)> g_il_best_113;
    (&kernelContext_303)->g_il_best_0 = &g_il_best_113;
    threadgroup array<float, int(256)> g_gi_x_113;
    (&kernelContext_303)->g_gi_x_0 = &g_gi_x_113;
    threadgroup array<float, int(256)> g_gi_m_113;
    (&kernelContext_303)->g_gi_m_0 = &g_gi_m_113;
    threadgroup array<uint, int(1280)> g_gi_lo_113;
    (&kernelContext_303)->g_gi_lo_0 = &g_gi_lo_113;
    threadgroup array<uint, int(1280)> g_gi_hi_113;
    (&kernelContext_303)->g_gi_hi_0 = &g_gi_hi_113;
    uint r_42 = id_108.x;
    uint _S2498 = cs_rows_0(&kernelContext_303);
    if(r_42 >= _S2498)
    {
        return;
    }
    uint side_11 = 0U;
    for(;;)
    {
        if(side_11 < 2U)
        {
        }
        else
        {
            break;
        }
        thread uint k_95;
        thread uint s_52;
        thread uint ob_11;
        thread uint co_11;
        thread float3 p_29;
        thread float3 u_20;
        thread float v_29;
        thread float m_eff_11;
        thread float t_in_12;
        bool _S2499 = cs_side_0(r_42, side_11, &k_95, &s_52, &ob_11, &co_11, &p_29, &u_20, &v_29, &m_eff_11, &t_in_12, &kernelContext_303);
        if(!_S2499)
        {
            side_11 = side_11 + 1U;
            continue;
        }
        uint _S2500 = a_sw_col_0(co_11, &kernelContext_303);
        uint shape_0 = atomic_load_explicit((&kernelContext_303)->atom_0+_S2500, memory_order_relaxed);
        uint _S2501 = a_sw_slot_0(s_52, &kernelContext_303);
        uint slot_11 = atomic_load_explicit((&kernelContext_303)->atom_0+_S2501, memory_order_relaxed);
        bool _S2502;
        if(shape_0 == 0U)
        {
            _S2502 = true;
        }
        else
        {
            _S2502 = slot_11 == 0U;
        }
        if(_S2502)
        {
            side_11 = side_11 + 1U;
            continue;
        }
        uint shape_1 = shape_0 - 1U;
        uint _S2503 = a_sw_mask_0(slot_11 - 1U, &kernelContext_303);
        uint _S2504 = 1U << (shape_1 % 32U);
        uint _S2505 = atomic_fetch_or_explicit((&kernelContext_303)->atom_0+(_S2503 + shape_1 / 32U), _S2504, memory_order_relaxed);
        uint _S2506 = a_sw_mask_0(256U, &kernelContext_303);
        uint _S2507 = atomic_fetch_or_explicit((&kernelContext_303)->atom_0+(_S2506 + shape_1 / 32U), _S2504, memory_order_relaxed);
        uint _S2508 = a_sw_mu_0(&kernelContext_303);
        atomic<uint> device* _S2509 = (&kernelContext_303)->atom_0+(_S2508 + shape_1);
        uint _S2510 = cs_row_0(r_42, &kernelContext_303);
        uint _S2511 = atomic_fetch_max_explicit(_S2509, (as_type<uint>((max((float4(*((&kernelContext_303)->engine_contacts_0+(_S2510 + 3U))) ).w, 0.0f)))), memory_order_relaxed);
        side_11 = side_11 + 1U;
    }
    return;
}

bool sw_between_0(uint r_43, uint thread* row_1, uint2 thread* k_96, KernelContext_0 thread* kernelContext_304)
{
    *k_96 = uint2(4294967295U) ;
    uint _S2512 = cs_row_0(r_43, kernelContext_304);
    *row_1 = _S2512;
    uint _S2513 = cs_rows_0(kernelContext_304);
    if(r_43 >= _S2513)
    {
        return false;
    }
    uint4 ids_4 = (as_type<uint4>((float4(*(kernelContext_304->engine_contacts_0+*row_1)) )));
    if((ids_4.w) == 0U)
    {
        return false;
    }
    uint _S2514 = (uint4(*(kernelContext_304->collider_info_0+2U * ids_4.x)) ).x;
    *k_96 = uint2(_S2514, (uint4(*(kernelContext_304->collider_info_0+2U * ids_4.y)) ).x);
    bool _S2515;
    if(_S2514 < (kernelContext_304->params_0->chunk_count_0))
    {
        _S2515 = ((*k_96).y) < (kernelContext_304->params_0->chunk_count_0);
    }
    else
    {
        _S2515 = false;
    }
    if(_S2515)
    {
        uint _S2516 = body_of_0((*k_96).x, kernelContext_304);
        uint _S2517 = body_of_0((*k_96).y, kernelContext_304);
        _S2515 = _S2516 != _S2517;
    }
    else
    {
        _S2515 = false;
    }
    return _S2515;
}

[[kernel]] void fr_sw_reach(uint3 id_109 [[thread_position_in_grid]], FractureParams_0 constant* params_114 [[buffer(0)]], atomic<uint> device* atom_114 [[buffer(5)]], uint device* work_114 [[buffer(4)]], uint device* sort_114 [[buffer(11)]], packed_float4 device* loads_114 [[buffer(12)]], packed_float4 device* frames_114 [[buffer(6)]], packed_float4 device* bodies_114 [[buffer(7)]], packed_float4 device* chunks_114 [[buffer(1)]], Record_natural_0 device* manifolds_114 [[buffer(10)]], packed_uint4 device* bonds_115 [[buffer(2)]], uint device* args_114 [[buffer(13)]], uint device* info_114 [[buffer(15)]], ScanParams_0 constant* scan_114 [[buffer(14)]], packed_float4 device* parts_114 [[buffer(3)]], packed_float4 device* colliders_114 [[buffer(8)]], packed_uint4 device* collider_info_114 [[buffer(9)]], packed_float4 device* view_chunks_114 [[buffer(17)]], ViewParams_0 constant* view_114 [[buffer(16)]], packed_float4 device* objects_114 [[buffer(18)]], uint device* shot_bodies_114 [[buffer(20)]], float device* lines_114 [[buffer(19)]], packed_float4 device* geometry_114 [[buffer(21)]], packed_float4 device* shots_114 [[buffer(22)]], packed_float4 device* lp_114 [[buffer(24)]], packed_float4 device* ext_117 [[buffer(23)]], packed_float4 device* engine_contacts_114 [[buffer(25)]], CrushParams_0 constant* crush_114 [[buffer(28)]], packed_float4 device* crush_rw_114 [[buffer(27)]], packed_float4 device* crush_tab_114 [[buffer(26)]], packed_float4 device* sw_114 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_305;
    (&kernelContext_305)->params_0 = params_114;
    (&kernelContext_305)->atom_0 = atom_114;
    (&kernelContext_305)->work_0 = work_114;
    (&kernelContext_305)->sort_0 = sort_114;
    (&kernelContext_305)->loads_0 = loads_114;
    (&kernelContext_305)->frames_0 = frames_114;
    (&kernelContext_305)->bodies_0 = bodies_114;
    (&kernelContext_305)->chunks_0 = chunks_114;
    (&kernelContext_305)->manifolds_0 = manifolds_114;
    (&kernelContext_305)->bonds_0 = bonds_115;
    (&kernelContext_305)->args_0 = args_114;
    (&kernelContext_305)->info_0 = info_114;
    (&kernelContext_305)->scan_0 = scan_114;
    (&kernelContext_305)->parts_0 = parts_114;
    (&kernelContext_305)->colliders_0 = colliders_114;
    (&kernelContext_305)->collider_info_0 = collider_info_114;
    (&kernelContext_305)->view_chunks_0 = view_chunks_114;
    (&kernelContext_305)->view_0 = view_114;
    (&kernelContext_305)->objects_0 = objects_114;
    (&kernelContext_305)->shot_bodies_0 = shot_bodies_114;
    (&kernelContext_305)->lines_0 = lines_114;
    (&kernelContext_305)->geometry_0 = geometry_114;
    (&kernelContext_305)->shots_0 = shots_114;
    (&kernelContext_305)->lp_0 = lp_114;
    (&kernelContext_305)->ext_0 = ext_117;
    (&kernelContext_305)->engine_contacts_0 = engine_contacts_114;
    (&kernelContext_305)->crush_0 = crush_114;
    (&kernelContext_305)->crush_rw_0 = crush_rw_114;
    (&kernelContext_305)->crush_tab_0 = crush_tab_114;
    (&kernelContext_305)->sw_0 = sw_114;
    threadgroup array<uint, int(1024)> g_scan_114;
    (&kernelContext_305)->g_scan_0 = &g_scan_114;
    threadgroup array<float, int(64)> g_il_best_114;
    (&kernelContext_305)->g_il_best_0 = &g_il_best_114;
    threadgroup array<float, int(256)> g_gi_x_114;
    (&kernelContext_305)->g_gi_x_0 = &g_gi_x_114;
    threadgroup array<float, int(256)> g_gi_m_114;
    (&kernelContext_305)->g_gi_m_0 = &g_gi_m_114;
    threadgroup array<uint, int(1280)> g_gi_lo_114;
    (&kernelContext_305)->g_gi_lo_0 = &g_gi_lo_114;
    threadgroup array<uint, int(1280)> g_gi_hi_114;
    (&kernelContext_305)->g_gi_hi_0 = &g_gi_hi_114;
    thread uint row_2;
    thread uint2 k_97;
    bool _S2518 = sw_between_0(id_109.x, &row_2, &k_97, &kernelContext_305);
    if(!_S2518)
    {
        return;
    }
    uint side_12 = 0U;
    for(;;)
    {
        if(side_12 < 2U)
        {
        }
        else
        {
            break;
        }
        uint _S2519 = body_of_0(k_97[side_12], &kernelContext_305);
        uint _S2520 = a_sw_slot_0(_S2519, &kernelContext_305);
        uint slot_12 = atomic_load_explicit((&kernelContext_305)->atom_0+_S2520, memory_order_relaxed);
        uint _S2521 = body_of_0(k_97[1U - side_12], &kernelContext_305);
        bool _S2522;
        if(slot_12 == 0U)
        {
            _S2522 = true;
        }
        else
        {
            _S2522 = (slot_12 & 1073741824U) != 0U;
        }
        bool _S2523;
        if(_S2522)
        {
            _S2523 = true;
        }
        else
        {
            uint _S2524 = a_sw_slot_0(_S2521, &kernelContext_305);
            uint _S2525 = atomic_fetch_or_explicit((&kernelContext_305)->atom_0+_S2524, 1073741824U, memory_order_relaxed);
            _S2523 = _S2525 != 0U;
        }
        if(_S2523)
        {
            side_12 = side_12 + 1U;
            continue;
        }
        uint _S2526 = a_cs_0(_S2521, &kernelContext_305);
        atomic_store_explicit((&kernelContext_305)->atom_0+(_S2526 + 1U), k_97[1U - side_12] + 1U, memory_order_relaxed);
        uint _S2527 = atomic_exchange_explicit((&kernelContext_305)->atom_0+(_S2526 + 8U), 1U, memory_order_relaxed);
        if(_S2527 == 0U)
        {
            uint _S2528 = w_cs_bodies_0(&kernelContext_305);
            uint _S2529 = a_counters_1(&kernelContext_305);
            uint _S2530 = atomic_fetch_add_explicit((&kernelContext_305)->atom_0+(_S2529 + 18U), 1U, memory_order_relaxed);
            *((&kernelContext_305)->work_0+(_S2528 + _S2530)) = _S2521;
        }
        side_12 = side_12 + 1U;
    }
    return;
}

[[kernel]] void fr_sw_index(uint3 id_110 [[thread_position_in_grid]], FractureParams_0 constant* params_115 [[buffer(0)]], atomic<uint> device* atom_115 [[buffer(5)]], uint device* work_115 [[buffer(4)]], uint device* sort_115 [[buffer(11)]], packed_float4 device* loads_115 [[buffer(12)]], packed_float4 device* frames_115 [[buffer(6)]], packed_float4 device* bodies_115 [[buffer(7)]], packed_float4 device* chunks_115 [[buffer(1)]], Record_natural_0 device* manifolds_115 [[buffer(10)]], packed_uint4 device* bonds_116 [[buffer(2)]], uint device* args_115 [[buffer(13)]], uint device* info_115 [[buffer(15)]], ScanParams_0 constant* scan_115 [[buffer(14)]], packed_float4 device* parts_115 [[buffer(3)]], packed_float4 device* colliders_115 [[buffer(8)]], packed_uint4 device* collider_info_115 [[buffer(9)]], packed_float4 device* view_chunks_115 [[buffer(17)]], ViewParams_0 constant* view_115 [[buffer(16)]], packed_float4 device* objects_115 [[buffer(18)]], uint device* shot_bodies_115 [[buffer(20)]], float device* lines_115 [[buffer(19)]], packed_float4 device* geometry_115 [[buffer(21)]], packed_float4 device* shots_115 [[buffer(22)]], packed_float4 device* lp_115 [[buffer(24)]], packed_float4 device* ext_118 [[buffer(23)]], packed_float4 device* engine_contacts_115 [[buffer(25)]], CrushParams_0 constant* crush_115 [[buffer(28)]], packed_float4 device* crush_rw_115 [[buffer(27)]], packed_float4 device* crush_tab_115 [[buffer(26)]], packed_float4 device* sw_115 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_306;
    (&kernelContext_306)->params_0 = params_115;
    (&kernelContext_306)->atom_0 = atom_115;
    (&kernelContext_306)->work_0 = work_115;
    (&kernelContext_306)->sort_0 = sort_115;
    (&kernelContext_306)->loads_0 = loads_115;
    (&kernelContext_306)->frames_0 = frames_115;
    (&kernelContext_306)->bodies_0 = bodies_115;
    (&kernelContext_306)->chunks_0 = chunks_115;
    (&kernelContext_306)->manifolds_0 = manifolds_115;
    (&kernelContext_306)->bonds_0 = bonds_116;
    (&kernelContext_306)->args_0 = args_115;
    (&kernelContext_306)->info_0 = info_115;
    (&kernelContext_306)->scan_0 = scan_115;
    (&kernelContext_306)->parts_0 = parts_115;
    (&kernelContext_306)->colliders_0 = colliders_115;
    (&kernelContext_306)->collider_info_0 = collider_info_115;
    (&kernelContext_306)->view_chunks_0 = view_chunks_115;
    (&kernelContext_306)->view_0 = view_115;
    (&kernelContext_306)->objects_0 = objects_115;
    (&kernelContext_306)->shot_bodies_0 = shot_bodies_115;
    (&kernelContext_306)->lines_0 = lines_115;
    (&kernelContext_306)->geometry_0 = geometry_115;
    (&kernelContext_306)->shots_0 = shots_115;
    (&kernelContext_306)->lp_0 = lp_115;
    (&kernelContext_306)->ext_0 = ext_118;
    (&kernelContext_306)->engine_contacts_0 = engine_contacts_115;
    (&kernelContext_306)->crush_0 = crush_115;
    (&kernelContext_306)->crush_rw_0 = crush_rw_115;
    (&kernelContext_306)->crush_tab_0 = crush_tab_115;
    (&kernelContext_306)->sw_0 = sw_115;
    threadgroup array<uint, int(1024)> g_scan_115;
    (&kernelContext_306)->g_scan_0 = &g_scan_115;
    threadgroup array<float, int(64)> g_il_best_115;
    (&kernelContext_306)->g_il_best_0 = &g_il_best_115;
    threadgroup array<float, int(256)> g_gi_x_115;
    (&kernelContext_306)->g_gi_x_0 = &g_gi_x_115;
    threadgroup array<float, int(256)> g_gi_m_115;
    (&kernelContext_306)->g_gi_m_0 = &g_gi_m_115;
    threadgroup array<uint, int(1280)> g_gi_lo_115;
    (&kernelContext_306)->g_gi_lo_0 = &g_gi_lo_115;
    threadgroup array<uint, int(1280)> g_gi_hi_115;
    (&kernelContext_306)->g_gi_hi_0 = &g_gi_hi_115;
    uint _S2531 = id_110.x;
    uint _S2532 = a_counters_1(&kernelContext_306);
    uint _S2533 = atomic_load_explicit((&kernelContext_306)->atom_0+(_S2532 + 19U), memory_order_relaxed);
    if(_S2531 < _S2533)
    {
        uint _S2534 = w_carry_0(&kernelContext_306);
        uint _S2535 = w_cs_list_0(&kernelContext_306);
        *((&kernelContext_306)->work_0+(_S2534 + *((&kernelContext_306)->work_0+(_S2535 + _S2531)))) = _S2531 + 1U;
    }
    return;
}

uint a_sw_rep_0(uint s_53, KernelContext_0 thread* kernelContext_307)
{
    uint _S2536 = a_sw_slot_0(kernelContext_307->params_0->body_count_0, kernelContext_307);
    return _S2536 + s_53;
}

uint a_sw_sum_0(uint j_28, KernelContext_0 thread* kernelContext_308)
{
    uint _S2537 = a_sw_rep_0(kernelContext_308->params_0->body_count_0, kernelContext_308);
    return _S2537 + 34U * j_28;
}

[[kernel]] void fr_sw_touches(uint3 id_111 [[thread_position_in_grid]], FractureParams_0 constant* params_116 [[buffer(0)]], atomic<uint> device* atom_116 [[buffer(5)]], uint device* work_116 [[buffer(4)]], uint device* sort_116 [[buffer(11)]], packed_float4 device* loads_116 [[buffer(12)]], packed_float4 device* frames_116 [[buffer(6)]], packed_float4 device* bodies_116 [[buffer(7)]], packed_float4 device* chunks_116 [[buffer(1)]], Record_natural_0 device* manifolds_116 [[buffer(10)]], packed_uint4 device* bonds_117 [[buffer(2)]], uint device* args_116 [[buffer(13)]], uint device* info_116 [[buffer(15)]], ScanParams_0 constant* scan_116 [[buffer(14)]], packed_float4 device* parts_116 [[buffer(3)]], packed_float4 device* colliders_116 [[buffer(8)]], packed_uint4 device* collider_info_116 [[buffer(9)]], packed_float4 device* view_chunks_116 [[buffer(17)]], ViewParams_0 constant* view_116 [[buffer(16)]], packed_float4 device* objects_116 [[buffer(18)]], uint device* shot_bodies_116 [[buffer(20)]], float device* lines_116 [[buffer(19)]], packed_float4 device* geometry_116 [[buffer(21)]], packed_float4 device* shots_116 [[buffer(22)]], packed_float4 device* lp_116 [[buffer(24)]], packed_float4 device* ext_119 [[buffer(23)]], packed_float4 device* engine_contacts_116 [[buffer(25)]], CrushParams_0 constant* crush_116 [[buffer(28)]], packed_float4 device* crush_rw_116 [[buffer(27)]], packed_float4 device* crush_tab_116 [[buffer(26)]], packed_float4 device* sw_116 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_309;
    (&kernelContext_309)->params_0 = params_116;
    (&kernelContext_309)->atom_0 = atom_116;
    (&kernelContext_309)->work_0 = work_116;
    (&kernelContext_309)->sort_0 = sort_116;
    (&kernelContext_309)->loads_0 = loads_116;
    (&kernelContext_309)->frames_0 = frames_116;
    (&kernelContext_309)->bodies_0 = bodies_116;
    (&kernelContext_309)->chunks_0 = chunks_116;
    (&kernelContext_309)->manifolds_0 = manifolds_116;
    (&kernelContext_309)->bonds_0 = bonds_117;
    (&kernelContext_309)->args_0 = args_116;
    (&kernelContext_309)->info_0 = info_116;
    (&kernelContext_309)->scan_0 = scan_116;
    (&kernelContext_309)->parts_0 = parts_116;
    (&kernelContext_309)->colliders_0 = colliders_116;
    (&kernelContext_309)->collider_info_0 = collider_info_116;
    (&kernelContext_309)->view_chunks_0 = view_chunks_116;
    (&kernelContext_309)->view_0 = view_116;
    (&kernelContext_309)->objects_0 = objects_116;
    (&kernelContext_309)->shot_bodies_0 = shot_bodies_116;
    (&kernelContext_309)->lines_0 = lines_116;
    (&kernelContext_309)->geometry_0 = geometry_116;
    (&kernelContext_309)->shots_0 = shots_116;
    (&kernelContext_309)->lp_0 = lp_116;
    (&kernelContext_309)->ext_0 = ext_119;
    (&kernelContext_309)->engine_contacts_0 = engine_contacts_116;
    (&kernelContext_309)->crush_0 = crush_116;
    (&kernelContext_309)->crush_rw_0 = crush_rw_116;
    (&kernelContext_309)->crush_tab_0 = crush_tab_116;
    (&kernelContext_309)->sw_0 = sw_116;
    threadgroup array<uint, int(1024)> g_scan_116;
    (&kernelContext_309)->g_scan_0 = &g_scan_116;
    threadgroup array<float, int(64)> g_il_best_116;
    (&kernelContext_309)->g_il_best_0 = &g_il_best_116;
    threadgroup array<float, int(256)> g_gi_x_116;
    (&kernelContext_309)->g_gi_x_0 = &g_gi_x_116;
    threadgroup array<float, int(256)> g_gi_m_116;
    (&kernelContext_309)->g_gi_m_0 = &g_gi_m_116;
    threadgroup array<uint, int(1280)> g_gi_lo_116;
    (&kernelContext_309)->g_gi_lo_0 = &g_gi_lo_116;
    threadgroup array<uint, int(1280)> g_gi_hi_116;
    (&kernelContext_309)->g_gi_hi_0 = &g_gi_hi_116;
    thread uint row_3;
    thread uint2 k_98;
    bool _S2538 = sw_between_0(id_111.x, &row_3, &k_98, &kernelContext_309);
    if(!_S2538)
    {
        return;
    }
    uint _S2539 = w_carry_0(&kernelContext_309);
    uint device* _S2540 = (&kernelContext_309)->work_0+(_S2539 + k_98.x);
    uint _S2541 = *_S2540;
    uint _S2542 = *((&kernelContext_309)->work_0+(_S2539 + k_98.y));
    bool _S2543;
    if((*_S2540) == 0U)
    {
        _S2543 = true;
    }
    else
    {
        _S2543 = _S2542 == 0U;
    }
    if(_S2543)
    {
        _S2543 = true;
    }
    else
    {
        _S2543 = (max(_S2541, _S2542)) > ((&kernelContext_309)->params_0->sw_pieces_0);
    }
    if(_S2543)
    {
        return;
    }
    uint _S2544 = a_sw_sum_0(_S2541 - 1U, &kernelContext_309);
    uint _S2545 = atomic_fetch_add_explicit((&kernelContext_309)->atom_0+(_S2544 + 34U - 2U), 1U, memory_order_relaxed);
    uint _S2546 = a_sw_sum_0(_S2542 - 1U, &kernelContext_309);
    uint _S2547 = atomic_fetch_add_explicit((&kernelContext_309)->atom_0+(_S2546 + 34U - 2U), 1U, memory_order_relaxed);
    return;
}

bool sw_joined_0(uint k_99, uint i_46, KernelContext_0 thread* kernelContext_310)
{
    uint _S2548 = w_alive_0(kernelContext_310);
    bool _S2549;
    if((*(kernelContext_310->work_0+(_S2548 + i_46))) != 0U)
    {
        _S2549 = true;
    }
    else
    {
        uint _S2550;
        if(((uint4(*(kernelContext_310->bonds_0+i_46)) ).x) == k_99)
        {
            _S2550 = (uint4(*(kernelContext_310->bonds_0+i_46)) ).y;
        }
        else
        {
            _S2550 = (uint4(*(kernelContext_310->bonds_0+i_46)) ).x;
        }
        uint _S2551 = body_of_0(_S2550, kernelContext_310);
        uint _S2552 = body_of_0(k_99, kernelContext_310);
        _S2549 = _S2551 == _S2552;
    }
    return _S2549;
}

uint sw_piece_0(uint j_29)
{
    return sw_mover_0(128U) + 16U * j_29;
}

uint sw_side_0(uint e_16, KernelContext_0 thread* kernelContext_311)
{
    return sw_piece_0(kernelContext_311->params_0->sw_pieces_0) + 11U * e_16;
}

[[kernel]] void fr_sw_pack(uint3 id_112 [[thread_position_in_grid]], FractureParams_0 constant* params_117 [[buffer(0)]], atomic<uint> device* atom_117 [[buffer(5)]], uint device* work_117 [[buffer(4)]], uint device* sort_117 [[buffer(11)]], packed_float4 device* loads_117 [[buffer(12)]], packed_float4 device* frames_117 [[buffer(6)]], packed_float4 device* bodies_117 [[buffer(7)]], packed_float4 device* chunks_117 [[buffer(1)]], Record_natural_0 device* manifolds_117 [[buffer(10)]], packed_uint4 device* bonds_118 [[buffer(2)]], uint device* args_117 [[buffer(13)]], uint device* info_117 [[buffer(15)]], ScanParams_0 constant* scan_117 [[buffer(14)]], packed_float4 device* parts_117 [[buffer(3)]], packed_float4 device* colliders_117 [[buffer(8)]], packed_uint4 device* collider_info_117 [[buffer(9)]], packed_float4 device* view_chunks_117 [[buffer(17)]], ViewParams_0 constant* view_117 [[buffer(16)]], packed_float4 device* objects_117 [[buffer(18)]], uint device* shot_bodies_117 [[buffer(20)]], float device* lines_117 [[buffer(19)]], packed_float4 device* geometry_117 [[buffer(21)]], packed_float4 device* shots_117 [[buffer(22)]], packed_float4 device* lp_117 [[buffer(24)]], packed_float4 device* ext_120 [[buffer(23)]], packed_float4 device* engine_contacts_117 [[buffer(25)]], CrushParams_0 constant* crush_117 [[buffer(28)]], packed_float4 device* crush_rw_117 [[buffer(27)]], packed_float4 device* crush_tab_117 [[buffer(26)]], packed_float4 device* sw_117 [[buffer(29)]])
{
    uint f_21;
    thread KernelContext_0 kernelContext_312;
    (&kernelContext_312)->params_0 = params_117;
    (&kernelContext_312)->atom_0 = atom_117;
    (&kernelContext_312)->work_0 = work_117;
    (&kernelContext_312)->sort_0 = sort_117;
    (&kernelContext_312)->loads_0 = loads_117;
    (&kernelContext_312)->frames_0 = frames_117;
    (&kernelContext_312)->bodies_0 = bodies_117;
    (&kernelContext_312)->chunks_0 = chunks_117;
    (&kernelContext_312)->manifolds_0 = manifolds_117;
    (&kernelContext_312)->bonds_0 = bonds_118;
    (&kernelContext_312)->args_0 = args_117;
    (&kernelContext_312)->info_0 = info_117;
    (&kernelContext_312)->scan_0 = scan_117;
    (&kernelContext_312)->parts_0 = parts_117;
    (&kernelContext_312)->colliders_0 = colliders_117;
    (&kernelContext_312)->collider_info_0 = collider_info_117;
    (&kernelContext_312)->view_chunks_0 = view_chunks_117;
    (&kernelContext_312)->view_0 = view_117;
    (&kernelContext_312)->objects_0 = objects_117;
    (&kernelContext_312)->shot_bodies_0 = shot_bodies_117;
    (&kernelContext_312)->lines_0 = lines_117;
    (&kernelContext_312)->geometry_0 = geometry_117;
    (&kernelContext_312)->shots_0 = shots_117;
    (&kernelContext_312)->lp_0 = lp_117;
    (&kernelContext_312)->ext_0 = ext_120;
    (&kernelContext_312)->engine_contacts_0 = engine_contacts_117;
    (&kernelContext_312)->crush_0 = crush_117;
    (&kernelContext_312)->crush_rw_0 = crush_rw_117;
    (&kernelContext_312)->crush_tab_0 = crush_tab_117;
    (&kernelContext_312)->sw_0 = sw_117;
    threadgroup array<uint, int(1024)> g_scan_117;
    (&kernelContext_312)->g_scan_0 = &g_scan_117;
    threadgroup array<float, int(64)> g_il_best_117;
    (&kernelContext_312)->g_il_best_0 = &g_il_best_117;
    threadgroup array<float, int(256)> g_gi_x_117;
    (&kernelContext_312)->g_gi_x_0 = &g_gi_x_117;
    threadgroup array<float, int(256)> g_gi_m_117;
    (&kernelContext_312)->g_gi_m_0 = &g_gi_m_117;
    threadgroup array<uint, int(1280)> g_gi_lo_117;
    (&kernelContext_312)->g_gi_lo_0 = &g_gi_lo_117;
    threadgroup array<uint, int(1280)> g_gi_hi_117;
    (&kernelContext_312)->g_gi_hi_0 = &g_gi_hi_117;
    uint j_30 = id_112.x;
    uint _S2553 = a_counters_1(&kernelContext_312);
    uint _S2554 = atomic_load_explicit((&kernelContext_312)->atom_0+(_S2553 + 19U), memory_order_relaxed);
    bool _S2555;
    if(j_30 >= _S2554)
    {
        _S2555 = true;
    }
    else
    {
        _S2555 = j_30 >= ((&kernelContext_312)->params_0->sw_pieces_0);
    }
    if(_S2555)
    {
        return;
    }
    uint _S2556 = w_cs_list_0(&kernelContext_312);
    uint device* _S2557 = (&kernelContext_312)->work_0+(_S2556 + j_30);
    uint k_100 = *_S2557;
    uint _S2558 = body_of_0(*_S2557, &kernelContext_312);
    uint b_74 = 7U * _S2558;
    thread Quat_0 q_46;
    thread float3 origin_17;
    structure_pose_0(_S2558, b_74, &q_46, &origin_17, &kernelContext_312);
    uint _S2559 = 4U * *_S2557;
    float4 _S2560 = float4(*((&kernelContext_312)->chunks_0+_S2559)) ;
    float4 _S2561 = float4(*((&kernelContext_312)->chunks_0+(_S2559 + 1U))) ;
    float4 _S2562 = float4(*((&kernelContext_312)->chunks_0+(_S2559 + 2U))) ;
    float4 _S2563 = float4(*((&kernelContext_312)->ext_0+((&kernelContext_312)->params_0->ext_chunks_0 + _S2559))) ;
    float _S2564 = max(_S2563.z, 1.0f);
    bool fixed_3 = ((&kernelContext_312)->info_0[*_S2557] & 1U) != 0U;
    bool held_0 = ((float4(*((&kernelContext_312)->bodies_0+b_74)) ).w) == 0.0f;
    uint _S2565 = 3U * *_S2557;
    Quat_0 box_0 = quat_of_0(float4(*((&kernelContext_312)->geometry_0+(_S2565 + 2U))) );
    float3 _S2566 = float3(1.0f, 0.0f, 0.0f);
    thread Quat_0 _S2567 = box_0;
    float3 _S2568 = rotate_0(&_S2567, _S2566);
    float3 _S2569 = float3(0.0f, 1.0f, 0.0f);
    thread Quat_0 _S2570 = box_0;
    float3 _S2571 = rotate_0(&_S2570, _S2569);
    float3 _S2572 = float3(0.0f, 0.0f, 1.0f);
    thread Quat_0 _S2573 = box_0;
    float3 _S2574 = rotate_0(&_S2573, _S2572);
    float _S2575 = _S2561.w;
    float _S2576 = _S2562.x;
    float3 i0_0 = float3(_S2561.x, _S2575, _S2576);
    float _S2577 = _S2562.y;
    float3 i1_0 = float3(_S2575, _S2561.y, _S2577);
    float3 i2_3 = float3(_S2576, _S2577, _S2561.z);
    float3 inertia_3 = float3(dot(_S2568, float3(dot(i0_0, _S2568), dot(i1_0, _S2568), dot(i2_3, _S2568))), dot(_S2571, float3(dot(i0_0, _S2571), dot(i1_0, _S2571), dot(i2_3, _S2571))), dot(_S2574, float3(dot(i0_0, _S2574), dot(i1_0, _S2574), dot(i2_3, _S2574))));
    float3 _S2578 = _S2560.xyz;
    thread Quat_0 _S2579 = q_46;
    float3 _S2580 = rotate_0(&_S2579, _S2578);
    float3 rest_0 = origin_17 + _S2580;
    uint _S2581 = (as_type<uint>((_S2563.x)));
    uint _S2582 = (as_type<uint>((_S2563.y)));
    uint e_17 = 0U;
    uint intact_3 = 0U;
    for(;;)
    {
        if(e_17 < _S2582)
        {
        }
        else
        {
            break;
        }
        uint _S2583 = adj_bond_0(_S2581 + e_17, &kernelContext_312);
        bool _S2584 = sw_joined_0(k_100, _S2583, &kernelContext_312);
        if(_S2584)
        {
            f_21 = 1U;
        }
        else
        {
            f_21 = 0U;
        }
        uint intact_4 = intact_3 + f_21;
        e_17 = e_17 + 1U;
        intact_3 = intact_4;
    }
    uint _S2585 = a_sw_sum_0(j_30, &kernelContext_312);
    uint _S2586 = _S2585 + 34U;
    uint touches_0 = atomic_load_explicit((&kernelContext_312)->atom_0+(_S2586 - 2U), memory_order_relaxed);
    uint _S2587 = a_sw_0(3U, &kernelContext_312);
    uint _S2588 = intact_3 + touches_0;
    uint base_10 = atomic_fetch_add_explicit((&kernelContext_312)->atom_0+_S2587, _S2588, memory_order_relaxed);
    uint _S2589 = base_10 + intact_3;
    atomic_store_explicit((&kernelContext_312)->atom_0+(_S2586 - 1U), _S2589, memory_order_relaxed);
    uint at_40 = sw_piece_0(j_30);
    packed_float4 device* _S2590 = (&kernelContext_312)->sw_0+at_40;
    float _S2591;
    if(fixed_3)
    {
        _S2591 = 0.0f;
    }
    else
    {
        _S2591 = 1.0f / (_S2560.w * _S2564);
    }
    *_S2590 = packed_float4(float4(rest_0, _S2591)) ;
    *((&kernelContext_312)->sw_0+(at_40 + 1U)) = packed_float4(float4(*((&kernelContext_312)->geometry_0+(_S2565 + 1U))) ) ;
    packed_float4 device* _S2592 = (&kernelContext_312)->sw_0+(at_40 + 2U);
    float3 v_b_0;
    if(fixed_3)
    {
        v_b_0 = float3(0.0f) ;
    }
    else
    {
        v_b_0 = float3(1.0f)  / (inertia_3 * float3(_S2564) );
    }
    *_S2592 = packed_float4(float4(v_b_0, (as_type<float>((base_10))))) ;
    packed_float4 device* _S2593 = (&kernelContext_312)->sw_0+(at_40 + 3U);
    thread Quat_0 _S2594 = q_46;
    thread Quat_0 _S2595 = box_0;
    Quat_0 _S2596 = quat_mul_0(&_S2594, &_S2595);
    thread Quat_0 _S2597 = _S2596;
    Quat_0 _S2598 = normalized_0(&_S2597);
    thread Quat_0 _S2599 = _S2598;
    float4 _S2600 = quat_vec_0(&_S2599);
    *_S2593 = packed_float4(_S2600) ;
    packed_float4 device* _S2601 = (&kernelContext_312)->sw_0+(at_40 + 4U);
    float3 _S2602 = (float4(*((&kernelContext_312)->geometry_0+_S2565)) ).xyz - _S2578;
    thread Quat_0 _S2603 = q_46;
    float3 _S2604 = rotate_0(&_S2603, _S2602);
    *_S2601 = packed_float4(float4(_S2604, (as_type<float>((_S2588))))) ;
    uint _S2605 = a_sw_slot_0(_S2558, &kernelContext_312);
    uint slot_13 = atomic_load_explicit((&kernelContext_312)->atom_0+_S2605, memory_order_relaxed);
    packed_float4 device* _S2606 = (&kernelContext_312)->sw_0+(at_40 + 5U);
    if(held_0)
    {
        _S2591 = 1.0f;
    }
    else
    {
        _S2591 = 0.0f;
    }
    if((slot_13 & 1073741824U) != 0U)
    {
        e_17 = 256U;
    }
    else
    {
        e_17 = slot_13 - 1U;
    }
    *_S2606 = packed_float4(float4(_S2591, (as_type<float>((e_17))), (as_type<float>((_S2558))), (as_type<float>((k_100))))) ;
    float t0_5 = (float4(*((&kernelContext_312)->sw_0+int(0))) ).y;
    if(held_0)
    {
        v_b_0 = float3(0.0f) ;
    }
    else
    {
        v_b_0 = from_rubble_0((float4(*((&kernelContext_312)->bodies_0+(b_74 + 3U))) ).xyz);
    }
    float3 w_b_0;
    if(held_0)
    {
        w_b_0 = float3(0.0f) ;
    }
    else
    {
        w_b_0 = from_rubble_0((float4(*((&kernelContext_312)->bodies_0+(b_74 + 4U))) ).xyz);
    }
    thread SwMotion_0 m_14;
    float3 _S2607 = v_b_0 + cross(w_b_0, rest_0 - from_rubble_0((float4(*((&kernelContext_312)->bodies_0+b_74)) ).xyz));
    (&m_14)->v_27 = _S2607;
    (&m_14)->w_22 = w_b_0;
    uint _S2608 = st_x_0(k_100, 0U, 0U);
    float3 _S2609 = (float4(*((&kernelContext_312)->lp_0+_S2608)) ).xyz;
    thread Quat_0 _S2610 = q_46;
    float3 _S2611 = rotate_0(&_S2610, _S2609);
    float3 _S2612 = float3(t0_5) ;
    float3 _S2613 = _S2611 + _S2607 * _S2612;
    (&m_14)->u_19 = _S2613;
    float3 _S2614 = (float4(*((&kernelContext_312)->lp_0+(_S2608 + 1U))) ).xyz;
    thread Quat_0 _S2615 = q_46;
    float3 _S2616 = rotate_0(&_S2615, _S2614);
    Quat_0 _S2617 = sw_small_turn_0(_S2616 + w_b_0 * _S2612);
    (&m_14)->q_45 = _S2617;
    (&m_14)->t_22 = t0_5;
    uint _S2618 = at_40 + 6U;
    thread SwMotion_0 _S2619 = m_14;
    sw_store_0(_S2618, &_S2619, &kernelContext_312);
    uint _S2620 = at_40 + 10U;
    thread SwMotion_0 _S2621 = m_14;
    sw_store_0(_S2620, &_S2621, &kernelContext_312);
    *((&kernelContext_312)->sw_0+(at_40 + 14U)) = packed_float4(float4(_S2613, 0.0f)) ;
    packed_float4 device* _S2622 = (&kernelContext_312)->sw_0+(at_40 + 15U);
    thread Quat_0 _S2623 = _S2617;
    float4 _S2624 = quat_vec_0(&_S2623);
    *_S2622 = packed_float4(_S2624) ;
    if(_S2589 > ((&kernelContext_312)->params_0->sw_sides_0))
    {
        return;
    }
    uint _S2625 = sw_side_0(base_10, &kernelContext_312);
    f_21 = 0U;
    uint o_16 = _S2625;
    for(;;)
    {
        if(f_21 < _S2582)
        {
        }
        else
        {
            break;
        }
        uint _S2626 = adj_bond_0(_S2581 + f_21, &kernelContext_312);
        bool _S2627 = sw_joined_0(k_100, _S2626, &kernelContext_312);
        if(!_S2627)
        {
            f_21 = f_21 + 1U;
            continue;
        }
        LpBond_0 _S2628 = lp_bond_0(_S2626, &kernelContext_312);
        JointMaterial_0 _S2629 = lp_material_0(_S2628.law_0.ids_3.x, &kernelContext_312);
        uint4 _S2630 = uint4(*((&kernelContext_312)->bonds_0+_S2626)) ;
        uint _S2631 = _S2630.x;
        bool is_a_0 = _S2631 == k_100;
        uint _S2632 = w_carry_0(&kernelContext_312);
        if(is_a_0)
        {
            e_17 = _S2630.y;
        }
        else
        {
            e_17 = _S2631;
        }
        uint other_1 = *((&kernelContext_312)->work_0+(_S2632 + e_17)) - 1U;
        uint _S2633 = 4U * _S2631;
        float ma_0 = (float4(*((&kernelContext_312)->chunks_0+_S2633)) ).w;
        uint _S2634 = 4U * _S2630.y;
        float mb_1 = (float4(*((&kernelContext_312)->chunks_0+_S2634)) ).w;
        uint _S2635 = 10U * _S2626;
        float weibull_0 = (float4(*((&kernelContext_312)->ext_0+(_S2635 + 1U))) ).w;
        float buckling_0 = (float4(*((&kernelContext_312)->ext_0+(_S2635 + 2U))) ).w;
        packed_float4 device* _S2636 = (&kernelContext_312)->sw_0+o_16;
        float3 _S2637 = _S2628.centroid_0 - (float4(*((&kernelContext_312)->chunks_0+_S2633)) ).xyz;
        thread Quat_0 _S2638 = q_46;
        float3 _S2639 = rotate_0(&_S2638, _S2637);
        if(is_a_0)
        {
            intact_3 = 2147483648U;
        }
        else
        {
            intact_3 = 0U;
        }
        uint _S2640 = other_1 | intact_3;
        uint _S2641;
        if((_S2629.kind_flags_0.x) == 1U)
        {
            _S2641 = 1073741824U;
        }
        else
        {
            _S2641 = 0U;
        }
        *_S2636 = packed_float4(float4(_S2639, (as_type<float>((_S2640 | _S2641))))) ;
        packed_float4 device* _S2642 = (&kernelContext_312)->sw_0+(o_16 + 1U);
        float3 _S2643 = _S2628.centroid_0 - (float4(*((&kernelContext_312)->chunks_0+_S2634)) ).xyz;
        thread Quat_0 _S2644 = q_46;
        float3 _S2645 = rotate_0(&_S2644, _S2643);
        *_S2642 = packed_float4(float4(_S2645, (float4(*((&kernelContext_312)->ext_0+_S2635)) ).w)) ;
        packed_float4 device* _S2646 = (&kernelContext_312)->sw_0+(o_16 + 2U);
        thread Quat_0 _S2647 = q_46;
        float3 _S2648 = rotate_0(&_S2647, _S2628.t1_2);
        *_S2646 = packed_float4(float4(_S2648, ma_0 * mb_1 / (ma_0 + mb_1))) ;
        packed_float4 device* _S2649 = (&kernelContext_312)->sw_0+(o_16 + 3U);
        thread Quat_0 _S2650 = q_46;
        float3 _S2651 = rotate_0(&_S2650, _S2628.n_7);
        *_S2649 = packed_float4(float4(_S2651, (as_type<float>((_S2626))))) ;
        *((&kernelContext_312)->sw_0+(o_16 + 4U)) = packed_float4(float4(_S2628.law_0.stiff0_0.y, _S2628.law_0.stiff0_0.x, _S2628.law_0.stiff0_0.z, _S2628.law_0.stiff0_0.w)) ;
        *((&kernelContext_312)->sw_0+(o_16 + 5U)) = packed_float4(float4(_S2628.law_0.stiff1_0.x, _S2628.law_0.geom0_0.x, _S2628.law_0.geom0_0.w, _S2629.strength_0.w)) ;
        *((&kernelContext_312)->sw_0+(o_16 + 6U)) = packed_float4(float4(_S2628.law_0.geom0_0.y, _S2628.law_0.geom0_0.z, _S2628.law_0.geom1_0.x, _S2628.law_0.geom1_0.y)) ;
        *((&kernelContext_312)->sw_0+(o_16 + 7U)) = packed_float4(min(float4(_S2629.strength_0.x, _S2629.strength_0.y, _S2629.strength_0.z, _S2629.energy_0.x) * float4(weibull_0) , float4(1.00000001504746622e+30f) )) ;
        packed_float4 device* _S2652 = (&kernelContext_312)->sw_0+(o_16 + 8U);
        float _S2653 = _S2629.energy_0.y;
        float _S2654 = _S2629.energy_0.z;
        float _S2655 = _S2629.energy_0.w;
        if(buckling_0 > 0.0f)
        {
            _S2591 = buckling_0;
        }
        else
        {
            _S2591 = 1.00000001504746622e+30f;
        }
        *_S2652 = packed_float4(float4(_S2653, _S2654, _S2655, _S2591)) ;
        uint _S2656 = w_alive_0(&kernelContext_312);
        bool broken_2 = (*((&kernelContext_312)->work_0+(_S2656 + _S2626))) == 0U;
        packed_float4 device* _S2657 = (&kernelContext_312)->sw_0+(o_16 + 9U);
        float _S2658;
        if(broken_2)
        {
            _S2658 = 1.0f;
        }
        else
        {
            _S2658 = 0.0f;
        }
        *_S2657 = packed_float4(float4(_S2658, 0.0f, 0.0f, 0.0f)) ;
        packed_float4 device* _S2659 = (&kernelContext_312)->sw_0+(o_16 + 10U);
        float _S2660;
        if(broken_2)
        {
            _S2660 = 1.00000001504746622e+30f;
        }
        else
        {
            _S2660 = 0.0f;
        }
        *_S2659 = packed_float4(float4(0.0f, 0.0f, 0.0f, _S2660)) ;
        o_16 = o_16 + 11U;
        f_21 = f_21 + 1U;
    }
    return;
}

float2 sw_across_0(uint at_41, float3 n_12, KernelContext_0 thread* kernelContext_313)
{
    float3 half_5 = (float4(*(kernelContext_313->sw_0+(at_41 + 1U))) ).xyz;
    thread Quat_0 _S2661 = quat_of_0(float4(*(kernelContext_313->sw_0+(at_41 + 3U))) );
    Quat_0 _S2662 = conj_0(&_S2661);
    thread Quat_0 _S2663 = _S2662;
    float3 _S2664 = rotate_0(&_S2663, n_12);
    float3 l_8 = abs(_S2664);
    return float2(dot(l_8, half_5), 4.0f * dot(l_8, half_5.yzx * half_5.zxy));
}

[[kernel]] void fr_sw_touch(uint3 id_113 [[thread_position_in_grid]], FractureParams_0 constant* params_118 [[buffer(0)]], atomic<uint> device* atom_118 [[buffer(5)]], uint device* work_118 [[buffer(4)]], uint device* sort_118 [[buffer(11)]], packed_float4 device* loads_118 [[buffer(12)]], packed_float4 device* frames_118 [[buffer(6)]], packed_float4 device* bodies_118 [[buffer(7)]], packed_float4 device* chunks_118 [[buffer(1)]], Record_natural_0 device* manifolds_118 [[buffer(10)]], packed_uint4 device* bonds_119 [[buffer(2)]], uint device* args_118 [[buffer(13)]], uint device* info_118 [[buffer(15)]], ScanParams_0 constant* scan_118 [[buffer(14)]], packed_float4 device* parts_118 [[buffer(3)]], packed_float4 device* colliders_118 [[buffer(8)]], packed_uint4 device* collider_info_118 [[buffer(9)]], packed_float4 device* view_chunks_118 [[buffer(17)]], ViewParams_0 constant* view_118 [[buffer(16)]], packed_float4 device* objects_118 [[buffer(18)]], uint device* shot_bodies_118 [[buffer(20)]], float device* lines_118 [[buffer(19)]], packed_float4 device* geometry_118 [[buffer(21)]], packed_float4 device* shots_118 [[buffer(22)]], packed_float4 device* lp_118 [[buffer(24)]], packed_float4 device* ext_121 [[buffer(23)]], packed_float4 device* engine_contacts_118 [[buffer(25)]], CrushParams_0 constant* crush_118 [[buffer(28)]], packed_float4 device* crush_rw_118 [[buffer(27)]], packed_float4 device* crush_tab_118 [[buffer(26)]], packed_float4 device* sw_118 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_314;
    (&kernelContext_314)->params_0 = params_118;
    (&kernelContext_314)->atom_0 = atom_118;
    (&kernelContext_314)->work_0 = work_118;
    (&kernelContext_314)->sort_0 = sort_118;
    (&kernelContext_314)->loads_0 = loads_118;
    (&kernelContext_314)->frames_0 = frames_118;
    (&kernelContext_314)->bodies_0 = bodies_118;
    (&kernelContext_314)->chunks_0 = chunks_118;
    (&kernelContext_314)->manifolds_0 = manifolds_118;
    (&kernelContext_314)->bonds_0 = bonds_119;
    (&kernelContext_314)->args_0 = args_118;
    (&kernelContext_314)->info_0 = info_118;
    (&kernelContext_314)->scan_0 = scan_118;
    (&kernelContext_314)->parts_0 = parts_118;
    (&kernelContext_314)->colliders_0 = colliders_118;
    (&kernelContext_314)->collider_info_0 = collider_info_118;
    (&kernelContext_314)->view_chunks_0 = view_chunks_118;
    (&kernelContext_314)->view_0 = view_118;
    (&kernelContext_314)->objects_0 = objects_118;
    (&kernelContext_314)->shot_bodies_0 = shot_bodies_118;
    (&kernelContext_314)->lines_0 = lines_118;
    (&kernelContext_314)->geometry_0 = geometry_118;
    (&kernelContext_314)->shots_0 = shots_118;
    (&kernelContext_314)->lp_0 = lp_118;
    (&kernelContext_314)->ext_0 = ext_121;
    (&kernelContext_314)->engine_contacts_0 = engine_contacts_118;
    (&kernelContext_314)->crush_0 = crush_118;
    (&kernelContext_314)->crush_rw_0 = crush_rw_118;
    (&kernelContext_314)->crush_tab_0 = crush_tab_118;
    (&kernelContext_314)->sw_0 = sw_118;
    threadgroup array<uint, int(1024)> g_scan_118;
    (&kernelContext_314)->g_scan_0 = &g_scan_118;
    threadgroup array<float, int(64)> g_il_best_118;
    (&kernelContext_314)->g_il_best_0 = &g_il_best_118;
    threadgroup array<float, int(256)> g_gi_x_118;
    (&kernelContext_314)->g_gi_x_0 = &g_gi_x_118;
    threadgroup array<float, int(256)> g_gi_m_118;
    (&kernelContext_314)->g_gi_m_0 = &g_gi_m_118;
    threadgroup array<uint, int(1280)> g_gi_lo_118;
    (&kernelContext_314)->g_gi_lo_0 = &g_gi_lo_118;
    threadgroup array<uint, int(1280)> g_gi_hi_118;
    (&kernelContext_314)->g_gi_hi_0 = &g_gi_hi_118;
    thread uint row_4;
    thread uint2 k_101;
    bool _S2665 = sw_between_0(id_113.x, &row_4, &k_101, &kernelContext_314);
    if(!_S2665)
    {
        return;
    }
    uint _S2666 = w_carry_0(&kernelContext_314);
    uint device* _S2667 = (&kernelContext_314)->work_0+(_S2666 + k_101.x);
    uint _S2668 = *_S2667;
    uint device* _S2669 = (&kernelContext_314)->work_0+(_S2666 + k_101.y);
    uint _S2670 = *_S2669;
    uint2 j_31 = uint2(*_S2667, *_S2669);
    bool _S2671;
    if((*_S2667) == 0U)
    {
        _S2671 = true;
    }
    else
    {
        _S2671 = _S2670 == 0U;
    }
    if(_S2671)
    {
        _S2671 = true;
    }
    else
    {
        _S2671 = (max(_S2668, _S2670)) > ((&kernelContext_314)->params_0->sw_pieces_0);
    }
    if(_S2671)
    {
        return;
    }
    uint4 ids_5 = (as_type<uint4>((float4(*((&kernelContext_314)->engine_contacts_0+row_4)) )));
    uint _S2672 = sw_piece_0(_S2668 - 1U);
    uint _S2673 = sw_piece_0(_S2670 - 1U);
    uint a_19 = 7U * (as_type<uint>(((float4(*((&kernelContext_314)->colliders_0+4U * ids_5.x)) ).x)));
    uint b_75 = 7U * (as_type<uint>(((float4(*((&kernelContext_314)->colliders_0+4U * ids_5.y)) ).x)));
    float3 _S2674 = (float4(*((&kernelContext_314)->bodies_0+a_19)) ).xyz;
    float3 _S2675 = (float4(*((&kernelContext_314)->engine_contacts_0+(row_4 + 2U))) ).xyz;
    thread Quat_0 _S2676 = quat_of_0(float4(*((&kernelContext_314)->bodies_0+(a_19 + 1U))) );
    float3 _S2677 = rotate_0(&_S2676, _S2675);
    float3 _S2678 = from_rubble_0(_S2674 + _S2677);
    float3 _S2679 = (float4(*((&kernelContext_314)->bodies_0+b_75)) ).xyz;
    float3 _S2680 = (float4(*((&kernelContext_314)->engine_contacts_0+(row_4 + 3U))) ).xyz;
    thread Quat_0 _S2681 = quat_of_0(float4(*((&kernelContext_314)->bodies_0+(b_75 + 1U))) );
    float3 _S2682 = rotate_0(&_S2681, _S2680);
    float3 _S2683 = from_rubble_0(_S2679 + _S2682);
    float3 n_13 = from_rubble_0((float4(*((&kernelContext_314)->engine_contacts_0+(row_4 + 1U))) ).xyz);
    float2 _S2684 = sw_across_0(_S2672, n_13, &kernelContext_314);
    float2 _S2685 = sw_across_0(_S2673, n_13, &kernelContext_314);
    float _S2686 = min(_S2684.y, _S2685.y);
    float _S2687 = 0.25f * _S2686 / (_S2684.x / (float4(*((&kernelContext_314)->sw_0+(_S2672 + 1U))) ).w + _S2685.x / (float4(*((&kernelContext_314)->sw_0+(_S2673 + 1U))) ).w);
    uint side_13 = 0U;
    for(;;)
    {
        if(side_13 < 2U)
        {
        }
        else
        {
            break;
        }
        uint _S2688 = a_sw_sum_0(j_31[side_13] - 1U, &kernelContext_314);
        uint e_18 = atomic_fetch_add_explicit((&kernelContext_314)->atom_0+(_S2688 + 34U - 1U), 1U, memory_order_relaxed);
        if(e_18 >= ((&kernelContext_314)->params_0->sw_sides_0))
        {
            side_13 = side_13 + 1U;
            continue;
        }
        uint _S2689 = sw_side_0(e_18, &kernelContext_314);
        packed_float4 device* _S2690 = (&kernelContext_314)->sw_0+_S2689;
        float3 _S2691 = _S2678 - (float4(*((&kernelContext_314)->sw_0+_S2672)) ).xyz;
        uint _S2692 = 1U - side_13;
        uint _S2693 = (j_31[_S2692] - 1U) | 536870912U;
        uint _S2694;
        if(side_13 == 0U)
        {
            _S2694 = 2147483648U;
        }
        else
        {
            _S2694 = 0U;
        }
        *_S2690 = packed_float4(float4(_S2691, (as_type<float>((_S2693 | _S2694))))) ;
        *((&kernelContext_314)->sw_0+(_S2689 + 1U)) = packed_float4(float4(_S2683 - (float4(*((&kernelContext_314)->sw_0+_S2673)) ).xyz, _S2687)) ;
        *((&kernelContext_314)->sw_0+(_S2689 + 2U)) = packed_float4(float4(_S2683 - _S2678, max((float4(*((&kernelContext_314)->engine_contacts_0+(row_4 + 3U))) ).w, 0.0f))) ;
        *((&kernelContext_314)->sw_0+(_S2689 + 3U)) = packed_float4(float4(n_13, (as_type<float>((k_101[_S2692]))))) ;
        *((&kernelContext_314)->sw_0+(_S2689 + 4U)) = packed_float4(float4(sqrt(_S2686), (as_type<float>((ids_5.z))), 0.0f, 0.0f)) ;
        uint w_24 = 5U;
        for(;;)
        {
            if(w_24 < 11U)
            {
            }
            else
            {
                break;
            }
            *((&kernelContext_314)->sw_0+(_S2689 + w_24)) = packed_float4(float4(0.0f) ) ;
            w_24 = w_24 + 1U;
        }
        (*((&kernelContext_314)->sw_0+(_S2689 + 9U)))[int(0)] = 1.00000001504746622e+30f;
        side_13 = side_13 + 1U;
    }
    return;
}

bool sw_before_0(uint x_16, uint y_3, KernelContext_0 thread* kernelContext_315)
{
    uint kx_0 = (as_type<uint>(((float4(*(kernelContext_315->sw_0+(x_16 + 3U))) ).w)));
    uint ky_0 = (as_type<uint>(((float4(*(kernelContext_315->sw_0+(y_3 + 3U))) ).w)));
    bool _S2695;
    if(kx_0 != ky_0)
    {
        _S2695 = kx_0 < ky_0;
    }
    else
    {
        _S2695 = (as_type<uint>(((float4(*(kernelContext_315->sw_0+(x_16 + 4U))) ).y))) < (as_type<uint>(((float4(*(kernelContext_315->sw_0+(y_3 + 4U))) ).y)));
    }
    return _S2695;
}

[[kernel]] void fr_sw_sort(uint3 id_114 [[thread_position_in_grid]], FractureParams_0 constant* params_119 [[buffer(0)]], atomic<uint> device* atom_119 [[buffer(5)]], uint device* work_119 [[buffer(4)]], uint device* sort_119 [[buffer(11)]], packed_float4 device* loads_119 [[buffer(12)]], packed_float4 device* frames_119 [[buffer(6)]], packed_float4 device* bodies_119 [[buffer(7)]], packed_float4 device* chunks_119 [[buffer(1)]], Record_natural_0 device* manifolds_119 [[buffer(10)]], packed_uint4 device* bonds_120 [[buffer(2)]], uint device* args_119 [[buffer(13)]], uint device* info_119 [[buffer(15)]], ScanParams_0 constant* scan_119 [[buffer(14)]], packed_float4 device* parts_119 [[buffer(3)]], packed_float4 device* colliders_119 [[buffer(8)]], packed_uint4 device* collider_info_119 [[buffer(9)]], packed_float4 device* view_chunks_119 [[buffer(17)]], ViewParams_0 constant* view_119 [[buffer(16)]], packed_float4 device* objects_119 [[buffer(18)]], uint device* shot_bodies_119 [[buffer(20)]], float device* lines_119 [[buffer(19)]], packed_float4 device* geometry_119 [[buffer(21)]], packed_float4 device* shots_119 [[buffer(22)]], packed_float4 device* lp_119 [[buffer(24)]], packed_float4 device* ext_122 [[buffer(23)]], packed_float4 device* engine_contacts_119 [[buffer(25)]], CrushParams_0 constant* crush_119 [[buffer(28)]], packed_float4 device* crush_rw_119 [[buffer(27)]], packed_float4 device* crush_tab_119 [[buffer(26)]], packed_float4 device* sw_119 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_316;
    (&kernelContext_316)->params_0 = params_119;
    (&kernelContext_316)->atom_0 = atom_119;
    (&kernelContext_316)->work_0 = work_119;
    (&kernelContext_316)->sort_0 = sort_119;
    (&kernelContext_316)->loads_0 = loads_119;
    (&kernelContext_316)->frames_0 = frames_119;
    (&kernelContext_316)->bodies_0 = bodies_119;
    (&kernelContext_316)->chunks_0 = chunks_119;
    (&kernelContext_316)->manifolds_0 = manifolds_119;
    (&kernelContext_316)->bonds_0 = bonds_120;
    (&kernelContext_316)->args_0 = args_119;
    (&kernelContext_316)->info_0 = info_119;
    (&kernelContext_316)->scan_0 = scan_119;
    (&kernelContext_316)->parts_0 = parts_119;
    (&kernelContext_316)->colliders_0 = colliders_119;
    (&kernelContext_316)->collider_info_0 = collider_info_119;
    (&kernelContext_316)->view_chunks_0 = view_chunks_119;
    (&kernelContext_316)->view_0 = view_119;
    (&kernelContext_316)->objects_0 = objects_119;
    (&kernelContext_316)->shot_bodies_0 = shot_bodies_119;
    (&kernelContext_316)->lines_0 = lines_119;
    (&kernelContext_316)->geometry_0 = geometry_119;
    (&kernelContext_316)->shots_0 = shots_119;
    (&kernelContext_316)->lp_0 = lp_119;
    (&kernelContext_316)->ext_0 = ext_122;
    (&kernelContext_316)->engine_contacts_0 = engine_contacts_119;
    (&kernelContext_316)->crush_0 = crush_119;
    (&kernelContext_316)->crush_rw_0 = crush_rw_119;
    (&kernelContext_316)->crush_tab_0 = crush_tab_119;
    (&kernelContext_316)->sw_0 = sw_119;
    threadgroup array<uint, int(1024)> g_scan_119;
    (&kernelContext_316)->g_scan_0 = &g_scan_119;
    threadgroup array<float, int(64)> g_il_best_119;
    (&kernelContext_316)->g_il_best_0 = &g_il_best_119;
    threadgroup array<float, int(256)> g_gi_x_119;
    (&kernelContext_316)->g_gi_x_0 = &g_gi_x_119;
    threadgroup array<float, int(256)> g_gi_m_119;
    (&kernelContext_316)->g_gi_m_0 = &g_gi_m_119;
    threadgroup array<uint, int(1280)> g_gi_lo_119;
    (&kernelContext_316)->g_gi_lo_0 = &g_gi_lo_119;
    threadgroup array<uint, int(1280)> g_gi_hi_119;
    (&kernelContext_316)->g_gi_hi_0 = &g_gi_hi_119;
    uint j_32 = id_114.x;
    uint _S2696 = a_counters_1(&kernelContext_316);
    uint _S2697 = atomic_load_explicit((&kernelContext_316)->atom_0+(_S2696 + 19U), memory_order_relaxed);
    bool _S2698;
    if(j_32 >= _S2697)
    {
        _S2698 = true;
    }
    else
    {
        _S2698 = j_32 >= ((&kernelContext_316)->params_0->sw_pieces_0);
    }
    if(_S2698)
    {
        return;
    }
    uint _S2699 = a_sw_sum_0(j_32, &kernelContext_316);
    uint _S2700 = _S2699 + 34U;
    uint _S2701 = _S2700 - 2U;
    uint n_14 = atomic_load_explicit((&kernelContext_316)->atom_0+_S2701, memory_order_relaxed);
    uint _S2702 = sw_piece_0(j_32);
    uint end_3 = (as_type<uint>(((float4(*((&kernelContext_316)->sw_0+(_S2702 + 2U))) ).w))) + (as_type<uint>(((float4(*((&kernelContext_316)->sw_0+(_S2702 + 4U))) ).w)));
    atomic_store_explicit((&kernelContext_316)->atom_0+_S2701, 0U, memory_order_relaxed);
    atomic_store_explicit((&kernelContext_316)->atom_0+(_S2700 - 1U), 0U, memory_order_relaxed);
    if(end_3 > ((&kernelContext_316)->params_0->sw_sides_0))
    {
        return;
    }
    uint x_17 = end_3 - n_14;
    for(;;)
    {
        uint _S2703 = x_17 + 1U;
        if(_S2703 < end_3)
        {
        }
        else
        {
            break;
        }
        uint least_0 = x_17;
        uint y_4 = _S2703;
        for(;;)
        {
            if(y_4 < end_3)
            {
            }
            else
            {
                break;
            }
            uint _S2704 = sw_side_0(y_4, &kernelContext_316);
            uint _S2705 = sw_side_0(least_0, &kernelContext_316);
            bool _S2706 = sw_before_0(_S2704, _S2705, &kernelContext_316);
            if(_S2706)
            {
                least_0 = y_4;
            }
            y_4 = y_4 + 1U;
        }
        if(least_0 == x_17)
        {
            x_17 = _S2703;
            continue;
        }
        uint w_25 = 0U;
        for(;;)
        {
            if(w_25 < 11U)
            {
            }
            else
            {
                break;
            }
            uint _S2707 = sw_side_0(x_17, &kernelContext_316);
            uint _S2708 = _S2707 + w_25;
            float4 _S2709 = float4(*((&kernelContext_316)->sw_0+_S2708)) ;
            packed_float4 device* _S2710 = (&kernelContext_316)->sw_0+_S2708;
            uint _S2711 = sw_side_0(least_0, &kernelContext_316);
            uint _S2712 = _S2711 + w_25;
            *_S2710 = packed_float4(float4(*((&kernelContext_316)->sw_0+_S2712)) ) ;
            *((&kernelContext_316)->sw_0+_S2712) = packed_float4(_S2709) ;
            w_25 = w_25 + 1U;
        }
        x_17 = _S2703;
    }
    return;
}

uint sw_movers_0(KernelContext_0 thread* kernelContext_317)
{
    return (as_type<uint>(((float4(*(kernelContext_317->sw_0+int(1))) ).y)));
}

[[kernel]] void fr_sw_gate(uint3 id_115 [[thread_position_in_grid]], FractureParams_0 constant* params_120 [[buffer(0)]], atomic<uint> device* atom_120 [[buffer(5)]], uint device* work_120 [[buffer(4)]], uint device* sort_120 [[buffer(11)]], packed_float4 device* loads_120 [[buffer(12)]], packed_float4 device* frames_120 [[buffer(6)]], packed_float4 device* bodies_120 [[buffer(7)]], packed_float4 device* chunks_120 [[buffer(1)]], Record_natural_0 device* manifolds_120 [[buffer(10)]], packed_uint4 device* bonds_121 [[buffer(2)]], uint device* args_120 [[buffer(13)]], uint device* info_120 [[buffer(15)]], ScanParams_0 constant* scan_120 [[buffer(14)]], packed_float4 device* parts_120 [[buffer(3)]], packed_float4 device* colliders_120 [[buffer(8)]], packed_uint4 device* collider_info_120 [[buffer(9)]], packed_float4 device* view_chunks_120 [[buffer(17)]], ViewParams_0 constant* view_120 [[buffer(16)]], packed_float4 device* objects_120 [[buffer(18)]], uint device* shot_bodies_120 [[buffer(20)]], float device* lines_120 [[buffer(19)]], packed_float4 device* geometry_120 [[buffer(21)]], packed_float4 device* shots_120 [[buffer(22)]], packed_float4 device* lp_120 [[buffer(24)]], packed_float4 device* ext_123 [[buffer(23)]], packed_float4 device* engine_contacts_120 [[buffer(25)]], CrushParams_0 constant* crush_120 [[buffer(28)]], packed_float4 device* crush_rw_120 [[buffer(27)]], packed_float4 device* crush_tab_120 [[buffer(26)]], packed_float4 device* sw_120 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_318;
    (&kernelContext_318)->params_0 = params_120;
    (&kernelContext_318)->atom_0 = atom_120;
    (&kernelContext_318)->work_0 = work_120;
    (&kernelContext_318)->sort_0 = sort_120;
    (&kernelContext_318)->loads_0 = loads_120;
    (&kernelContext_318)->frames_0 = frames_120;
    (&kernelContext_318)->bodies_0 = bodies_120;
    (&kernelContext_318)->chunks_0 = chunks_120;
    (&kernelContext_318)->manifolds_0 = manifolds_120;
    (&kernelContext_318)->bonds_0 = bonds_121;
    (&kernelContext_318)->args_0 = args_120;
    (&kernelContext_318)->info_0 = info_120;
    (&kernelContext_318)->scan_0 = scan_120;
    (&kernelContext_318)->parts_0 = parts_120;
    (&kernelContext_318)->colliders_0 = colliders_120;
    (&kernelContext_318)->collider_info_0 = collider_info_120;
    (&kernelContext_318)->view_chunks_0 = view_chunks_120;
    (&kernelContext_318)->view_0 = view_120;
    (&kernelContext_318)->objects_0 = objects_120;
    (&kernelContext_318)->shot_bodies_0 = shot_bodies_120;
    (&kernelContext_318)->lines_0 = lines_120;
    (&kernelContext_318)->geometry_0 = geometry_120;
    (&kernelContext_318)->shots_0 = shots_120;
    (&kernelContext_318)->lp_0 = lp_120;
    (&kernelContext_318)->ext_0 = ext_123;
    (&kernelContext_318)->engine_contacts_0 = engine_contacts_120;
    (&kernelContext_318)->crush_0 = crush_120;
    (&kernelContext_318)->crush_rw_0 = crush_rw_120;
    (&kernelContext_318)->crush_tab_0 = crush_tab_120;
    (&kernelContext_318)->sw_0 = sw_120;
    threadgroup array<uint, int(1024)> g_scan_120;
    (&kernelContext_318)->g_scan_0 = &g_scan_120;
    threadgroup array<float, int(64)> g_il_best_120;
    (&kernelContext_318)->g_il_best_0 = &g_il_best_120;
    threadgroup array<float, int(256)> g_gi_x_120;
    (&kernelContext_318)->g_gi_x_0 = &g_gi_x_120;
    threadgroup array<float, int(256)> g_gi_m_120;
    (&kernelContext_318)->g_gi_m_0 = &g_gi_m_120;
    threadgroup array<uint, int(1280)> g_gi_lo_120;
    (&kernelContext_318)->g_gi_lo_0 = &g_gi_lo_120;
    threadgroup array<uint, int(1280)> g_gi_hi_120;
    (&kernelContext_318)->g_gi_hi_0 = &g_gi_hi_120;
    uint _S2713 = a_counters_1(&kernelContext_318);
    uint n_15 = atomic_load_explicit((&kernelContext_318)->atom_0+(_S2713 + 19U), memory_order_relaxed);
    bool fits_0;
    if(n_15 <= ((&kernelContext_318)->params_0->sw_pieces_0))
    {
        uint _S2714 = a_sw_0(3U, &kernelContext_318);
        uint _S2715 = atomic_load_explicit((&kernelContext_318)->atom_0+_S2714, memory_order_relaxed);
        fits_0 = _S2715 <= ((&kernelContext_318)->params_0->sw_sides_0);
    }
    else
    {
        fits_0 = false;
    }
    if(fits_0)
    {
        uint _S2716 = a_sw_0(2U, &kernelContext_318);
        uint _S2717 = atomic_load_explicit((&kernelContext_318)->atom_0+_S2716, memory_order_relaxed);
        fits_0 = _S2717 <= 256U;
    }
    else
    {
        fits_0 = false;
    }
    if(!fits_0)
    {
        uint _S2718 = atomic_fetch_or_explicit((&kernelContext_318)->atom_0+(_S2713 + 3U), 512U, memory_order_relaxed);
    }
    bool run_4;
    if(fits_0)
    {
        run_4 = n_15 > 0U;
    }
    else
    {
        run_4 = false;
    }
    uint _S2719;
    if(run_4)
    {
        _S2719 = n_15;
    }
    else
    {
        _S2719 = 0U;
    }
    (*((&kernelContext_318)->sw_0+int(1)))[int(0)] = (as_type<float>((_S2719)));
    if(run_4)
    {
        uint _S2720 = sw_movers_0(&kernelContext_318);
        uint _S2721 = groups_of_0(n_15 + _S2720, 64U);
        _S2719 = _S2721;
    }
    else
    {
        _S2719 = 0U;
    }
    set_args_0(36U, _S2719, &kernelContext_318);
    if(run_4)
    {
        uint _S2722 = groups_of_0(n_15, 64U);
        _S2719 = _S2722;
    }
    else
    {
        _S2719 = 0U;
    }
    set_args_0(37U, _S2719, &kernelContext_318);
    if(run_4)
    {
        uint _S2723 = cs_rows_0(&kernelContext_318);
        uint _S2724 = groups_of_0(_S2723, 64U);
        _S2719 = _S2724;
    }
    else
    {
        _S2719 = 0U;
    }
    set_args_0(38U, _S2719, &kernelContext_318);
    return;
}

uint sw_pieces_1(KernelContext_0 thread* kernelContext_319)
{
    return (as_type<uint>(((float4(*(kernelContext_319->sw_0+int(1))) ).x)));
}

SwMotion_0 sw_motion_0(uint at_42, KernelContext_0 thread* kernelContext_320)
{
    thread SwMotion_0 m_15;
    (&m_15)->u_19 = (float4(*(kernelContext_320->sw_0+at_42)) ).xyz;
    (&m_15)->t_22 = (float4(*(kernelContext_320->sw_0+at_42)) ).w;
    (&m_15)->q_45 = quat_of_0(float4(*(kernelContext_320->sw_0+(at_42 + 1U))) );
    (&m_15)->v_27 = (float4(*(kernelContext_320->sw_0+(at_42 + 2U))) ).xyz;
    (&m_15)->w_22 = (float4(*(kernelContext_320->sw_0+(at_42 + 3U))) ).xyz;
    return m_15;
}

uint a_sw_acc_0(uint set_0, uint m_16, KernelContext_0 thread* kernelContext_321)
{
    uint _S2725 = a_sw_mu_1(kernelContext_321);
    return _S2725 + 128U + 6U * (128U * set_0 + m_16);
}

SwMotion_0 sw_carry_0(uint mover_0, uint from_4, uint acc_0, float h_16, KernelContext_0 thread* kernelContext_322)
{
    SwMotion_0 _S2726 = sw_motion_0(sw_mover_0(mover_0) + 4U + 4U * from_4, kernelContext_322);
    thread SwMotion_0 m_17 = _S2726;
    uint _S2727 = a_sw_acc_0(acc_0, mover_0, kernelContext_322);
    uint _S2728 = atomic_load_explicit(kernelContext_322->atom_0+_S2727, memory_order_relaxed);
    float _S2729 = float((as_type<int>((_S2728))));
    uint _S2730 = atomic_load_explicit(kernelContext_322->atom_0+(_S2727 + 1U), memory_order_relaxed);
    float _S2731 = float((as_type<int>((_S2730))));
    uint _S2732 = atomic_load_explicit(kernelContext_322->atom_0+(_S2727 + 2U), memory_order_relaxed);
    (&m_17)->v_27 = (&m_17)->v_27 + float3(_S2729, _S2731, float((as_type<int>((_S2732))))) / float3(4.194304e+06f) ;
    uint _S2733 = atomic_load_explicit(kernelContext_322->atom_0+(_S2727 + 3U), memory_order_relaxed);
    float _S2734 = float((as_type<int>((_S2733))));
    uint _S2735 = atomic_load_explicit(kernelContext_322->atom_0+(_S2727 + 4U), memory_order_relaxed);
    float _S2736 = float((as_type<int>((_S2735))));
    uint _S2737 = atomic_load_explicit(kernelContext_322->atom_0+(_S2727 + 5U), memory_order_relaxed);
    float3 _S2738 = (&m_17)->w_22 + float3(_S2734, _S2736, float((as_type<int>((_S2737))))) / float3(1.048576e+06f) ;
    (&m_17)->w_22 = _S2738;
    float3 _S2739 = float3(h_16) ;
    (&m_17)->u_19 = (&m_17)->u_19 + (&m_17)->v_27 * _S2739;
    thread Quat_0 _S2740 = sw_small_turn_0(_S2738 * _S2739);
    thread Quat_0 _S2741 = (&m_17)->q_45;
    Quat_0 _S2742 = quat_mul_0(&_S2740, &_S2741);
    thread Quat_0 _S2743 = _S2742;
    Quat_0 _S2744 = normalized_0(&_S2743);
    (&m_17)->q_45 = _S2744;
    (&m_17)->t_22 = (&m_17)->t_22 + h_16;
    return m_17;
}

bool sw_over_0(uint to_2, float t_23, KernelContext_0 thread* kernelContext_323)
{
    bool _S2745;
    if(t_23 > ((float4(*(kernelContext_323->sw_0+int(0))) ).z + 0.5f * (float4(*(kernelContext_323->sw_0+int(0))) ).x))
    {
        _S2745 = true;
    }
    else
    {
        _S2745 = ((float4(*(kernelContext_323->sw_0+to_2)) ).w) >= (t_23 - 0.5f * (float4(*(kernelContext_323->sw_0+int(0))) ).x);
    }
    return _S2745;
}

void sw_pass_0(uint at_43, const SwMotion_0 thread* m_18, float before_1, KernelContext_0 thread* kernelContext_324)
{
    bool _S2746;
    if(before_1 >= ((float4(*(kernelContext_324->sw_0+int(0))) ).w))
    {
        _S2746 = true;
    }
    else
    {
        _S2746 = (m_18->t_22) < ((float4(*(kernelContext_324->sw_0+int(0))) ).w);
    }
    if(_S2746)
    {
        return;
    }
    *(kernelContext_324->sw_0+at_43) = packed_float4(float4(m_18->u_19, (float4(*(kernelContext_324->sw_0+at_43)) ).w)) ;
    packed_float4 device* _S2747 = kernelContext_324->sw_0+(at_43 + 1U);
    float4 _S2748 = quat_vec_0(&m_18->q_45);
    *_S2747 = packed_float4(_S2748) ;
    return;
}

float3 sw_turn_less_0(const Quat_0 thread* q_47, float3 v_30)
{
    float3 u_21 = float3(q_47->x_0, q_47->y_0, q_47->z_0);
    float3 t_24 = float3(2.0f)  * cross(u_21, v_30);
    return float3(q_47->w_0)  * t_24 + cross(u_21, t_24);
}

float3 sw_turn_less_1(const Quat_0 thread* q_48, float3 v_31)
{
    float3 u_22 = float3(q_48->x_0, q_48->y_0, q_48->z_0);
    float3 t_25 = float3(2.0f)  * cross(u_22, v_31);
    return float3(q_48->w_0)  * t_25 + cross(u_22, t_25);
}

float sw_light_0(uint at_44, const Quat_0 thread* q_49, float3 arm_1, float3 n_16, KernelContext_0 thread* kernelContext_325)
{
    thread Quat_0 _S2749 = quat_of_0(float4(*(kernelContext_325->sw_0+(at_44 + 3U))) );
    Quat_0 _S2750 = quat_mul_0(q_49, &_S2749);
    thread Quat_0 _S2751 = _S2750;
    Quat_0 _S2752 = conj_0(&_S2751);
    float3 _S2753 = cross(arm_1, n_16);
    thread Quat_0 _S2754 = _S2752;
    float3 _S2755 = rotate_0(&_S2754, _S2753);
    return (float4(*(kernelContext_325->sw_0+at_44)) ).w + dot(_S2755 * (float4(*(kernelContext_325->sw_0+(at_44 + 2U))) ).xyz, _S2755);
}

void sw_meet_0(uint o_17, uint pa_0, uint pb_1, const SwMotion_0 thread* ma_1, const SwMotion_0 thread* mb_2, float h_17, float3 thread* force_4, float3 thread* from_a_0, float3 thread* from_b_0, KernelContext_0 thread* kernelContext_326)
{
    float4 _S2756 = float4(*(kernelContext_326->sw_0+(o_17 + 1U))) ;
    float4 _S2757 = float4(*(kernelContext_326->sw_0+(o_17 + 2U))) ;
    float3 n_17 = (float4(*(kernelContext_326->sw_0+(o_17 + 3U))) ).xyz;
    float3 _S2758 = (float4(*(kernelContext_326->sw_0+o_17)) ).xyz;
    float3 _S2759 = sw_turn_less_0(&ma_1->q_45, _S2758);
    float3 _S2760 = _S2756.xyz;
    float3 _S2761 = sw_turn_less_0(&mb_2->q_45, _S2760);
    float3 moved_1 = mb_2->u_19 + _S2761 - (ma_1->u_19 + _S2759);
    float3 gap_1 = _S2757.xyz + moved_1;
    float3 _S2762 = float3(0.5f)  * gap_1;
    *from_a_0 = _S2758 + _S2759 + _S2762;
    *from_b_0 = _S2760 + _S2761 - _S2762;
    float3 _S2763 = float3(0.0f) ;
    *force_4 = _S2763;
    float _S2764 = max(- dot(gap_1, n_17), 0.0f);
    uint _S2765 = o_17 + 9U;
    float _S2766 = min((float4(*(kernelContext_326->sw_0+_S2765)) ).x, _S2764);
    (*(kernelContext_326->sw_0+_S2765))[int(0)] = _S2766;
    float _S2767 = max(1.0f - length(moved_1 - n_17 * float3(dot(moved_1, n_17)) ) / (float4(*(kernelContext_326->sw_0+(o_17 + 4U))) ).x, 0.0f);
    bool _S2768;
    if(_S2764 <= _S2766)
    {
        _S2768 = true;
    }
    else
    {
        _S2768 = _S2767 <= 0.0f;
    }
    if(_S2768)
    {
        return;
    }
    float3 rate_0 = mb_2->v_27 + cross(mb_2->w_22, *from_b_0) - (ma_1->v_27 + cross(ma_1->w_22, *from_a_0));
    float vn_0 = dot(rate_0, n_17);
    float _S2769 = sw_light_0(pa_0, &ma_1->q_45, *from_a_0, n_17, kernelContext_326);
    float _S2770 = sw_light_0(pb_1, &mb_2->q_45, *from_b_0, n_17, kernelContext_326);
    float light_0 = _S2769 + _S2770;
    if(light_0 <= 0.0f)
    {
        return;
    }
    float k_102 = _S2756.w * _S2767;
    float m_red_0 = 1.0f / light_0;
    float stiff_0 = k_102 * h_17 + 2.0f * kernelContext_326->params_0->sw_loose_0 * sqrt(k_102 * m_red_0);
    float _S2771 = max((k_102 * (_S2764 - _S2766) - stiff_0 * vn_0) / (1.0f + 4.0f * stiff_0 * h_17 * light_0), 0.0f);
    float3 slide_0 = rate_0 - n_17 * float3(vn_0) ;
    float speed_17 = length(slide_0);
    float _S2772 = _S2757.w * _S2771;
    float _S2773 = min(_S2772, min(0.10000000149011612f * m_red_0 / h_17, _S2772 / 0.00100000004749745f) * speed_17);
    float3 _S2774 = - n_17 * float3(_S2771) ;
    float3 _S2775;
    if(speed_17 > 0.0f)
    {
        _S2775 = slide_0 * float3((_S2773 / speed_17)) ;
    }
    else
    {
        _S2775 = _S2763;
    }
    *force_4 = _S2774 + _S2775;
    return;
}

float3 sw_turn_0(const Quat_0 thread* q_50, float3 v_32)
{
    float3 _S2776 = sw_turn_less_1(q_50, v_32);
    return v_32 + _S2776;
}

float3 sw_patch_0(float k_103, float g1_0, float g2_0, float open_0, float2 a_20)
{
    float3 _S2777 = float3(0.0f) ;
    uint i_47 = 0U;
    float3 p_30 = _S2777;
    for(;;)
    {
        if(i_47 < 4U)
        {
        }
        else
        {
            break;
        }
        float s1_0;
        if((i_47 & 1U) == 0U)
        {
            s1_0 = - g1_0;
        }
        else
        {
            s1_0 = g1_0;
        }
        float s2_1;
        if((i_47 & 2U) == 0U)
        {
            s2_1 = - g2_0;
        }
        else
        {
            s2_1 = g2_0;
        }
        float o_18 = open_0 + a_20.x * s2_1 - a_20.y * s1_0;
        if(o_18 < 0.0f)
        {
            p_30 = p_30 + float3((k_103 * o_18))  * float3(1.0f, s2_1, - s1_0);
        }
        i_47 = i_47 + 1U;
    }
    return p_30;
}

float sw_damage_0(bool ductile_0, float k_104, float r_44)
{
    if(k_104 <= 1.0f)
    {
        return 0.0f;
    }
    if(ductile_0)
    {
        float _S2778;
        if(k_104 >= (0.5f * (r_44 + 1.0f)))
        {
            _S2778 = 1.0f;
        }
        else
        {
            _S2778 = 1.0f - 1.0f / k_104;
        }
        return _S2778;
    }
    if(r_44 <= 1.0f)
    {
        return 1.0f;
    }
    return min(r_44 * (k_104 - 1.0f) / (k_104 * (r_44 - 1.0f)), 1.0f);
}

void sw_pull_0(uint o_19, const SwMotion_0 thread* ma_2, const SwMotion_0 thread* mb_3, float h_18, float3 thread* force_5, float3 thread* couple_0, float3 thread* from_a_1, float3 thread* from_b_1, KernelContext_0 thread* kernelContext_327)
{
    float4 _S2779 = float4(*(kernelContext_327->sw_0+o_19)) ;
    float4 _S2780 = float4(*(kernelContext_327->sw_0+(o_19 + 1U))) ;
    float4 _S2781 = float4(*(kernelContext_327->sw_0+(o_19 + 2U))) ;
    float4 _S2782 = float4(*(kernelContext_327->sw_0+(o_19 + 3U))) ;
    float4 _S2783 = float4(*(kernelContext_327->sw_0+(o_19 + 4U))) ;
    float4 _S2784 = float4(*(kernelContext_327->sw_0+(o_19 + 5U))) ;
    float4 _S2785 = float4(*(kernelContext_327->sw_0+(o_19 + 6U))) ;
    uint _S2786 = o_19 + 9U;
    thread float4 hist_0 = float4(*(kernelContext_327->sw_0+_S2786)) ;
    uint _S2787 = o_19 + 10U;
    thread float4 slip_0 = float4(*(kernelContext_327->sw_0+_S2787)) ;
    bool ductile_1 = ((as_type<uint>((_S2779.w))) & 1073741824U) != 0U;
    float ks_2 = _S2783.x;
    float kn_2 = _S2783.y;
    float kt_2 = _S2784.x;
    float area_3 = _S2784.y;
    float torsion_0 = _S2784.z;
    float friction_0 = _S2784.w;
    float2 kb_4 = _S2783.zw;
    float2 width_0 = _S2785.xy;
    float2 section_0 = _S2785.zw;
    float m_red_1 = _S2781.w;
    float4 _S2788 = quat_vec_0(&ma_2->q_45);
    float4 _S2789 = quat_vec_0(&mb_3->q_45);
    thread Quat_0 _S2790 = quat_of_0(_S2788 + _S2789);
    Quat_0 _S2791 = normalized_0(&_S2790);
    float3 _S2792 = _S2781.xyz;
    thread Quat_0 _S2793 = _S2791;
    float3 _S2794 = sw_turn_0(&_S2793, _S2792);
    float3 _S2795 = _S2782.xyz;
    float3 _S2796 = cross(_S2795, _S2792);
    thread Quat_0 _S2797 = _S2791;
    float3 _S2798 = sw_turn_0(&_S2797, _S2796);
    thread Quat_0 _S2799 = _S2791;
    float3 _S2800 = sw_turn_0(&_S2799, _S2795);
    float3 _S2801 = _S2779.xyz;
    float3 _S2802 = sw_turn_less_0(&ma_2->q_45, _S2801);
    float3 _S2803 = _S2780.xyz;
    float3 _S2804 = sw_turn_less_0(&mb_3->q_45, _S2803);
    float3 gap_2 = mb_3->u_19 + _S2804 - (ma_2->u_19 + _S2802);
    Quat_0 _S2805 = conj_0(&ma_2->q_45);
    thread Quat_0 _S2806 = _S2805;
    Quat_0 _S2807 = quat_mul_0(&mb_3->q_45, &_S2806);
    float3 _S2808 = float3(_S2807.x_0, _S2807.y_0, _S2807.z_0);
    float share_0;
    if((_S2807.w_0) < 0.0f)
    {
        share_0 = -2.0f;
    }
    else
    {
        share_0 = 2.0f;
    }
    float3 phi_3 = _S2808 * float3(share_0) ;
    float _S2809 = dot(_S2794, gap_2);
    float _S2810 = dot(_S2798, gap_2);
    float _S2811 = dot(_S2800, gap_2);
    float3 d_40 = float3(_S2809, _S2810, _S2811);
    float _S2812 = dot(_S2794, phi_3);
    float _S2813 = dot(_S2798, phi_3);
    float _S2814 = dot(_S2800, phi_3);
    float3 a_21 = float3(_S2812, _S2813, _S2814);
    float3 _S2815 = float3(0.5f)  * gap_2;
    *from_a_1 = _S2801 + _S2802 + _S2815;
    float3 _S2816 = _S2803 + _S2804 - _S2815;
    *from_b_1 = _S2816;
    float3 rate_1 = mb_3->v_27 + cross(mb_3->w_22, _S2816) - (ma_2->v_27 + cross(ma_2->w_22, *from_a_1));
    float3 spin_1 = mb_3->w_22 - ma_2->w_22;
    float _S2817 = dot(_S2794, rate_1);
    float _S2818 = dot(_S2798, rate_1);
    float _S2819 = dot(_S2800, rate_1);
    float3 dr_2 = float3(_S2817, _S2818, _S2819);
    float _S2820 = dot(_S2794, spin_1);
    float _S2821 = dot(_S2798, spin_1);
    float3 ar_0 = float3(_S2820, _S2821, dot(_S2800, spin_1));
    bool intact_5 = (hist_0.x) < 1.0f;
    bool _S2822 = !intact_5;
    if(_S2822)
    {
        slip_0.w = min(slip_0.w, max(- _S2811, 0.0f));
    }
    if(intact_5)
    {
        share_0 = 1.0f;
    }
    else
    {
        share_0 = clamp(max(1.0f - abs(_S2809) / width_0.x, 0.0f) * max(1.0f - abs(_S2810) / width_0.y, 0.0f), 0.0f, 1.0f);
    }
    float _S2823 = width_0.x;
    float g1_1 = 0.28867512941360474f * _S2823;
    float _S2824 = width_0.y;
    float g2_1 = 0.28867512941360474f * _S2824;
    float ft_2;
    float3 p_31;
    if(intact_5)
    {
        float4 _S2825 = float4(*(kernelContext_327->sw_0+(o_19 + 7U))) ;
        float4 _S2826 = float4(*(kernelContext_327->sw_0+(o_19 + 8U))) ;
        float n_18 = kn_2 * _S2811;
        float2 _S2827 = float2(_S2812, _S2813);
        float2 m_19 = kb_4 * _S2827;
        float axial_1 = n_18 / area_3;
        float _S2828 = section_0.x;
        float _S2829 = section_0.y;
        float2 _S2830 = float2(_S2809, _S2810);
        float _S2831 = kt_2 * _S2814;
        float tension_3 = (axial_1 + (abs(m_19.x) / _S2828 + abs(m_19.y) / _S2829)) / _S2825.x;
        float _S2832 = - axial_1;
        float shear_2 = (ks_2 * length(_S2830) / area_3 + abs(_S2831) / torsion_0) / min(_S2825.z + friction_0 * max(_S2832, 0.0f), _S2825.w);
        float _S2833 = max(tension_3, shear_2);
        if((hist_0.x) > 0.0f)
        {
            p_31 = sw_patch_0(0.25f * kn_2 * (1.0f - hist_0.y), g1_1, g2_1, _S2811, _S2827);
        }
        else
        {
            p_31 = float3(0.0f) ;
        }
        if(_S2833 > (hist_0.z))
        {
            if(_S2833 > 1.0f)
            {
                float _S2834 = ks_2 * dot(_S2830, _S2830) + dot(kb_4, _S2827 * _S2827) + _S2831 * _S2814;
                if(_S2811 > 0.0f)
                {
                    ft_2 = n_18 * _S2811;
                }
                else
                {
                    ft_2 = 0.0f;
                }
                float psi_0 = 0.5f * (_S2834 + ft_2);
                if(psi_0 > 0.0f)
                {
                    if(tension_3 >= shear_2)
                    {
                        ft_2 = _S2826.x;
                    }
                    else
                    {
                        ft_2 = _S2826.y;
                    }
                    hist_0.x = max(sw_damage_0(ductile_1, _S2833, ft_2 * area_3 * _S2833 * _S2833 / psi_0), hist_0.x);
                }
            }
            hist_0.z = _S2833;
        }
        if(n_18 < 0.0f)
        {
            float2 c_35 = m_19 * float2((1.0f - hist_0.x))  + p_31.yz * float2(hist_0.x) ;
            float press_0 = (_S2832 + abs(c_35.x) / _S2828 + abs(c_35.y) / _S2829) / _S2825.y;
            float buckle_0 = - n_18 / _S2826.w;
            float _S2835 = max(press_0, buckle_0);
            if(_S2835 > (hist_0.w))
            {
                if(_S2835 > 1.0f)
                {
                    float psi_1 = 0.5f * kn_2 * _S2811 * _S2811;
                    bool _S2836;
                    if(ductile_1)
                    {
                        _S2836 = true;
                    }
                    else
                    {
                        _S2836 = buckle_0 > press_0;
                    }
                    hist_0.y = max(sw_damage_0(_S2836, _S2835, _S2826.z * area_3 * _S2835 * _S2835 / psi_1), hist_0.y);
                    if((hist_0.y) >= 1.0f)
                    {
                        hist_0.x = 1.0f;
                    }
                }
                hist_0.w = _S2835;
            }
        }
        if((hist_0.x) >= 1.0f)
        {
            slip_0.w = hist_0.y * max(- _S2811, 0.0f);
            hist_0.y = 0.0f;
        }
    }
    float3 _S2837 = float3(0.0f) ;
    thread float3 f_22 = _S2837;
    thread float3 c_36 = _S2837;
    float keep_0 = 1.0f - hist_0.x;
    if(keep_0 > 0.0f)
    {
        float beta_0 = _S2780.w;
        if(_S2811 > 0.0f)
        {
            ft_2 = kn_2;
        }
        else
        {
            ft_2 = kn_2 * (1.0f - hist_0.y);
        }
        float3 _S2838 = float3(keep_0) ;
        float3 _S2839 = float3(beta_0) ;
        f_22 = _S2838 * float3(ks_2, ks_2, ft_2) * (d_40 + _S2839 * dr_2);
        c_36 = _S2838 * float3(kb_4, kt_2) * (a_21 + _S2839 * ar_0);
    }
    if((hist_0.x) > 0.0f)
    {
        float g_3 = hist_0.x;
        float quarter_0 = 0.25f * kn_2 * (1.0f - hist_0.y) * share_0;
        float open_1 = _S2811 + slip_0.w;
        if(intact_5)
        {
            p_31 = sw_patch_0(quarter_0, g1_1, g2_1, open_1, float2(_S2812, _S2813));
        }
        else
        {
            float stiff_1 = quarter_0 * h_18 + 0.5f * kernelContext_327->params_0->sw_loose_0 * sqrt(4.0f * quarter_0 * m_red_1);
            float _S2840 = 1.0f / (1.0f + 4.0f * stiff_1 * h_18 * 2.0f / m_red_1);
            uint i_48 = 0U;
            p_31 = _S2837;
            for(;;)
            {
                if(i_48 < 4U)
                {
                }
                else
                {
                    break;
                }
                if((i_48 & 1U) == 0U)
                {
                    ft_2 = - g1_1;
                }
                else
                {
                    ft_2 = g1_1;
                }
                float s2_2;
                if((i_48 & 2U) == 0U)
                {
                    s2_2 = - g2_1;
                }
                else
                {
                    s2_2 = g2_1;
                }
                float o4_0 = open_1 + _S2812 * s2_2 - _S2813 * ft_2;
                if(o4_0 < 0.0f)
                {
                    p_31 = p_31 + float3(min((quarter_0 * o4_0 + stiff_1 * (_S2819 + _S2820 * s2_2 - _S2821 * ft_2)) * _S2840, 0.0f))  * float3(1.0f, s2_2, - ft_2);
                }
                i_48 = i_48 + 1U;
            }
        }
        float _S2841 = p_31.x;
        float hold_0 = - _S2841 * friction_0;
        if(_S2822)
        {
            float2 _S2842 = float2(_S2817, _S2818);
            float sp_0 = length(_S2842);
            if(sp_0 > 0.0f)
            {
                f_22.xy = f_22.xy + float2((g_3 * min(hold_0, min(0.10000000149011612f * m_red_1 / h_18, hold_0 / 0.00100000004749745f) * sp_0)))  * _S2842 / float2(sp_0) ;
            }
            slip_0.xyz = float3(float2(_S2809, _S2810), _S2814);
        }
        else
        {
            float2 _S2843 = float2(_S2809, _S2810);
            float2 _S2844 = float2(ks_2) ;
            float2 t_26 = _S2844 * (_S2843 - slip_0.xy);
            float size_1 = length(t_26);
            float2 t_27;
            if(size_1 > hold_0)
            {
                float2 t_28 = t_26 * float2((hold_0 / size_1)) ;
                slip_0.xy = _S2843 - t_28 / _S2844;
                t_27 = t_28;
            }
            else
            {
                t_27 = t_26;
            }
            float grip_0 = hold_0 * (_S2823 + _S2824) / 6.0f;
            float ft_3 = kt_2 * (_S2814 - slip_0.z);
            if((abs(ft_3)) > grip_0)
            {
                if(ft_3 < 0.0f)
                {
                    ft_2 = - grip_0;
                }
                else
                {
                    ft_2 = grip_0;
                }
                slip_0.z = _S2814 - ft_2 / kt_2;
            }
            else
            {
                ft_2 = ft_3;
            }
            f_22.xy = f_22.xy + float2(g_3)  * t_27;
            c_36.z = c_36.z + g_3 * ft_2;
        }
        f_22.z = f_22.z + g_3 * _S2841;
        c_36.xy = c_36.xy + float2(g_3)  * p_31.yz;
    }
    *(kernelContext_327->sw_0+_S2786) = packed_float4(hist_0) ;
    *(kernelContext_327->sw_0+_S2787) = packed_float4(slip_0) ;
    *force_5 = _S2794 * float3(f_22.x)  + _S2798 * float3(f_22.y)  + _S2800 * float3(f_22.z) ;
    *couple_0 = _S2794 * float3(c_36.x)  + _S2798 * float3(c_36.y)  + _S2800 * float3(c_36.z) ;
    return;
}

float3 sw_spin_0(uint mover_1, const Quat_0 thread* q_51, float3 x_18, KernelContext_0 thread* kernelContext_328)
{
    uint _S2845 = sw_mover_0(mover_1);
    thread Quat_0 _S2846 = quat_of_0(float4(*(kernelContext_328->sw_0+(_S2845 + 2U))) );
    Quat_0 _S2847 = quat_mul_0(q_51, &_S2846);
    float3 _S2848 = (float4(*(kernelContext_328->sw_0+(_S2845 + 1U))) ).xyz;
    thread Quat_0 _S2849 = _S2847;
    Quat_0 _S2850 = conj_0(&_S2849);
    thread Quat_0 _S2851 = _S2850;
    float3 _S2852 = rotate_0(&_S2851, x_18);
    float3 _S2853 = _S2848 * _S2852;
    thread Quat_0 _S2854 = _S2847;
    float3 _S2855 = rotate_0(&_S2854, _S2853);
    return _S2855;
}

bool sw_press_0(uint at_45, const SwMotion_0 thread* m_20, uint shape_2, uint from_5, uint acc_1, float h_19, float slack_0, float3 thread* force_6, float3 thread* at_p_0, float3 thread* at_m_0, uint thread* mover_2, SwMotion_0 thread* s_54, float thread* depth_8, KernelContext_0 thread* kernelContext_329)
{
    *depth_8 = 0.0f;
    float3 _S2856 = float3(0.0f) ;
    *force_6 = _S2856;
    *at_p_0 = _S2856;
    *at_m_0 = _S2856;
    uint _S2857 = sw_shape_0(shape_2);
    float4 _S2858 = float4(*(kernelContext_329->sw_0+_S2857)) ;
    float4 _S2859 = float4(*(kernelContext_329->sw_0+(_S2857 + 3U))) ;
    uint _S2860 = (as_type<uint>((_S2859.x)));
    *mover_2 = _S2860;
    SwMotion_0 _S2861 = sw_motion_0(sw_mover_0(_S2860) + 4U + 4U * from_5, kernelContext_329);
    *s_54 = _S2861;
    if((as_type<uint>(((float4(*(kernelContext_329->sw_0+(_S2857 + 2U))) ).w))) != 0U)
    {
        return false;
    }
    float radius_5 = _S2858.w;
    float4 _S2862 = float4(*(kernelContext_329->sw_0+at_45)) ;
    float4 _S2863 = float4(*(kernelContext_329->sw_0+(at_45 + 1U))) ;
    float3 half_6 = _S2863.xyz;
    float4 _S2864 = float4(*(kernelContext_329->sw_0+sw_mover_0(*mover_2))) ;
    float3 apart_0 = _S2864.xyz - _S2862.xyz;
    float3 _S2865 = _S2858.xyz;
    uint _S2866 = at_45 + 4U;
    float3 _S2867 = m_20->u_19;
    float3 _S2868 = m_20->v_27;
    if((length(apart_0 + (s_54->u_19 - m_20->u_19))) > (radius_5 + length(half_6) + length(_S2865) + length((float4(*(kernelContext_329->sw_0+_S2866)) ).xyz) + 2.0f * h_19 * (length(s_54->v_27) + length(m_20->v_27)) + 0.00100000004749745f))
    {
        return false;
    }
    SwMotion_0 _S2869 = sw_carry_0(*mover_2, from_5, acc_1, h_19, kernelContext_329);
    *s_54 = _S2869;
    thread Quat_0 _S2870 = quat_of_0(float4(*(kernelContext_329->sw_0+(sw_mover_0(*mover_2) + 2U))) );
    float3 _S2871 = rotate_0(&_S2870, _S2865);
    thread Quat_0 _S2872 = s_54->q_45;
    float3 _S2873 = sw_turn_0(&_S2872, _S2871);
    float3 _S2874 = sw_turn_0(&m_20->q_45, (float4(*(kernelContext_329->sw_0+_S2866)) ).xyz);
    float3 r_45 = apart_0 + (s_54->u_19 - _S2867) + _S2873 - _S2874;
    thread Quat_0 _S2875 = quat_of_0(float4(*(kernelContext_329->sw_0+(at_45 + 3U))) );
    Quat_0 _S2876 = quat_mul_0(&m_20->q_45, &_S2875);
    thread Quat_0 _S2877 = _S2876;
    Quat_0 _S2878 = conj_0(&_S2877);
    thread Quat_0 _S2879 = _S2878;
    float3 _S2880 = rotate_0(&_S2879, r_45);
    float3 c_37 = clamp(_S2880, - half_6, half_6);
    float3 o_20 = _S2880 - c_37;
    float dist_2 = length(o_20);
    thread float3 dir_3;
    float3 c_38;
    if(dist_2 > 9.99999971718068537e-10f)
    {
        if(dist_2 >= radius_5)
        {
            return false;
        }
        dir_3 = o_20 / float3(dist_2) ;
        *depth_8 = radius_5 - dist_2;
        c_38 = c_37;
    }
    else
    {
        float3 in_0 = half_6 - abs(_S2880);
        float _S2881 = in_0.x;
        float _S2882 = in_0.y;
        bool _S2883;
        if(_S2881 <= _S2882)
        {
            _S2883 = _S2881 <= (in_0.z);
        }
        else
        {
            _S2883 = false;
        }
        int _S2884;
        if(_S2883)
        {
            _S2884 = int(0);
        }
        else
        {
            if(_S2882 <= (in_0.z))
            {
                _S2884 = int(1);
            }
            else
            {
                _S2884 = int(2);
            }
        }
        uint f_23 = uint(_S2884);
        dir_3 = _S2856;
        float _S2885;
        if((_S2880[f_23]) < 0.0f)
        {
            _S2885 = -1.0f;
        }
        else
        {
            _S2885 = 1.0f;
        }
        dir_3[f_23] = _S2885;
        *depth_8 = radius_5 + in_0[f_23];
        c_38 = _S2880;
    }
    float3 line_0 = abs(_S2880) / float3(max(length(_S2880), 9.99999971718068537e-10f)) ;
    float3 dw_1 = abs(r_45) / float3(max(length(r_45), 9.99999971718068537e-10f)) ;
    float sum_7 = dw_1.x + dw_1.y + dw_1.z;
    float kc_0 = min(4.0f * dot(line_0, half_6.yzx * half_6.zxy), 4.0f * radius_5 * radius_5 * sum_7) / (dot(line_0, half_6) / _S2863.w + sum_7 * radius_5 / _S2859.y);
    thread Quat_0 _S2886 = _S2876;
    float3 _S2887 = rotate_0(&_S2886, dir_3);
    float3 normal_0 = - _S2887;
    thread Quat_0 _S2888 = _S2876;
    float3 _S2889 = rotate_0(&_S2888, c_38);
    float3 arm_2 = _S2889 - r_45;
    *at_p_0 = _S2874 + _S2889;
    float3 _S2890 = _S2873 + arm_2;
    *at_m_0 = _S2890;
    float light0_0 = _S2862.w + _S2864.w;
    float m_red_2 = 1.0f / light0_0;
    float3 _S2891 = cross(*at_p_0, normal_0);
    thread Quat_0 _S2892 = _S2878;
    float3 _S2893 = rotate_0(&_S2892, _S2891);
    float3 c2_2 = cross(_S2890, normal_0);
    float _S2894 = light0_0 + dot(_S2893 * (float4(*(kernelContext_329->sw_0+(at_45 + 2U))) ).xyz, _S2893);
    thread Quat_0 _S2895 = s_54->q_45;
    float3 _S2896 = sw_spin_0(*mover_2, &_S2895, c2_2, kernelContext_329);
    float3 rate_2 = _S2868 + cross(m_20->w_22, *at_p_0) - (s_54->v_27 + cross(s_54->w_22, _S2890));
    float vn_1 = dot(rate_2, normal_0);
    float _S2897 = kc_0 * h_19 + 2.0f * kernelContext_329->params_0->sw_loose_0 * sqrt(kc_0 * m_red_2);
    float ease_0 = 1.0f / (1.0f + _S2897 * h_19 * (_S2894 + dot(c2_2, _S2896)));
    if((*depth_8) <= slack_0)
    {
        return false;
    }
    float _S2898 = max((kc_0 * (*depth_8 - slack_0) - _S2897 * vn_1) * ease_0, 0.0f);
    float3 slide_1 = rate_2 - normal_0 * float3(vn_1) ;
    float speed_18 = length(slide_1);
    uint _S2899 = a_sw_mu_0(kernelContext_329);
    uint _S2900 = atomic_load_explicit(kernelContext_329->atom_0+(_S2899 + shape_2), memory_order_relaxed);
    float _S2901 = (as_type<float>((_S2900))) * _S2898;
    float _S2902 = min(_S2901, min(0.25f * m_red_2 / h_19, _S2901 / 0.00100000004749745f) * speed_18);
    float3 _S2903 = normal_0 * float3(_S2898) ;
    if(speed_18 > 0.0f)
    {
        c_38 = slide_1 * float3((_S2902 / speed_18)) ;
    }
    else
    {
        c_38 = _S2856;
    }
    *force_6 = _S2903 - c_38;
    return _S2898 > 0.0f;
}

void sw_react_0(uint a_22, float3 x_19, float scale_17, KernelContext_0 thread* kernelContext_330)
{
    uint i_49 = 0U;
    for(;;)
    {
        if(i_49 < 3U)
        {
        }
        else
        {
            break;
        }
        uint _S2904 = atomic_fetch_add_explicit(kernelContext_330->atom_0+(a_22 + i_49), (as_type<uint>((int(round(clamp(x_19[i_49] * scale_17, -2.0e+09f, 2.0e+09f)))))), memory_order_relaxed);
        i_49 = i_49 + 1U;
    }
    return;
}

[[kernel]] void fr_sw_step(uint3 id_116 [[thread_position_in_grid]], FractureParams_0 constant* params_121 [[buffer(0)]], atomic<uint> device* atom_121 [[buffer(5)]], uint device* work_121 [[buffer(4)]], uint device* sort_121 [[buffer(11)]], packed_float4 device* loads_121 [[buffer(12)]], packed_float4 device* frames_121 [[buffer(6)]], packed_float4 device* bodies_121 [[buffer(7)]], packed_float4 device* chunks_121 [[buffer(1)]], Record_natural_0 device* manifolds_121 [[buffer(10)]], packed_uint4 device* bonds_122 [[buffer(2)]], uint device* args_121 [[buffer(13)]], uint device* info_121 [[buffer(15)]], ScanParams_0 constant* scan_121 [[buffer(14)]], packed_float4 device* parts_121 [[buffer(3)]], packed_float4 device* colliders_121 [[buffer(8)]], packed_uint4 device* collider_info_121 [[buffer(9)]], packed_float4 device* view_chunks_121 [[buffer(17)]], ViewParams_0 constant* view_121 [[buffer(16)]], packed_float4 device* objects_121 [[buffer(18)]], uint device* shot_bodies_121 [[buffer(20)]], float device* lines_121 [[buffer(19)]], packed_float4 device* geometry_121 [[buffer(21)]], packed_float4 device* shots_121 [[buffer(22)]], packed_float4 device* lp_121 [[buffer(24)]], packed_float4 device* ext_124 [[buffer(23)]], packed_float4 device* engine_contacts_121 [[buffer(25)]], CrushParams_0 constant* crush_121 [[buffer(28)]], packed_float4 device* crush_rw_121 [[buffer(27)]], packed_float4 device* crush_tab_121 [[buffer(26)]], packed_float4 device* sw_121 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_331;
    (&kernelContext_331)->params_0 = params_121;
    (&kernelContext_331)->atom_0 = atom_121;
    (&kernelContext_331)->work_0 = work_121;
    (&kernelContext_331)->sort_0 = sort_121;
    (&kernelContext_331)->loads_0 = loads_121;
    (&kernelContext_331)->frames_0 = frames_121;
    (&kernelContext_331)->bodies_0 = bodies_121;
    (&kernelContext_331)->chunks_0 = chunks_121;
    (&kernelContext_331)->manifolds_0 = manifolds_121;
    (&kernelContext_331)->bonds_0 = bonds_122;
    (&kernelContext_331)->args_0 = args_121;
    (&kernelContext_331)->info_0 = info_121;
    (&kernelContext_331)->scan_0 = scan_121;
    (&kernelContext_331)->parts_0 = parts_121;
    (&kernelContext_331)->colliders_0 = colliders_121;
    (&kernelContext_331)->collider_info_0 = collider_info_121;
    (&kernelContext_331)->view_chunks_0 = view_chunks_121;
    (&kernelContext_331)->view_0 = view_121;
    (&kernelContext_331)->objects_0 = objects_121;
    (&kernelContext_331)->shot_bodies_0 = shot_bodies_121;
    (&kernelContext_331)->lines_0 = lines_121;
    (&kernelContext_331)->geometry_0 = geometry_121;
    (&kernelContext_331)->shots_0 = shots_121;
    (&kernelContext_331)->lp_0 = lp_121;
    (&kernelContext_331)->ext_0 = ext_124;
    (&kernelContext_331)->engine_contacts_0 = engine_contacts_121;
    (&kernelContext_331)->crush_0 = crush_121;
    (&kernelContext_331)->crush_rw_0 = crush_rw_121;
    (&kernelContext_331)->crush_tab_0 = crush_tab_121;
    (&kernelContext_331)->sw_0 = sw_121;
    threadgroup array<uint, int(1024)> g_scan_121;
    (&kernelContext_331)->g_scan_0 = &g_scan_121;
    threadgroup array<float, int(64)> g_il_best_121;
    (&kernelContext_331)->g_il_best_0 = &g_il_best_121;
    threadgroup array<float, int(256)> g_gi_x_121;
    (&kernelContext_331)->g_gi_x_0 = &g_gi_x_121;
    threadgroup array<float, int(256)> g_gi_m_121;
    (&kernelContext_331)->g_gi_m_0 = &g_gi_m_121;
    threadgroup array<uint, int(1280)> g_gi_lo_121;
    (&kernelContext_331)->g_gi_lo_0 = &g_gi_lo_121;
    threadgroup array<uint, int(1280)> g_gi_hi_121;
    (&kernelContext_331)->g_gi_hi_0 = &g_gi_hi_121;
    uint _S2905 = sw_pieces_1(&kernelContext_331);
    float h_20 = (float4(*((&kernelContext_331)->sw_0+int(0))) ).x;
    uint from_6 = (&kernelContext_331)->scan_0->n_0 % 2U;
    uint acc_2 = (&kernelContext_331)->scan_0->n_0 % 3U;
    uint last_1 = (acc_2 + 2U) % 3U;
    uint _S2906 = (acc_2 + 1U) % 3U;
    uint _S2907 = id_116.x;
    uint w_26;
    if(_S2907 >= _S2905)
    {
        uint mover_3 = _S2907 - _S2905;
        uint _S2908 = sw_movers_0(&kernelContext_331);
        if(mover_3 >= _S2908)
        {
            return;
        }
        SwMotion_0 _S2909 = sw_carry_0(mover_3, 1U - from_6, last_1, h_20, &kernelContext_331);
        uint _S2910 = sw_mover_0(mover_3);
        uint _S2911 = _S2910 + 4U + 4U * from_6;
        bool _S2912 = sw_over_0(_S2911, _S2909.t_22 + h_20, &kernelContext_331);
        if(_S2912)
        {
            return;
        }
        thread SwMotion_0 _S2913 = _S2909;
        sw_store_0(_S2911, &_S2913, &kernelContext_331);
        uint _S2914 = _S2910 + 12U;
        float _S2915 = _S2909.t_22 - h_20;
        thread SwMotion_0 _S2916 = _S2909;
        sw_pass_0(_S2914, &_S2916, _S2915, &kernelContext_331);
        w_26 = 0U;
        for(;;)
        {
            if(w_26 < 6U)
            {
            }
            else
            {
                break;
            }
            uint _S2917 = a_sw_acc_0(_S2906, mover_3, &kernelContext_331);
            atomic_store_explicit((&kernelContext_331)->atom_0+(_S2917 + w_26), 0U, memory_order_relaxed);
            w_26 = w_26 + 1U;
        }
        return;
    }
    uint at_46 = sw_piece_0(_S2907);
    float inv_mass_16 = (float4(*((&kernelContext_331)->sw_0+at_46)) ).w;
    float4 _S2918 = float4(*((&kernelContext_331)->sw_0+(at_46 + 5U))) ;
    uint _S2919 = at_46 + 6U;
    uint _S2920 = 4U * from_6;
    SwMotion_0 _S2921 = sw_motion_0(_S2919 + _S2920, &kernelContext_331);
    thread SwMotion_0 m_21 = _S2921;
    uint _S2922 = 1U - from_6;
    uint _S2923 = _S2919 + 4U * _S2922;
    bool _S2924 = sw_over_0(_S2923, (&m_21)->t_22 + h_20, &kernelContext_331);
    if(_S2924)
    {
        return;
    }
    float3 _S2925 = float3(0.0f) ;
    uint bits_1;
    float3 force_7;
    float3 couple_1;
    if(inv_mass_16 > 0.0f)
    {
        uint first_7 = (as_type<uint>(((float4(*((&kernelContext_331)->sw_0+(at_46 + 2U))) ).w)));
        uint _S2926 = (as_type<uint>(((float4(*((&kernelContext_331)->sw_0+(at_46 + 4U))) ).w)));
        w_26 = first_7;
        force_7 = _S2925;
        couple_1 = _S2925;
        for(;;)
        {
            if(w_26 < (first_7 + _S2926))
            {
            }
            else
            {
                break;
            }
            uint _S2927 = sw_side_0(w_26, &kernelContext_331);
            uint tag_0 = (as_type<uint>(((float4(*((&kernelContext_331)->sw_0+_S2927)) ).w)));
            uint _S2928 = sw_piece_0(tag_0 & 536870911U);
            SwMotion_0 _S2929 = sw_motion_0(_S2928 + 6U + _S2920, &kernelContext_331);
            bool is_a_1 = (tag_0 & 2147483648U) != 0U;
            SwMotion_0 _S2930 = m_21;
            SwMotion_0 ma_3;
            SwMotion_0 mb_4;
            if(is_a_1)
            {
                ma_3 = m_21;
                mb_4 = _S2929;
            }
            else
            {
                ma_3 = _S2929;
                mb_4 = _S2930;
            }
            thread float3 f_24;
            thread float3 c_39;
            thread float3 from_a_2;
            thread float3 from_b_2;
            if((tag_0 & 536870912U) != 0U)
            {
                if(is_a_1)
                {
                    bits_1 = at_46;
                }
                else
                {
                    bits_1 = _S2928;
                }
                uint _S2931;
                if(is_a_1)
                {
                    _S2931 = _S2928;
                }
                else
                {
                    _S2931 = at_46;
                }
                thread SwMotion_0 _S2932 = ma_3;
                thread SwMotion_0 _S2933 = mb_4;
                sw_meet_0(_S2927, bits_1, _S2931, &_S2932, &_S2933, h_20, &f_24, &from_a_2, &from_b_2, &kernelContext_331);
                c_39 = _S2925;
            }
            else
            {
                thread SwMotion_0 _S2934 = ma_3;
                thread SwMotion_0 _S2935 = mb_4;
                sw_pull_0(_S2927, &_S2934, &_S2935, h_20, &f_24, &c_39, &from_a_2, &from_b_2, &kernelContext_331);
            }
            if(is_a_1)
            {
                float3 couple_2 = couple_1 + (c_39 + cross(from_a_2, f_24));
                force_7 = force_7 + f_24;
                couple_1 = couple_2;
            }
            else
            {
                float3 couple_3 = couple_1 - (c_39 + cross(from_b_2, f_24));
                force_7 = force_7 - f_24;
                couple_1 = couple_3;
            }
            w_26 = w_26 + 1U;
        }
    }
    else
    {
        force_7 = _S2925;
        couple_1 = _S2925;
    }
    float slack_1;
    if(((&m_21)->t_22) > ((float4(*((&kernelContext_331)->sw_0+int(0))) ).y))
    {
        slack_1 = (float4(*((&kernelContext_331)->sw_0+(at_46 + 14U))) ).w;
    }
    else
    {
        slack_1 = 1.00000001504746622e+30f;
    }
    uint _S2936 = a_sw_mask_0((as_type<uint>((_S2918.y))), &kernelContext_331);
    float deepest_0 = 0.0f;
    w_26 = 0U;
    for(;;)
    {
        if(w_26 < 4U)
        {
        }
        else
        {
            break;
        }
        uint _S2937 = atomic_load_explicit((&kernelContext_331)->atom_0+(_S2936 + w_26), memory_order_relaxed);
        bits_1 = _S2937;
        float3 force_8 = force_7;
        float3 couple_4 = couple_1;
        for(;;)
        {
            if(bits_1 != 0U)
            {
            }
            else
            {
                break;
            }
            uint shape_3 = 32U * w_26 + firstbitlow_0(bits_1);
            uint bits_2 = bits_1 & (bits_1 - 1U);
            thread SwMotion_0 _S2938 = m_21;
            thread float3 f_25;
            thread float3 at_p_1;
            thread float3 at_m_1;
            thread uint mover_4;
            thread SwMotion_0 s_55;
            thread float depth_9;
            bool _S2939 = sw_press_0(at_46, &_S2938, shape_3, _S2922, last_1, h_20, slack_1, &f_25, &at_p_1, &at_m_1, &mover_4, &s_55, &depth_9, &kernelContext_331);
            float _S2940 = max(deepest_0, depth_9);
            if(!_S2939)
            {
                deepest_0 = _S2940;
                bits_1 = bits_2;
                continue;
            }
            float3 force_9 = force_8 + f_25;
            float3 couple_5 = couple_4 + cross(at_p_1, f_25);
            uint _S2941 = a_sw_acc_0(acc_2, mover_4, &kernelContext_331);
            sw_react_0(_S2941, - f_25 * float3((h_20 * (float4(*((&kernelContext_331)->sw_0+sw_mover_0(mover_4))) ).w)) , 4.194304e+06f, &kernelContext_331);
            uint _S2942 = _S2941 + 3U;
            float3 _S2943 = cross(at_m_1, f_25);
            thread Quat_0 _S2944 = (&s_55)->q_45;
            float3 _S2945 = sw_spin_0(mover_4, &_S2944, _S2943, &kernelContext_331);
            sw_react_0(_S2942, - _S2945 * float3(h_20) , 1.048576e+06f, &kernelContext_331);
            deepest_0 = _S2940;
            bits_1 = bits_2;
            force_8 = force_9;
            couple_4 = couple_5;
        }
        w_26 = w_26 + 1U;
        force_7 = force_8;
        couple_1 = couple_4;
    }
    if(slack_1 > 0.0f)
    {
        (*((&kernelContext_331)->sw_0+(at_46 + 14U)))[int(3)] = min(slack_1, deepest_0);
    }
    if(inv_mass_16 == 0.0f)
    {
        (&m_21)->t_22 = (&m_21)->t_22 + h_20;
        thread SwMotion_0 _S2946 = m_21;
        sw_store_0(_S2923, &_S2946, &kernelContext_331);
        return;
    }
    float3 _S2947 = float3(h_20) ;
    float3 _S2948 = (&m_21)->v_27 + (force_7 * float3(inv_mass_16)  + float3(_S2918.x)  * float3((&kernelContext_331)->params_0->gx_0, (&kernelContext_331)->params_0->gy_0, (&kernelContext_331)->params_0->gz_0)) * _S2947;
    (&m_21)->v_27 = _S2948;
    Quat_0 _S2949 = quat_of_0(float4(*((&kernelContext_331)->sw_0+(at_46 + 3U))) );
    thread Quat_0 _S2950 = (&m_21)->q_45;
    thread Quat_0 _S2951 = _S2949;
    Quat_0 _S2952 = quat_mul_0(&_S2950, &_S2951);
    float3 _S2953 = (float4(*((&kernelContext_331)->sw_0+(at_46 + 2U))) ).xyz;
    thread Quat_0 _S2954 = _S2952;
    Quat_0 _S2955 = conj_0(&_S2954);
    thread Quat_0 _S2956 = _S2955;
    float3 _S2957 = rotate_0(&_S2956, couple_1);
    float3 _S2958 = _S2953 * _S2957;
    thread Quat_0 _S2959 = _S2952;
    float3 _S2960 = rotate_0(&_S2959, _S2958);
    float3 _S2961 = (&m_21)->w_22 + _S2960 * _S2947;
    (&m_21)->w_22 = _S2961;
    (&m_21)->u_19 = (&m_21)->u_19 + _S2948 * _S2947;
    thread Quat_0 _S2962 = sw_small_turn_0(_S2961 * _S2947);
    thread Quat_0 _S2963 = (&m_21)->q_45;
    Quat_0 _S2964 = quat_mul_0(&_S2962, &_S2963);
    thread Quat_0 _S2965 = _S2964;
    Quat_0 _S2966 = normalized_0(&_S2965);
    (&m_21)->q_45 = _S2966;
    float _S2967 = (&m_21)->t_22 + h_20;
    (&m_21)->t_22 = _S2967;
    thread SwMotion_0 _S2968 = m_21;
    sw_store_0(_S2923, &_S2968, &kernelContext_331);
    uint _S2969 = at_46 + 14U;
    float _S2970 = _S2967 - h_20;
    thread SwMotion_0 _S2971 = m_21;
    sw_pass_0(_S2969, &_S2971, _S2970, &kernelContext_331);
    return;
}

[[kernel]] void fr_sw_breaks(uint3 id_117 [[thread_position_in_grid]], FractureParams_0 constant* params_122 [[buffer(0)]], atomic<uint> device* atom_122 [[buffer(5)]], uint device* work_122 [[buffer(4)]], uint device* sort_122 [[buffer(11)]], packed_float4 device* loads_122 [[buffer(12)]], packed_float4 device* frames_122 [[buffer(6)]], packed_float4 device* bodies_122 [[buffer(7)]], packed_float4 device* chunks_122 [[buffer(1)]], Record_natural_0 device* manifolds_122 [[buffer(10)]], packed_uint4 device* bonds_123 [[buffer(2)]], uint device* args_122 [[buffer(13)]], uint device* info_122 [[buffer(15)]], ScanParams_0 constant* scan_122 [[buffer(14)]], packed_float4 device* parts_122 [[buffer(3)]], packed_float4 device* colliders_122 [[buffer(8)]], packed_uint4 device* collider_info_122 [[buffer(9)]], packed_float4 device* view_chunks_122 [[buffer(17)]], ViewParams_0 constant* view_122 [[buffer(16)]], packed_float4 device* objects_122 [[buffer(18)]], uint device* shot_bodies_122 [[buffer(20)]], float device* lines_122 [[buffer(19)]], packed_float4 device* geometry_122 [[buffer(21)]], packed_float4 device* shots_122 [[buffer(22)]], packed_float4 device* lp_122 [[buffer(24)]], packed_float4 device* ext_125 [[buffer(23)]], packed_float4 device* engine_contacts_122 [[buffer(25)]], CrushParams_0 constant* crush_122 [[buffer(28)]], packed_float4 device* crush_rw_122 [[buffer(27)]], packed_float4 device* crush_tab_122 [[buffer(26)]], packed_float4 device* sw_122 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_332;
    (&kernelContext_332)->params_0 = params_122;
    (&kernelContext_332)->atom_0 = atom_122;
    (&kernelContext_332)->work_0 = work_122;
    (&kernelContext_332)->sort_0 = sort_122;
    (&kernelContext_332)->loads_0 = loads_122;
    (&kernelContext_332)->frames_0 = frames_122;
    (&kernelContext_332)->bodies_0 = bodies_122;
    (&kernelContext_332)->chunks_0 = chunks_122;
    (&kernelContext_332)->manifolds_0 = manifolds_122;
    (&kernelContext_332)->bonds_0 = bonds_123;
    (&kernelContext_332)->args_0 = args_122;
    (&kernelContext_332)->info_0 = info_122;
    (&kernelContext_332)->scan_0 = scan_122;
    (&kernelContext_332)->parts_0 = parts_122;
    (&kernelContext_332)->colliders_0 = colliders_122;
    (&kernelContext_332)->collider_info_0 = collider_info_122;
    (&kernelContext_332)->view_chunks_0 = view_chunks_122;
    (&kernelContext_332)->view_0 = view_122;
    (&kernelContext_332)->objects_0 = objects_122;
    (&kernelContext_332)->shot_bodies_0 = shot_bodies_122;
    (&kernelContext_332)->lines_0 = lines_122;
    (&kernelContext_332)->geometry_0 = geometry_122;
    (&kernelContext_332)->shots_0 = shots_122;
    (&kernelContext_332)->lp_0 = lp_122;
    (&kernelContext_332)->ext_0 = ext_125;
    (&kernelContext_332)->engine_contacts_0 = engine_contacts_122;
    (&kernelContext_332)->crush_0 = crush_122;
    (&kernelContext_332)->crush_rw_0 = crush_rw_122;
    (&kernelContext_332)->crush_tab_0 = crush_tab_122;
    (&kernelContext_332)->sw_0 = sw_122;
    threadgroup array<uint, int(1024)> g_scan_122;
    (&kernelContext_332)->g_scan_0 = &g_scan_122;
    threadgroup array<float, int(64)> g_il_best_122;
    (&kernelContext_332)->g_il_best_0 = &g_il_best_122;
    threadgroup array<float, int(256)> g_gi_x_122;
    (&kernelContext_332)->g_gi_x_0 = &g_gi_x_122;
    threadgroup array<float, int(256)> g_gi_m_122;
    (&kernelContext_332)->g_gi_m_0 = &g_gi_m_122;
    threadgroup array<uint, int(1280)> g_gi_lo_122;
    (&kernelContext_332)->g_gi_lo_0 = &g_gi_lo_122;
    threadgroup array<uint, int(1280)> g_gi_hi_122;
    (&kernelContext_332)->g_gi_hi_0 = &g_gi_hi_122;
    uint j_33 = id_117.x;
    uint _S2972 = sw_pieces_1(&kernelContext_332);
    if(j_33 >= _S2972)
    {
        return;
    }
    uint at_47 = sw_piece_0(j_33);
    if(((float4(*((&kernelContext_332)->sw_0+at_47)) ).w) == 0.0f)
    {
        return;
    }
    uint _S2973 = (as_type<uint>(((float4(*((&kernelContext_332)->sw_0+(at_47 + 5U))) ).z)));
    uint first_8 = (as_type<uint>(((float4(*((&kernelContext_332)->sw_0+(at_47 + 2U))) ).w)));
    uint _S2974 = (as_type<uint>(((float4(*((&kernelContext_332)->sw_0+(at_47 + 4U))) ).w)));
    uint e_19 = first_8;
    for(;;)
    {
        if(e_19 < (first_8 + _S2974))
        {
        }
        else
        {
            break;
        }
        uint _S2975 = sw_side_0(e_19, &kernelContext_332);
        uint tag_1 = (as_type<uint>(((float4(*((&kernelContext_332)->sw_0+_S2975)) ).w)));
        bool _S2976;
        if((tag_1 & 536870912U) != 0U)
        {
            _S2976 = true;
        }
        else
        {
            _S2976 = ((float4(*((&kernelContext_332)->sw_0+(_S2975 + 9U))) ).x) < 1.0f;
        }
        if(_S2976)
        {
            e_19 = e_19 + 1U;
            continue;
        }
        bool _S2977;
        if((tag_1 & 2147483648U) == 0U)
        {
            _S2977 = ((float4(*((&kernelContext_332)->sw_0+sw_piece_0(tag_1 & 536870911U))) ).w) > 0.0f;
        }
        else
        {
            _S2977 = false;
        }
        if(_S2977)
        {
            e_19 = e_19 + 1U;
            continue;
        }
        uint i_50 = (as_type<uint>(((float4(*((&kernelContext_332)->sw_0+(_S2975 + 3U))) ).w)));
        uint _S2978 = w_alive_0(&kernelContext_332);
        uint _S2979 = _S2978 + i_50;
        if((*((&kernelContext_332)->work_0+_S2979)) == 0U)
        {
            e_19 = e_19 + 1U;
            continue;
        }
        *((&kernelContext_332)->work_0+_S2979) = 0U;
        uint _S2980 = a_dirty_0(&kernelContext_332);
        uint _S2981 = atomic_fetch_or_explicit((&kernelContext_332)->atom_0+(_S2980 + _S2973), 1U, memory_order_relaxed);
        uint _S2982 = a_counters_1(&kernelContext_332);
        uint _S2983 = atomic_fetch_add_explicit((&kernelContext_332)->atom_0+_S2982, 1U, memory_order_relaxed);
        uint _S2984 = atomic_fetch_add_explicit((&kernelContext_332)->atom_0+(_S2982 + 1U), 1U, memory_order_relaxed);
        uint _S2985 = atomic_fetch_add_explicit((&kernelContext_332)->atom_0+(_S2982 + 17U), 1U, memory_order_relaxed);
        event_broken_0(i_50, &kernelContext_332);
        e_19 = e_19 + 1U;
    }
    return;
}

bool sw_row_0(uint r_46, uint thread* row_5, uint4 thread* ids_6, KernelContext_0 thread* kernelContext_333)
{
    uint _S2986 = cs_row_0(r_46, kernelContext_333);
    *row_5 = _S2986;
    *ids_6 = uint4(int4(int(0)) );
    uint _S2987 = cs_rows_0(kernelContext_333);
    if(r_46 >= _S2987)
    {
        return false;
    }
    uint4 _S2988 = (as_type<uint4>((float4(*(kernelContext_333->engine_contacts_0+*row_5)) )));
    *ids_6 = _S2988;
    bool _S2989;
    if((_S2988.w) != 0U)
    {
        _S2989 = (as_type<uint>(((float4(*(kernelContext_333->colliders_0+4U * (*ids_6).x)) ).x))) < (kernelContext_333->params_0->max_bodies_0);
    }
    else
    {
        _S2989 = false;
    }
    if(_S2989)
    {
        _S2989 = (as_type<uint>(((float4(*(kernelContext_333->colliders_0+4U * (*ids_6).y)) ).x))) < (kernelContext_333->params_0->max_bodies_0);
    }
    else
    {
        _S2989 = false;
    }
    return _S2989;
}

float3 sw_row_gap_0(uint row_6, uint4 ids_7, KernelContext_0 thread* kernelContext_334)
{
    uint a_23 = 7U * (as_type<uint>(((float4(*(kernelContext_334->colliders_0+4U * ids_7.x)) ).x)));
    uint b_76 = 7U * (as_type<uint>(((float4(*(kernelContext_334->colliders_0+4U * ids_7.y)) ).x)));
    float3 _S2990 = (float4(*(kernelContext_334->bodies_0+b_76)) ).xyz;
    float3 _S2991 = (float4(*(kernelContext_334->engine_contacts_0+(row_6 + 3U))) ).xyz;
    thread Quat_0 _S2992 = quat_of_0(float4(*(kernelContext_334->bodies_0+(b_76 + 1U))) );
    float3 _S2993 = rotate_0(&_S2992, _S2991);
    float3 _S2994 = _S2990 + _S2993;
    float3 _S2995 = (float4(*(kernelContext_334->bodies_0+a_23)) ).xyz;
    float3 _S2996 = (float4(*(kernelContext_334->engine_contacts_0+(row_6 + 2U))) ).xyz;
    thread Quat_0 _S2997 = quat_of_0(float4(*(kernelContext_334->bodies_0+(a_23 + 1U))) );
    float3 _S2998 = rotate_0(&_S2997, _S2996);
    return _S2994 - (_S2995 + _S2998);
}

[[kernel]] void fr_sw_rows_a(uint3 id_118 [[thread_position_in_grid]], FractureParams_0 constant* params_123 [[buffer(0)]], atomic<uint> device* atom_123 [[buffer(5)]], uint device* work_123 [[buffer(4)]], uint device* sort_123 [[buffer(11)]], packed_float4 device* loads_123 [[buffer(12)]], packed_float4 device* frames_123 [[buffer(6)]], packed_float4 device* bodies_123 [[buffer(7)]], packed_float4 device* chunks_123 [[buffer(1)]], Record_natural_0 device* manifolds_123 [[buffer(10)]], packed_uint4 device* bonds_124 [[buffer(2)]], uint device* args_123 [[buffer(13)]], uint device* info_123 [[buffer(15)]], ScanParams_0 constant* scan_123 [[buffer(14)]], packed_float4 device* parts_123 [[buffer(3)]], packed_float4 device* colliders_123 [[buffer(8)]], packed_uint4 device* collider_info_123 [[buffer(9)]], packed_float4 device* view_chunks_123 [[buffer(17)]], ViewParams_0 constant* view_123 [[buffer(16)]], packed_float4 device* objects_123 [[buffer(18)]], uint device* shot_bodies_123 [[buffer(20)]], float device* lines_123 [[buffer(19)]], packed_float4 device* geometry_123 [[buffer(21)]], packed_float4 device* shots_123 [[buffer(22)]], packed_float4 device* lp_123 [[buffer(24)]], packed_float4 device* ext_126 [[buffer(23)]], packed_float4 device* engine_contacts_123 [[buffer(25)]], CrushParams_0 constant* crush_123 [[buffer(28)]], packed_float4 device* crush_rw_123 [[buffer(27)]], packed_float4 device* crush_tab_123 [[buffer(26)]], packed_float4 device* sw_123 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_335;
    (&kernelContext_335)->params_0 = params_123;
    (&kernelContext_335)->atom_0 = atom_123;
    (&kernelContext_335)->work_0 = work_123;
    (&kernelContext_335)->sort_0 = sort_123;
    (&kernelContext_335)->loads_0 = loads_123;
    (&kernelContext_335)->frames_0 = frames_123;
    (&kernelContext_335)->bodies_0 = bodies_123;
    (&kernelContext_335)->chunks_0 = chunks_123;
    (&kernelContext_335)->manifolds_0 = manifolds_123;
    (&kernelContext_335)->bonds_0 = bonds_124;
    (&kernelContext_335)->args_0 = args_123;
    (&kernelContext_335)->info_0 = info_123;
    (&kernelContext_335)->scan_0 = scan_123;
    (&kernelContext_335)->parts_0 = parts_123;
    (&kernelContext_335)->colliders_0 = colliders_123;
    (&kernelContext_335)->collider_info_0 = collider_info_123;
    (&kernelContext_335)->view_chunks_0 = view_chunks_123;
    (&kernelContext_335)->view_0 = view_123;
    (&kernelContext_335)->objects_0 = objects_123;
    (&kernelContext_335)->shot_bodies_0 = shot_bodies_123;
    (&kernelContext_335)->lines_0 = lines_123;
    (&kernelContext_335)->geometry_0 = geometry_123;
    (&kernelContext_335)->shots_0 = shots_123;
    (&kernelContext_335)->lp_0 = lp_123;
    (&kernelContext_335)->ext_0 = ext_126;
    (&kernelContext_335)->engine_contacts_0 = engine_contacts_123;
    (&kernelContext_335)->crush_0 = crush_123;
    (&kernelContext_335)->crush_rw_0 = crush_rw_123;
    (&kernelContext_335)->crush_tab_0 = crush_tab_123;
    (&kernelContext_335)->sw_0 = sw_123;
    threadgroup array<uint, int(1024)> g_scan_123;
    (&kernelContext_335)->g_scan_0 = &g_scan_123;
    threadgroup array<float, int(64)> g_il_best_123;
    (&kernelContext_335)->g_il_best_0 = &g_il_best_123;
    threadgroup array<float, int(256)> g_gi_x_123;
    (&kernelContext_335)->g_gi_x_0 = &g_gi_x_123;
    threadgroup array<float, int(256)> g_gi_m_123;
    (&kernelContext_335)->g_gi_m_0 = &g_gi_m_123;
    threadgroup array<uint, int(1280)> g_gi_lo_123;
    (&kernelContext_335)->g_gi_lo_0 = &g_gi_lo_123;
    threadgroup array<uint, int(1280)> g_gi_hi_123;
    (&kernelContext_335)->g_gi_hi_0 = &g_gi_hi_123;
    uint _S2999 = id_118.x;
    thread uint row_7;
    thread uint4 ids_8;
    bool _S3000 = sw_row_0(_S2999, &row_7, &ids_8, &kernelContext_335);
    if(_S3000)
    {
        uint _S3001 = lp_anchor_0(_S2999, 0U, &kernelContext_335);
        packed_float4 device* _S3002 = (&kernelContext_335)->lp_0+_S3001;
        float3 _S3003 = sw_row_gap_0(row_7, ids_8, &kernelContext_335);
        *_S3002 = packed_float4(float4(_S3003, 0.0f)) ;
    }
    return;
}

bool sw_within_0(uint c_40, KernelContext_0 thread* kernelContext_336)
{
    uint k_105 = (uint4(*(kernelContext_336->collider_info_0+2U * c_40)) ).x;
    bool _S3004;
    if(k_105 < (kernelContext_336->params_0->chunk_count_0))
    {
        uint _S3005 = w_carry_0(kernelContext_336);
        _S3004 = (*(kernelContext_336->work_0+(_S3005 + k_105))) != 0U;
    }
    else
    {
        uint _S3006 = a_sw_mover_0((as_type<uint>(((float4(*(kernelContext_336->colliders_0+4U * c_40)) ).x))), kernelContext_336);
        uint _S3007 = atomic_load_explicit(kernelContext_336->atom_0+_S3006, memory_order_relaxed);
        _S3004 = _S3007 != 0U;
    }
    return _S3004;
}

bool sw_striker_0(uint collider_0, KernelContext_0 thread* kernelContext_337)
{
    return ((uint4(*(kernelContext_337->collider_info_0+2U * collider_0)) ).x) >= (kernelContext_337->params_0->chunk_count_0);
}

[[kernel]] void fr_sw_rows_b(uint3 id_119 [[thread_position_in_grid]], FractureParams_0 constant* params_124 [[buffer(0)]], atomic<uint> device* atom_124 [[buffer(5)]], uint device* work_124 [[buffer(4)]], uint device* sort_124 [[buffer(11)]], packed_float4 device* loads_124 [[buffer(12)]], packed_float4 device* frames_124 [[buffer(6)]], packed_float4 device* bodies_124 [[buffer(7)]], packed_float4 device* chunks_124 [[buffer(1)]], Record_natural_0 device* manifolds_124 [[buffer(10)]], packed_uint4 device* bonds_125 [[buffer(2)]], uint device* args_124 [[buffer(13)]], uint device* info_124 [[buffer(15)]], ScanParams_0 constant* scan_124 [[buffer(14)]], packed_float4 device* parts_124 [[buffer(3)]], packed_float4 device* colliders_124 [[buffer(8)]], packed_uint4 device* collider_info_124 [[buffer(9)]], packed_float4 device* view_chunks_124 [[buffer(17)]], ViewParams_0 constant* view_124 [[buffer(16)]], packed_float4 device* objects_124 [[buffer(18)]], uint device* shot_bodies_124 [[buffer(20)]], float device* lines_124 [[buffer(19)]], packed_float4 device* geometry_124 [[buffer(21)]], packed_float4 device* shots_124 [[buffer(22)]], packed_float4 device* lp_124 [[buffer(24)]], packed_float4 device* ext_127 [[buffer(23)]], packed_float4 device* engine_contacts_124 [[buffer(25)]], CrushParams_0 constant* crush_124 [[buffer(28)]], packed_float4 device* crush_rw_124 [[buffer(27)]], packed_float4 device* crush_tab_124 [[buffer(26)]], packed_float4 device* sw_124 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_338;
    (&kernelContext_338)->params_0 = params_124;
    (&kernelContext_338)->atom_0 = atom_124;
    (&kernelContext_338)->work_0 = work_124;
    (&kernelContext_338)->sort_0 = sort_124;
    (&kernelContext_338)->loads_0 = loads_124;
    (&kernelContext_338)->frames_0 = frames_124;
    (&kernelContext_338)->bodies_0 = bodies_124;
    (&kernelContext_338)->chunks_0 = chunks_124;
    (&kernelContext_338)->manifolds_0 = manifolds_124;
    (&kernelContext_338)->bonds_0 = bonds_125;
    (&kernelContext_338)->args_0 = args_124;
    (&kernelContext_338)->info_0 = info_124;
    (&kernelContext_338)->scan_0 = scan_124;
    (&kernelContext_338)->parts_0 = parts_124;
    (&kernelContext_338)->colliders_0 = colliders_124;
    (&kernelContext_338)->collider_info_0 = collider_info_124;
    (&kernelContext_338)->view_chunks_0 = view_chunks_124;
    (&kernelContext_338)->view_0 = view_124;
    (&kernelContext_338)->objects_0 = objects_124;
    (&kernelContext_338)->shot_bodies_0 = shot_bodies_124;
    (&kernelContext_338)->lines_0 = lines_124;
    (&kernelContext_338)->geometry_0 = geometry_124;
    (&kernelContext_338)->shots_0 = shots_124;
    (&kernelContext_338)->lp_0 = lp_124;
    (&kernelContext_338)->ext_0 = ext_127;
    (&kernelContext_338)->engine_contacts_0 = engine_contacts_124;
    (&kernelContext_338)->crush_0 = crush_124;
    (&kernelContext_338)->crush_rw_0 = crush_rw_124;
    (&kernelContext_338)->crush_tab_0 = crush_tab_124;
    (&kernelContext_338)->sw_0 = sw_124;
    threadgroup array<uint, int(1024)> g_scan_124;
    (&kernelContext_338)->g_scan_0 = &g_scan_124;
    threadgroup array<float, int(64)> g_il_best_124;
    (&kernelContext_338)->g_il_best_0 = &g_il_best_124;
    threadgroup array<float, int(256)> g_gi_x_124;
    (&kernelContext_338)->g_gi_x_0 = &g_gi_x_124;
    threadgroup array<float, int(256)> g_gi_m_124;
    (&kernelContext_338)->g_gi_m_0 = &g_gi_m_124;
    threadgroup array<uint, int(1280)> g_gi_lo_124;
    (&kernelContext_338)->g_gi_lo_0 = &g_gi_lo_124;
    threadgroup array<uint, int(1280)> g_gi_hi_124;
    (&kernelContext_338)->g_gi_hi_0 = &g_gi_hi_124;
    uint _S3008 = id_119.x;
    thread uint row_8;
    thread uint4 ids_9;
    bool _S3009 = sw_row_0(_S3008, &row_8, &ids_9, &kernelContext_338);
    if(!_S3009)
    {
        return;
    }
    float3 _S3010 = sw_row_gap_0(row_8, ids_9, &kernelContext_338);
    uint _S3011 = lp_anchor_0(_S3008, 0U, &kernelContext_338);
    float3 moved_2 = _S3010 - (float4(*((&kernelContext_338)->lp_0+_S3011)) ).xyz;
    bool _S3012 = sw_within_0(ids_9.x, &kernelContext_338);
    bool done_0;
    if(_S3012)
    {
        bool _S3013 = sw_within_0(ids_9.y, &kernelContext_338);
        done_0 = _S3013;
    }
    else
    {
        done_0 = false;
    }
    if(done_0)
    {
        bool _S3014 = sw_striker_0(ids_9.x, &kernelContext_338);
        if(_S3014)
        {
            bool _S3015 = sw_striker_0(ids_9.y, &kernelContext_338);
            done_0 = _S3015;
        }
        else
        {
            done_0 = false;
        }
        done_0 = !done_0;
    }
    else
    {
        done_0 = false;
    }
    bool _S3016;
    if((dot(moved_2, moved_2)) == 0.0f)
    {
        _S3016 = !done_0;
    }
    else
    {
        _S3016 = false;
    }
    if(_S3016)
    {
        return;
    }
    float _S3017 = dot((float4(*((&kernelContext_338)->engine_contacts_0+(row_8 + 1U))) ).xyz, moved_2);
    float _S3018;
    if(done_0)
    {
        _S3018 = 1000.0f;
    }
    else
    {
        _S3018 = 0.0f;
    }
    float by_0 = _S3017 + _S3018;
    (*((&kernelContext_338)->engine_contacts_0+(row_8 + 1U)))[int(3)] = (*((&kernelContext_338)->engine_contacts_0+(row_8 + 1U)))[int(3)] + by_0;
    (*((&kernelContext_338)->engine_contacts_0+(row_8 + 2U)))[int(3)] = (*((&kernelContext_338)->engine_contacts_0+(row_8 + 2U)))[int(3)] + by_0;
    (*((&kernelContext_338)->engine_contacts_0+(row_8 + 4U)))[int(3)] = 0.0f;
    (*((&kernelContext_338)->engine_contacts_0+(row_8 + 5U)))[int(3)] = 0.0f;
    *((&kernelContext_338)->engine_contacts_0+(row_8 + 6U)) = packed_float4(float4(1.0f, 1.0f, 0.0f, (float4(*((&kernelContext_338)->engine_contacts_0+(row_8 + 6U))) ).w + dot((float4(*((&kernelContext_338)->engine_contacts_0+(row_8 + 4U))) ).xyz, moved_2))) ;
    (*((&kernelContext_338)->engine_contacts_0+(row_8 + 7U)))[int(0)] = (*((&kernelContext_338)->engine_contacts_0+(row_8 + 7U)))[int(0)] + dot((float4(*((&kernelContext_338)->engine_contacts_0+(row_8 + 5U))) ).xyz, moved_2);
    (*((&kernelContext_338)->engine_contacts_0+(row_8 + 7U)))[int(1)] = 0.0f;
    return;
}

[[kernel]] void fr_sw_rep(uint3 id_120 [[thread_position_in_grid]], FractureParams_0 constant* params_125 [[buffer(0)]], atomic<uint> device* atom_125 [[buffer(5)]], uint device* work_125 [[buffer(4)]], uint device* sort_125 [[buffer(11)]], packed_float4 device* loads_125 [[buffer(12)]], packed_float4 device* frames_125 [[buffer(6)]], packed_float4 device* bodies_125 [[buffer(7)]], packed_float4 device* chunks_125 [[buffer(1)]], Record_natural_0 device* manifolds_125 [[buffer(10)]], packed_uint4 device* bonds_126 [[buffer(2)]], uint device* args_125 [[buffer(13)]], uint device* info_125 [[buffer(15)]], ScanParams_0 constant* scan_125 [[buffer(14)]], packed_float4 device* parts_125 [[buffer(3)]], packed_float4 device* colliders_125 [[buffer(8)]], packed_uint4 device* collider_info_125 [[buffer(9)]], packed_float4 device* view_chunks_125 [[buffer(17)]], ViewParams_0 constant* view_125 [[buffer(16)]], packed_float4 device* objects_125 [[buffer(18)]], uint device* shot_bodies_125 [[buffer(20)]], float device* lines_125 [[buffer(19)]], packed_float4 device* geometry_125 [[buffer(21)]], packed_float4 device* shots_125 [[buffer(22)]], packed_float4 device* lp_125 [[buffer(24)]], packed_float4 device* ext_128 [[buffer(23)]], packed_float4 device* engine_contacts_125 [[buffer(25)]], CrushParams_0 constant* crush_125 [[buffer(28)]], packed_float4 device* crush_rw_125 [[buffer(27)]], packed_float4 device* crush_tab_125 [[buffer(26)]], packed_float4 device* sw_125 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_339;
    (&kernelContext_339)->params_0 = params_125;
    (&kernelContext_339)->atom_0 = atom_125;
    (&kernelContext_339)->work_0 = work_125;
    (&kernelContext_339)->sort_0 = sort_125;
    (&kernelContext_339)->loads_0 = loads_125;
    (&kernelContext_339)->frames_0 = frames_125;
    (&kernelContext_339)->bodies_0 = bodies_125;
    (&kernelContext_339)->chunks_0 = chunks_125;
    (&kernelContext_339)->manifolds_0 = manifolds_125;
    (&kernelContext_339)->bonds_0 = bonds_126;
    (&kernelContext_339)->args_0 = args_125;
    (&kernelContext_339)->info_0 = info_125;
    (&kernelContext_339)->scan_0 = scan_125;
    (&kernelContext_339)->parts_0 = parts_125;
    (&kernelContext_339)->colliders_0 = colliders_125;
    (&kernelContext_339)->collider_info_0 = collider_info_125;
    (&kernelContext_339)->view_chunks_0 = view_chunks_125;
    (&kernelContext_339)->view_0 = view_125;
    (&kernelContext_339)->objects_0 = objects_125;
    (&kernelContext_339)->shot_bodies_0 = shot_bodies_125;
    (&kernelContext_339)->lines_0 = lines_125;
    (&kernelContext_339)->geometry_0 = geometry_125;
    (&kernelContext_339)->shots_0 = shots_125;
    (&kernelContext_339)->lp_0 = lp_125;
    (&kernelContext_339)->ext_0 = ext_128;
    (&kernelContext_339)->engine_contacts_0 = engine_contacts_125;
    (&kernelContext_339)->crush_0 = crush_125;
    (&kernelContext_339)->crush_rw_0 = crush_rw_125;
    (&kernelContext_339)->crush_tab_0 = crush_tab_125;
    (&kernelContext_339)->sw_0 = sw_125;
    threadgroup array<uint, int(1024)> g_scan_125;
    (&kernelContext_339)->g_scan_0 = &g_scan_125;
    threadgroup array<float, int(64)> g_il_best_125;
    (&kernelContext_339)->g_il_best_0 = &g_il_best_125;
    threadgroup array<float, int(256)> g_gi_x_125;
    (&kernelContext_339)->g_gi_x_0 = &g_gi_x_125;
    threadgroup array<float, int(256)> g_gi_m_125;
    (&kernelContext_339)->g_gi_m_0 = &g_gi_m_125;
    threadgroup array<uint, int(1280)> g_gi_lo_125;
    (&kernelContext_339)->g_gi_lo_0 = &g_gi_lo_125;
    threadgroup array<uint, int(1280)> g_gi_hi_125;
    (&kernelContext_339)->g_gi_hi_0 = &g_gi_hi_125;
    uint j_34 = id_120.x;
    uint _S3019 = sw_pieces_1(&kernelContext_339);
    if(j_34 < _S3019)
    {
        uint _S3020 = body_of_0((as_type<uint>(((float4(*((&kernelContext_339)->sw_0+(sw_piece_0(j_34) + 5U))) ).w))), &kernelContext_339);
        uint _S3021 = a_sw_rep_0(_S3020, &kernelContext_339);
        uint _S3022 = atomic_fetch_max_explicit((&kernelContext_339)->atom_0+_S3021, ~j_34, memory_order_relaxed);
    }
    return;
}

float3 sw_angle_0(const Quat_0 thread* q_52)
{
    float3 u_23 = float3(q_52->x_0, q_52->y_0, q_52->z_0);
    float s_56 = length(u_23);
    float _S3023 = q_52->w_0;
    float3 u_24;
    float w_27;
    if((q_52->w_0) < 0.0f)
    {
        float _S3024 = - _S3023;
        u_24 = - u_23;
        w_27 = _S3024;
    }
    else
    {
        u_24 = u_23;
        w_27 = _S3023;
    }
    if(s_56 < 9.99999997475242708e-07f)
    {
        u_24 = float3(2.0f)  * u_24;
    }
    else
    {
        u_24 = u_24 * float3((2.0f * atan2(s_56, w_27) / s_56)) ;
    }
    return u_24;
}

uint sw_first_0(uint slot_14, KernelContext_0 thread* kernelContext_340)
{
    uint _S3025 = a_sw_rep_0(slot_14, kernelContext_340);
    uint _S3026 = atomic_load_explicit(kernelContext_340->atom_0+_S3025, memory_order_relaxed);
    return ~_S3026;
}

void sw_add3_0(uint at_48, float3 x_20, float scale_18, KernelContext_0 thread* kernelContext_341)
{
    add64w_1(at_48, x_20.x, scale_18, kernelContext_341);
    add64w_1(at_48 + 2U, x_20.y, scale_18, kernelContext_341);
    add64w_1(at_48 + 4U, x_20.z, scale_18, kernelContext_341);
    return;
}

[[kernel]] void fr_sw_sum(uint3 id_121 [[thread_position_in_grid]], FractureParams_0 constant* params_126 [[buffer(0)]], atomic<uint> device* atom_126 [[buffer(5)]], uint device* work_126 [[buffer(4)]], uint device* sort_126 [[buffer(11)]], packed_float4 device* loads_126 [[buffer(12)]], packed_float4 device* frames_126 [[buffer(6)]], packed_float4 device* bodies_126 [[buffer(7)]], packed_float4 device* chunks_126 [[buffer(1)]], Record_natural_0 device* manifolds_126 [[buffer(10)]], packed_uint4 device* bonds_127 [[buffer(2)]], uint device* args_126 [[buffer(13)]], uint device* info_126 [[buffer(15)]], ScanParams_0 constant* scan_126 [[buffer(14)]], packed_float4 device* parts_126 [[buffer(3)]], packed_float4 device* colliders_126 [[buffer(8)]], packed_uint4 device* collider_info_126 [[buffer(9)]], packed_float4 device* view_chunks_126 [[buffer(17)]], ViewParams_0 constant* view_126 [[buffer(16)]], packed_float4 device* objects_126 [[buffer(18)]], uint device* shot_bodies_126 [[buffer(20)]], float device* lines_126 [[buffer(19)]], packed_float4 device* geometry_126 [[buffer(21)]], packed_float4 device* shots_126 [[buffer(22)]], packed_float4 device* lp_126 [[buffer(24)]], packed_float4 device* ext_129 [[buffer(23)]], packed_float4 device* engine_contacts_126 [[buffer(25)]], CrushParams_0 constant* crush_126 [[buffer(28)]], packed_float4 device* crush_rw_126 [[buffer(27)]], packed_float4 device* crush_tab_126 [[buffer(26)]], packed_float4 device* sw_126 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_342;
    (&kernelContext_342)->params_0 = params_126;
    (&kernelContext_342)->atom_0 = atom_126;
    (&kernelContext_342)->work_0 = work_126;
    (&kernelContext_342)->sort_0 = sort_126;
    (&kernelContext_342)->loads_0 = loads_126;
    (&kernelContext_342)->frames_0 = frames_126;
    (&kernelContext_342)->bodies_0 = bodies_126;
    (&kernelContext_342)->chunks_0 = chunks_126;
    (&kernelContext_342)->manifolds_0 = manifolds_126;
    (&kernelContext_342)->bonds_0 = bonds_127;
    (&kernelContext_342)->args_0 = args_126;
    (&kernelContext_342)->info_0 = info_126;
    (&kernelContext_342)->scan_0 = scan_126;
    (&kernelContext_342)->parts_0 = parts_126;
    (&kernelContext_342)->colliders_0 = colliders_126;
    (&kernelContext_342)->collider_info_0 = collider_info_126;
    (&kernelContext_342)->view_chunks_0 = view_chunks_126;
    (&kernelContext_342)->view_0 = view_126;
    (&kernelContext_342)->objects_0 = objects_126;
    (&kernelContext_342)->shot_bodies_0 = shot_bodies_126;
    (&kernelContext_342)->lines_0 = lines_126;
    (&kernelContext_342)->geometry_0 = geometry_126;
    (&kernelContext_342)->shots_0 = shots_126;
    (&kernelContext_342)->lp_0 = lp_126;
    (&kernelContext_342)->ext_0 = ext_129;
    (&kernelContext_342)->engine_contacts_0 = engine_contacts_126;
    (&kernelContext_342)->crush_0 = crush_126;
    (&kernelContext_342)->crush_rw_0 = crush_rw_126;
    (&kernelContext_342)->crush_tab_0 = crush_tab_126;
    (&kernelContext_342)->sw_0 = sw_126;
    threadgroup array<uint, int(1024)> g_scan_126;
    (&kernelContext_342)->g_scan_0 = &g_scan_126;
    threadgroup array<float, int(64)> g_il_best_126;
    (&kernelContext_342)->g_il_best_0 = &g_il_best_126;
    threadgroup array<float, int(256)> g_gi_x_126;
    (&kernelContext_342)->g_gi_x_0 = &g_gi_x_126;
    threadgroup array<float, int(256)> g_gi_m_126;
    (&kernelContext_342)->g_gi_m_0 = &g_gi_m_126;
    threadgroup array<uint, int(1280)> g_gi_lo_126;
    (&kernelContext_342)->g_gi_lo_0 = &g_gi_lo_126;
    threadgroup array<uint, int(1280)> g_gi_hi_126;
    (&kernelContext_342)->g_gi_hi_0 = &g_gi_hi_126;
    uint j_35 = id_121.x;
    uint _S3027 = sw_pieces_1(&kernelContext_342);
    if(j_35 >= _S3027)
    {
        return;
    }
    uint at_49 = sw_piece_0(j_35);
    uint _S3028 = body_of_0((as_type<uint>(((float4(*((&kernelContext_342)->sw_0+(at_49 + 5U))) ).w))), &kernelContext_342);
    uint b_77 = 7U * _S3028;
    bool _S3029;
    if(((float4(*((&kernelContext_342)->bodies_0+b_77)) ).w) == 0.0f)
    {
        _S3029 = true;
    }
    else
    {
        _S3029 = ((float4(*((&kernelContext_342)->sw_0+at_49)) ).w) == 0.0f;
    }
    if(_S3029)
    {
        return;
    }
    SwMotion_0 _S3030 = sw_motion_0(at_49 + 6U, &kernelContext_342);
    float mass_2 = 1.0f / (float4(*((&kernelContext_342)->sw_0+at_49)) ).w;
    float3 d_41 = (float4(*((&kernelContext_342)->sw_0+at_49)) ).xyz - from_rubble_0((float4(*((&kernelContext_342)->bodies_0+b_77)) ).xyz);
    uint _S3031 = at_49 + 3U;
    Quat_0 _S3032 = quat_of_0(float4(*((&kernelContext_342)->sw_0+_S3031)) );
    thread Quat_0 _S3033 = _S3030.q_45;
    thread Quat_0 _S3034 = _S3032;
    Quat_0 _S3035 = quat_mul_0(&_S3033, &_S3034);
    Quat_0 rest_1 = quat_of_0(float4(*((&kernelContext_342)->sw_0+_S3031)) );
    float3 inertia_4 = float3(1.0f)  / (float4(*((&kernelContext_342)->sw_0+(at_49 + 2U))) ).xyz;
    thread Quat_0 _S3036 = _S3035;
    Quat_0 _S3037 = conj_0(&_S3036);
    thread Quat_0 _S3038 = _S3037;
    float3 _S3039 = rotate_0(&_S3038, _S3030.w_22);
    float3 _S3040 = inertia_4 * _S3039;
    thread Quat_0 _S3041 = _S3035;
    float3 _S3042 = rotate_0(&_S3041, _S3040);
    thread Quat_0 _S3043 = rest_1;
    Quat_0 _S3044 = conj_0(&_S3043);
    thread Quat_0 _S3045 = quat_of_0(float4(*((&kernelContext_342)->sw_0+(at_49 + 15U))) );
    float3 _S3046 = sw_angle_0(&_S3045);
    thread Quat_0 _S3047 = _S3044;
    float3 _S3048 = rotate_0(&_S3047, _S3046);
    float3 _S3049 = inertia_4 * _S3048;
    thread Quat_0 _S3050 = rest_1;
    float3 _S3051 = rotate_0(&_S3050, _S3049);
    float3 place_0 = (float4(*((&kernelContext_342)->sw_0+(at_49 + 14U))) ).xyz;
    uint _S3052 = sw_first_0(_S3028, &kernelContext_342);
    uint _S3053 = a_sw_sum_0(_S3052, &kernelContext_342);
    add64w_0(_S3053, mass_2, (&kernelContext_342)->params_0->scale_m_0, &kernelContext_342);
    float3 _S3054 = float3(mass_2) ;
    sw_add3_0(_S3053 + 2U, _S3054 * place_0, (&kernelContext_342)->params_0->scale_m_0 * 6.5536e+04f, &kernelContext_342);
    sw_add3_0(_S3053 + 8U, _S3054 * _S3030.v_27, (&kernelContext_342)->params_0->scale_m_0 * 4096.0f, &kernelContext_342);
    sw_add3_0(_S3053 + 14U, _S3054 * cross(d_41 + _S3030.u_19, _S3030.v_27) + _S3042, (&kernelContext_342)->params_0->scale_s_0 * 1024.0f, &kernelContext_342);
    sw_add3_0(_S3053 + 20U, _S3054 * cross(d_41, place_0) + _S3051, (&kernelContext_342)->params_0->scale_s_0 * 6.5536e+04f, &kernelContext_342);
    sw_add3_0(_S3053 + 26U, _S3054 * _S3030.u_19, (&kernelContext_342)->params_0->scale_m_0 * 6.5536e+04f, &kernelContext_342);
    return;
}

void sw_mark_0(uint slot_15, KernelContext_0 thread* kernelContext_343)
{
    uint at_50 = 7U * slot_15 + 2U;
    (*(kernelContext_343->bodies_0+at_50))[int(3)] = (as_type<float>(((as_type<uint>(((float4(*(kernelContext_343->bodies_0+at_50)) ).w))) | 65536U)));
    return;
}

float3 sw_read3_0(uint at_51, float scale_19, KernelContext_0 thread* kernelContext_344)
{
    float _S3055 = read64_1(at_51, scale_19, kernelContext_344);
    float _S3056 = read64_1(at_51 + 2U, scale_19, kernelContext_344);
    float _S3057 = read64_1(at_51 + 4U, scale_19, kernelContext_344);
    return float3(_S3055, _S3056, _S3057);
}

float3 sw_body_spin_0(uint b_78, const Quat_0 thread* turn_0, float3 x_21, KernelContext_0 thread* kernelContext_345)
{
    thread Quat_0 _S3058 = quat_of_0(float4(*(kernelContext_345->bodies_0+(b_78 + 1U))) );
    Quat_0 _S3059 = quat_mul_0(turn_0, &_S3058);
    float3 _S3060 = (float4(*(kernelContext_345->bodies_0+(b_78 + 2U))) ).xyz;
    thread Quat_0 _S3061 = _S3059;
    Quat_0 _S3062 = conj_0(&_S3061);
    thread Quat_0 _S3063 = _S3062;
    float3 _S3064 = rotate_0(&_S3063, x_21);
    float3 _S3065 = _S3060 * _S3064;
    thread Quat_0 _S3066 = _S3059;
    float3 _S3067 = rotate_0(&_S3066, _S3065);
    return _S3067;
}

void sw_leave_0(uint slot_16, float3 u_25, float3 angle_0, float3 v_33, float3 w_28, float3 v_engine_0, KernelContext_0 thread* kernelContext_346)
{
    float _S3068 = min((float4(*(kernelContext_346->sw_0+int(0))) ).z, kernelContext_346->params_0->dt_0);
    sw_mark_0(slot_16, kernelContext_346);
    float a_24 = length(angle_0);
    float3 _S3069;
    if(a_24 > 9.99999971718068537e-10f)
    {
        _S3069 = angle_0 * float3((sin(0.5f * a_24) / a_24)) ;
    }
    else
    {
        _S3069 = float3(0.5f)  * angle_0;
    }
    Quat_0 q_53 = quat_of_0(float4(_S3069, cos(0.5f * a_24)));
    float3 _S3070 = float3(_S3068) ;
    uint b_79 = 7U * slot_16;
    float3 _S3071 = (float4(*(kernelContext_346->bodies_0+b_79)) ).xyz + to_rubble_0(u_25 - v_33 * _S3070);
    thread Quat_0 _S3072 = sw_small_turn_0(- w_28 * _S3070);
    thread Quat_0 _S3073 = q_53;
    Quat_0 _S3074 = quat_mul_0(&_S3072, &_S3073);
    thread Quat_0 _S3075 = _S3074;
    Quat_0 _S3076 = normalized_0(&_S3075);
    thread Quat_0 _S3077 = _S3076;
    Quat_0 _S3078 = rot_to_rubble_0(&_S3077);
    Quat_0 _S3079 = quat_of_0(float4(*(kernelContext_346->bodies_0+(b_79 + 1U))) );
    thread Quat_0 _S3080 = _S3078;
    thread Quat_0 _S3081 = _S3079;
    Quat_0 _S3082 = quat_mul_0(&_S3080, &_S3081);
    thread Quat_0 _S3083 = _S3082;
    Quat_0 _S3084 = normalized_0(&_S3083);
    uint region_12 = 0U;
    for(;;)
    {
        if(region_12 < 2U)
        {
        }
        else
        {
            break;
        }
        uint to_3 = 7U * (slot_16 + region_12 * kernelContext_346->params_0->max_bodies_0);
        *(kernelContext_346->bodies_0+to_3) = packed_float4(float4(_S3071, (float4(*(kernelContext_346->bodies_0+to_3)) ).w)) ;
        packed_float4 device* _S3085 = kernelContext_346->bodies_0+(to_3 + 1U);
        thread Quat_0 _S3086 = _S3084;
        float4 _S3087 = quat_vec_0(&_S3086);
        *_S3085 = packed_float4(_S3087) ;
        uint _S3088 = to_3 + 3U;
        *(kernelContext_346->bodies_0+_S3088) = packed_float4(float4(to_rubble_0(v_engine_0), (float4(*(kernelContext_346->bodies_0+_S3088)) ).w)) ;
        uint _S3089 = to_3 + 4U;
        *(kernelContext_346->bodies_0+_S3089) = packed_float4(float4(to_rubble_0(w_28), (float4(*(kernelContext_346->bodies_0+_S3089)) ).w)) ;
        region_12 = region_12 + 1U;
    }
    return;
}

[[kernel]] void fr_sw_apply(uint3 id_122 [[thread_position_in_grid]], FractureParams_0 constant* params_127 [[buffer(0)]], atomic<uint> device* atom_127 [[buffer(5)]], uint device* work_127 [[buffer(4)]], uint device* sort_127 [[buffer(11)]], packed_float4 device* loads_127 [[buffer(12)]], packed_float4 device* frames_127 [[buffer(6)]], packed_float4 device* bodies_127 [[buffer(7)]], packed_float4 device* chunks_127 [[buffer(1)]], Record_natural_0 device* manifolds_127 [[buffer(10)]], packed_uint4 device* bonds_128 [[buffer(2)]], uint device* args_127 [[buffer(13)]], uint device* info_127 [[buffer(15)]], ScanParams_0 constant* scan_127 [[buffer(14)]], packed_float4 device* parts_127 [[buffer(3)]], packed_float4 device* colliders_127 [[buffer(8)]], packed_uint4 device* collider_info_127 [[buffer(9)]], packed_float4 device* view_chunks_127 [[buffer(17)]], ViewParams_0 constant* view_127 [[buffer(16)]], packed_float4 device* objects_127 [[buffer(18)]], uint device* shot_bodies_127 [[buffer(20)]], float device* lines_127 [[buffer(19)]], packed_float4 device* geometry_127 [[buffer(21)]], packed_float4 device* shots_127 [[buffer(22)]], packed_float4 device* lp_127 [[buffer(24)]], packed_float4 device* ext_130 [[buffer(23)]], packed_float4 device* engine_contacts_127 [[buffer(25)]], CrushParams_0 constant* crush_127 [[buffer(28)]], packed_float4 device* crush_rw_127 [[buffer(27)]], packed_float4 device* crush_tab_127 [[buffer(26)]], packed_float4 device* sw_127 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_347;
    (&kernelContext_347)->params_0 = params_127;
    (&kernelContext_347)->atom_0 = atom_127;
    (&kernelContext_347)->work_0 = work_127;
    (&kernelContext_347)->sort_0 = sort_127;
    (&kernelContext_347)->loads_0 = loads_127;
    (&kernelContext_347)->frames_0 = frames_127;
    (&kernelContext_347)->bodies_0 = bodies_127;
    (&kernelContext_347)->chunks_0 = chunks_127;
    (&kernelContext_347)->manifolds_0 = manifolds_127;
    (&kernelContext_347)->bonds_0 = bonds_128;
    (&kernelContext_347)->args_0 = args_127;
    (&kernelContext_347)->info_0 = info_127;
    (&kernelContext_347)->scan_0 = scan_127;
    (&kernelContext_347)->parts_0 = parts_127;
    (&kernelContext_347)->colliders_0 = colliders_127;
    (&kernelContext_347)->collider_info_0 = collider_info_127;
    (&kernelContext_347)->view_chunks_0 = view_chunks_127;
    (&kernelContext_347)->view_0 = view_127;
    (&kernelContext_347)->objects_0 = objects_127;
    (&kernelContext_347)->shot_bodies_0 = shot_bodies_127;
    (&kernelContext_347)->lines_0 = lines_127;
    (&kernelContext_347)->geometry_0 = geometry_127;
    (&kernelContext_347)->shots_0 = shots_127;
    (&kernelContext_347)->lp_0 = lp_127;
    (&kernelContext_347)->ext_0 = ext_130;
    (&kernelContext_347)->engine_contacts_0 = engine_contacts_127;
    (&kernelContext_347)->crush_0 = crush_127;
    (&kernelContext_347)->crush_rw_0 = crush_rw_127;
    (&kernelContext_347)->crush_tab_0 = crush_tab_127;
    (&kernelContext_347)->sw_0 = sw_127;
    threadgroup array<uint, int(1024)> g_scan_127;
    (&kernelContext_347)->g_scan_0 = &g_scan_127;
    threadgroup array<float, int(64)> g_il_best_127;
    (&kernelContext_347)->g_il_best_0 = &g_il_best_127;
    threadgroup array<float, int(256)> g_gi_x_127;
    (&kernelContext_347)->g_gi_x_0 = &g_gi_x_127;
    threadgroup array<float, int(256)> g_gi_m_127;
    (&kernelContext_347)->g_gi_m_0 = &g_gi_m_127;
    threadgroup array<uint, int(1280)> g_gi_lo_127;
    (&kernelContext_347)->g_gi_lo_0 = &g_gi_lo_127;
    threadgroup array<uint, int(1280)> g_gi_hi_127;
    (&kernelContext_347)->g_gi_hi_0 = &g_gi_hi_127;
    uint j_36 = id_122.x;
    uint _S3090 = sw_pieces_1(&kernelContext_347);
    if(j_36 >= _S3090)
    {
        return;
    }
    uint _S3091 = sw_piece_0(j_36) + 5U;
    uint _S3092 = body_of_0((as_type<uint>(((float4(*((&kernelContext_347)->sw_0+_S3091)) ).w))), &kernelContext_347);
    uint b_80 = 7U * _S3092;
    uint _S3093 = sw_first_0(_S3092, &kernelContext_347);
    if(_S3093 != j_36)
    {
        return;
    }
    if(((float4(*((&kernelContext_347)->bodies_0+b_80)) ).w) == 0.0f)
    {
        uint _S3094 = a_sw_0(5U, &kernelContext_347);
        uint i_51 = atomic_fetch_add_explicit((&kernelContext_347)->atom_0+_S3094, 1U, memory_order_relaxed);
        if(i_51 >= 256U)
        {
            uint _S3095 = a_counters_1(&kernelContext_347);
            uint _S3096 = atomic_fetch_or_explicit((&kernelContext_347)->atom_0+(_S3095 + 3U), 512U, memory_order_relaxed);
        }
        else
        {
            sw_mark_0(_S3092, &kernelContext_347);
            uint _S3097 = a_sw_still_0(i_51, &kernelContext_347);
            atomic_store_explicit((&kernelContext_347)->atom_0+_S3097, _S3092 + 1U, memory_order_relaxed);
        }
        return;
    }
    uint _S3098 = a_sw_sum_0(j_36, &kernelContext_347);
    float _S3099 = read64_0(_S3098, (&kernelContext_347)->params_0->scale_m_0, &kernelContext_347);
    if(!(_S3099 > 0.0f))
    {
        return;
    }
    float3 _S3100 = sw_read3_0(_S3098 + 2U, (&kernelContext_347)->params_0->scale_m_0 * 6.5536e+04f, &kernelContext_347);
    float3 _S3101 = float3(_S3099) ;
    float3 u_26 = _S3100 / _S3101;
    float3 _S3102 = sw_read3_0(_S3098 + 8U, (&kernelContext_347)->params_0->scale_m_0 * 4096.0f, &kernelContext_347);
    float3 v_34 = _S3102 / _S3101;
    float _S3103 = min(1.0f / (_S3099 * (float4(*((&kernelContext_347)->bodies_0+b_80)) ).w), 1.0f);
    float3 _S3104 = sw_read3_0(_S3098 + 14U, (&kernelContext_347)->params_0->scale_s_0 * 1024.0f, &kernelContext_347);
    float3 _S3105 = sw_read3_0(_S3098 + 26U, (&kernelContext_347)->params_0->scale_m_0 * 6.5536e+04f, &kernelContext_347);
    float3 _S3106 = float3(_S3103) ;
    float3 l_9 = (_S3104 - cross(_S3105, v_34)) * _S3106;
    float3 _S3107 = sw_read3_0(_S3098 + 20U, (&kernelContext_347)->params_0->scale_s_0 * 6.5536e+04f, &kernelContext_347);
    float3 _S3108 = to_rubble_0(_S3107 * _S3106);
    thread Quat_0 _S3109 = quat_of_0(float4(0.0f, 0.0f, 0.0f, 1.0f));
    float3 _S3110 = sw_body_spin_0(b_80, &_S3109, _S3108, &kernelContext_347);
    float3 angle_1 = from_rubble_0(_S3110);
    thread Quat_0 _S3111 = sw_small_turn_0(angle_1);
    Quat_0 _S3112 = rot_to_rubble_0(&_S3111);
    float3 _S3113 = to_rubble_0(l_9);
    thread Quat_0 _S3114 = _S3112;
    float3 _S3115 = sw_body_spin_0(b_80, &_S3114, _S3113, &kernelContext_347);
    sw_leave_0(_S3092, u_26, angle_1, v_34, from_rubble_0(_S3115), v_34 - float3((float4(*((&kernelContext_347)->sw_0+_S3091)) ).x)  * float3((&kernelContext_347)->params_0->gx_0, (&kernelContext_347)->params_0->gy_0, (&kernelContext_347)->params_0->gz_0) * float3((float4(*((&kernelContext_347)->sw_0+int(0))) ).z) , &kernelContext_347);
    return;
}

[[kernel]] void fr_sw_leave(uint3 id_123 [[thread_position_in_grid]], FractureParams_0 constant* params_128 [[buffer(0)]], atomic<uint> device* atom_128 [[buffer(5)]], uint device* work_128 [[buffer(4)]], uint device* sort_128 [[buffer(11)]], packed_float4 device* loads_128 [[buffer(12)]], packed_float4 device* frames_128 [[buffer(6)]], packed_float4 device* bodies_128 [[buffer(7)]], packed_float4 device* chunks_128 [[buffer(1)]], Record_natural_0 device* manifolds_128 [[buffer(10)]], packed_uint4 device* bonds_129 [[buffer(2)]], uint device* args_128 [[buffer(13)]], uint device* info_128 [[buffer(15)]], ScanParams_0 constant* scan_128 [[buffer(14)]], packed_float4 device* parts_128 [[buffer(3)]], packed_float4 device* colliders_128 [[buffer(8)]], packed_uint4 device* collider_info_128 [[buffer(9)]], packed_float4 device* view_chunks_128 [[buffer(17)]], ViewParams_0 constant* view_128 [[buffer(16)]], packed_float4 device* objects_128 [[buffer(18)]], uint device* shot_bodies_128 [[buffer(20)]], float device* lines_128 [[buffer(19)]], packed_float4 device* geometry_128 [[buffer(21)]], packed_float4 device* shots_128 [[buffer(22)]], packed_float4 device* lp_128 [[buffer(24)]], packed_float4 device* ext_131 [[buffer(23)]], packed_float4 device* engine_contacts_128 [[buffer(25)]], CrushParams_0 constant* crush_128 [[buffer(28)]], packed_float4 device* crush_rw_128 [[buffer(27)]], packed_float4 device* crush_tab_128 [[buffer(26)]], packed_float4 device* sw_128 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_348;
    (&kernelContext_348)->params_0 = params_128;
    (&kernelContext_348)->atom_0 = atom_128;
    (&kernelContext_348)->work_0 = work_128;
    (&kernelContext_348)->sort_0 = sort_128;
    (&kernelContext_348)->loads_0 = loads_128;
    (&kernelContext_348)->frames_0 = frames_128;
    (&kernelContext_348)->bodies_0 = bodies_128;
    (&kernelContext_348)->chunks_0 = chunks_128;
    (&kernelContext_348)->manifolds_0 = manifolds_128;
    (&kernelContext_348)->bonds_0 = bonds_129;
    (&kernelContext_348)->args_0 = args_128;
    (&kernelContext_348)->info_0 = info_128;
    (&kernelContext_348)->scan_0 = scan_128;
    (&kernelContext_348)->parts_0 = parts_128;
    (&kernelContext_348)->colliders_0 = colliders_128;
    (&kernelContext_348)->collider_info_0 = collider_info_128;
    (&kernelContext_348)->view_chunks_0 = view_chunks_128;
    (&kernelContext_348)->view_0 = view_128;
    (&kernelContext_348)->objects_0 = objects_128;
    (&kernelContext_348)->shot_bodies_0 = shot_bodies_128;
    (&kernelContext_348)->lines_0 = lines_128;
    (&kernelContext_348)->geometry_0 = geometry_128;
    (&kernelContext_348)->shots_0 = shots_128;
    (&kernelContext_348)->lp_0 = lp_128;
    (&kernelContext_348)->ext_0 = ext_131;
    (&kernelContext_348)->engine_contacts_0 = engine_contacts_128;
    (&kernelContext_348)->crush_0 = crush_128;
    (&kernelContext_348)->crush_rw_0 = crush_rw_128;
    (&kernelContext_348)->crush_tab_0 = crush_tab_128;
    (&kernelContext_348)->sw_0 = sw_128;
    threadgroup array<uint, int(1024)> g_scan_128;
    (&kernelContext_348)->g_scan_0 = &g_scan_128;
    threadgroup array<float, int(64)> g_il_best_128;
    (&kernelContext_348)->g_il_best_0 = &g_il_best_128;
    threadgroup array<float, int(256)> g_gi_x_128;
    (&kernelContext_348)->g_gi_x_0 = &g_gi_x_128;
    threadgroup array<float, int(256)> g_gi_m_128;
    (&kernelContext_348)->g_gi_m_0 = &g_gi_m_128;
    threadgroup array<uint, int(1280)> g_gi_lo_128;
    (&kernelContext_348)->g_gi_lo_0 = &g_gi_lo_128;
    threadgroup array<uint, int(1280)> g_gi_hi_128;
    (&kernelContext_348)->g_gi_hi_0 = &g_gi_hi_128;
    uint mover_5 = id_123.x;
    uint _S3116 = sw_movers_0(&kernelContext_348);
    bool _S3117;
    if(mover_5 >= _S3116)
    {
        _S3117 = true;
    }
    else
    {
        uint _S3118 = sw_pieces_1(&kernelContext_348);
        _S3117 = _S3118 == 0U;
    }
    if(_S3117)
    {
        return;
    }
    SwMotion_0 _S3119 = sw_carry_0(mover_5, 1U, 2U, (float4(*((&kernelContext_348)->sw_0+int(0))) ).x, &kernelContext_348);
    uint at_52 = sw_mover_0(mover_5);
    uint _S3120 = at_52 + 12U;
    float _S3121 = _S3119.t_22 - (float4(*((&kernelContext_348)->sw_0+int(0))) ).x;
    thread SwMotion_0 _S3122 = _S3119;
    sw_pass_0(_S3120, &_S3122, _S3121, &kernelContext_348);
    uint _S3123 = (as_type<uint>(((float4(*((&kernelContext_348)->sw_0+(at_52 + 1U))) ).w)));
    float3 _S3124 = (float4(*((&kernelContext_348)->sw_0+_S3120)) ).xyz;
    thread Quat_0 _S3125 = quat_of_0(float4(*((&kernelContext_348)->sw_0+(at_52 + 13U))) );
    float3 _S3126 = sw_angle_0(&_S3125);
    sw_leave_0(_S3123, _S3124, _S3126, _S3119.v_27, _S3119.w_22, _S3119.v_27, &kernelContext_348);
    return;
}

[[kernel]] void fr_sw_clean(uint3 id_124 [[thread_position_in_grid]], FractureParams_0 constant* params_129 [[buffer(0)]], atomic<uint> device* atom_129 [[buffer(5)]], uint device* work_129 [[buffer(4)]], uint device* sort_129 [[buffer(11)]], packed_float4 device* loads_129 [[buffer(12)]], packed_float4 device* frames_129 [[buffer(6)]], packed_float4 device* bodies_129 [[buffer(7)]], packed_float4 device* chunks_129 [[buffer(1)]], Record_natural_0 device* manifolds_129 [[buffer(10)]], packed_uint4 device* bonds_130 [[buffer(2)]], uint device* args_129 [[buffer(13)]], uint device* info_129 [[buffer(15)]], ScanParams_0 constant* scan_129 [[buffer(14)]], packed_float4 device* parts_129 [[buffer(3)]], packed_float4 device* colliders_129 [[buffer(8)]], packed_uint4 device* collider_info_129 [[buffer(9)]], packed_float4 device* view_chunks_129 [[buffer(17)]], ViewParams_0 constant* view_129 [[buffer(16)]], packed_float4 device* objects_129 [[buffer(18)]], uint device* shot_bodies_129 [[buffer(20)]], float device* lines_129 [[buffer(19)]], packed_float4 device* geometry_129 [[buffer(21)]], packed_float4 device* shots_129 [[buffer(22)]], packed_float4 device* lp_129 [[buffer(24)]], packed_float4 device* ext_132 [[buffer(23)]], packed_float4 device* engine_contacts_129 [[buffer(25)]], CrushParams_0 constant* crush_129 [[buffer(28)]], packed_float4 device* crush_rw_129 [[buffer(27)]], packed_float4 device* crush_tab_129 [[buffer(26)]], packed_float4 device* sw_129 [[buffer(29)]])
{
    thread KernelContext_0 kernelContext_349;
    (&kernelContext_349)->params_0 = params_129;
    (&kernelContext_349)->atom_0 = atom_129;
    (&kernelContext_349)->work_0 = work_129;
    (&kernelContext_349)->sort_0 = sort_129;
    (&kernelContext_349)->loads_0 = loads_129;
    (&kernelContext_349)->frames_0 = frames_129;
    (&kernelContext_349)->bodies_0 = bodies_129;
    (&kernelContext_349)->chunks_0 = chunks_129;
    (&kernelContext_349)->manifolds_0 = manifolds_129;
    (&kernelContext_349)->bonds_0 = bonds_130;
    (&kernelContext_349)->args_0 = args_129;
    (&kernelContext_349)->info_0 = info_129;
    (&kernelContext_349)->scan_0 = scan_129;
    (&kernelContext_349)->parts_0 = parts_129;
    (&kernelContext_349)->colliders_0 = colliders_129;
    (&kernelContext_349)->collider_info_0 = collider_info_129;
    (&kernelContext_349)->view_chunks_0 = view_chunks_129;
    (&kernelContext_349)->view_0 = view_129;
    (&kernelContext_349)->objects_0 = objects_129;
    (&kernelContext_349)->shot_bodies_0 = shot_bodies_129;
    (&kernelContext_349)->lines_0 = lines_129;
    (&kernelContext_349)->geometry_0 = geometry_129;
    (&kernelContext_349)->shots_0 = shots_129;
    (&kernelContext_349)->lp_0 = lp_129;
    (&kernelContext_349)->ext_0 = ext_132;
    (&kernelContext_349)->engine_contacts_0 = engine_contacts_129;
    (&kernelContext_349)->crush_0 = crush_129;
    (&kernelContext_349)->crush_rw_0 = crush_rw_129;
    (&kernelContext_349)->crush_tab_0 = crush_tab_129;
    (&kernelContext_349)->sw_0 = sw_129;
    threadgroup array<uint, int(1024)> g_scan_129;
    (&kernelContext_349)->g_scan_0 = &g_scan_129;
    threadgroup array<float, int(64)> g_il_best_129;
    (&kernelContext_349)->g_il_best_0 = &g_il_best_129;
    threadgroup array<float, int(256)> g_gi_x_129;
    (&kernelContext_349)->g_gi_x_0 = &g_gi_x_129;
    threadgroup array<float, int(256)> g_gi_m_129;
    (&kernelContext_349)->g_gi_m_0 = &g_gi_m_129;
    threadgroup array<uint, int(1280)> g_gi_lo_129;
    (&kernelContext_349)->g_gi_lo_0 = &g_gi_lo_129;
    threadgroup array<uint, int(1280)> g_gi_hi_129;
    (&kernelContext_349)->g_gi_hi_0 = &g_gi_hi_129;
    uint j_37 = id_124.x;
    uint _S3127 = a_counters_1(&kernelContext_349);
    uint _S3128 = atomic_load_explicit((&kernelContext_349)->atom_0+(_S3127 + 18U), memory_order_relaxed);
    if(j_37 < _S3128)
    {
        uint _S3129 = w_cs_bodies_0(&kernelContext_349);
        uint _S3130 = a_sw_slot_0(*((&kernelContext_349)->work_0+(_S3129 + j_37)), &kernelContext_349);
        atomic_store_explicit((&kernelContext_349)->atom_0+_S3130, 0U, memory_order_relaxed);
    }
    uint _S3131 = atomic_load_explicit((&kernelContext_349)->atom_0+(_S3127 + 19U), memory_order_relaxed);
    if(j_37 >= _S3131)
    {
        return;
    }
    uint _S3132 = w_cs_list_0(&kernelContext_349);
    uint device* _S3133 = (&kernelContext_349)->work_0+(_S3132 + j_37);
    uint k_106 = *_S3133;
    uint _S3134 = w_carry_0(&kernelContext_349);
    *((&kernelContext_349)->work_0+(_S3134 + *_S3133)) = 0U;
    uint _S3135 = body_of_0(k_106, &kernelContext_349);
    uint _S3136 = a_sw_rep_0(_S3135, &kernelContext_349);
    atomic_store_explicit((&kernelContext_349)->atom_0+_S3136, 0U, memory_order_relaxed);
    if(j_37 >= ((&kernelContext_349)->params_0->sw_pieces_0))
    {
        return;
    }
    uint w_29 = 0U;
    for(;;)
    {
        if(w_29 < 34U)
        {
        }
        else
        {
            break;
        }
        uint _S3137 = a_sw_sum_0(j_37, &kernelContext_349);
        atomic_store_explicit((&kernelContext_349)->atom_0+(_S3137 + w_29), 0U, memory_order_relaxed);
        w_29 = w_29 + 1U;
    }
    return;
}

